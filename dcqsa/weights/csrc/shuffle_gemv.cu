#include <cuda_fp16.h>
#include <cuda_runtime.h>
// Each 16-lane subgroup covers one 128-weight scale group (8 weights/lane).
// All lanes in the subgroup share r; lane j caches the EXACT T[r,j].
// A single warp shuffle performs each arbitrary 16-way joint-table lookup.
// The full original table is staged in shared memory; no factorization/approximation.
template<int O,int TH>
__device__ __forceinline__ void load_shfl(const unsigned* Q,const unsigned* R,const float* T,int nbase,int b,int K,int N,int tid,unsigned* q,float* t){
 int kg=b*(TH/16)+tid/16;
 #pragma unroll
 for(int o=0;o<O;++o){int n=nbase+o;unsigned r=R[kg*(N/8)+(n/64)*8+n%8];r=(r>>(((n%64)/8)*4))&15;q[o]=Q[n*(K/8)+b*TH+tid];t[o]=T[r*16+(tid&15)];}
}
template<int TH> __device__ __forceinline__ void shuffle_pre(const half* X,const signed char* D,half* H,float* sh){
 constexpr int V=4096/TH;int tid=threadIdx.x;float v[V];
 #pragma unroll
 for(int j=0;j<V;++j)v[j]=__half2float(X[tid+j*TH])*float(D[tid+j*TH]);
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float o=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?o-v[j]:v[j]+o;}
 }
 #pragma unroll
 for(int h=32;h<TH;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)sh[j*TH+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float o=sh[j*TH+(tid^h)];v[j]=(tid&h)?o-v[j]:v[j]+o;}
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<V;h*=2){float z[V];
  #pragma unroll
  for(int j=0;j<V;++j)z[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=z[j];
 }
 #pragma unroll
 for(int j=0;j<V;++j)H[tid+j*TH]=__float2half_rn(v[j]*(1.f/64.f));
 __syncthreads();
}
template<int O,int TH,bool FUSED>
__global__ void __launch_bounds__(TH) joint_shuffle(const half* H,const unsigned* Q,const unsigned* R,const half* T,half* Y,int K,int N,const signed char* D){
 __shared__ float table[256],red[2][(TH/32)*O];int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 for(int i=tid;i<256;i+=TH)table[i]=__half2float(T[i]);__syncthreads();
 __shared__ float auxiliary[FUSED?4096:1];
 if(FUSED){half* local=reinterpret_cast<half*>(auxiliary);shuffle_pre<TH>(H,D,local,auxiliary);H=local;}
 int nb=K/(TH*8),ng=N/O;unsigned qc[O],qn[O];float tc[O],tn[O],acc[O];
 int g=blockIdx.x;if(g>=ng)return;load_shfl<O,TH>(Q,R,table,g*O,0,K,N,tid,qc,tc);
 for(int par=0;g<ng;g+=gridDim.x,par^=1){
  #pragma unroll
  for(int o=0;o<O;++o)acc[o]=0.f;
  for(int b=0;b<nb;++b){
   if(b+1<nb)load_shfl<O,TH>(Q,R,table,g*O,b+1,K,N,tid,qn,tn);
   else if(g+gridDim.x<ng)load_shfl<O,TH>(Q,R,table,(g+gridDim.x)*O,0,K,N,tid,qn,tn);
   uint4 h=*reinterpret_cast<const uint4*>(H+b*TH*8+tid*8);half2* hv2=reinterpret_cast<half2*>(&h);float hv[8];
   #pragma unroll
   for(int j=0;j<4;++j){float2 f=__half22float2(hv2[j]);hv[2*j]=f.x;hv[2*j+1]=f.y;}
   #pragma unroll
   for(int o=0;o<O;++o){unsigned q=qc[o];float lut=tc[o];
    #pragma unroll
    for(int j=0;j<8;++j){unsigned nib=(q>>(4*j))&15;float w=__shfl_sync(0xffffffff,lut,nib,16);acc[o]=__fmaf_rn(w,hv[j],acc[o]);}
   }
   #pragma unroll
   for(int o=0;o<O;++o){if(b+1<nb||g+gridDim.x<ng){qc[o]=qn[o];tc[o]=tn[o];}}
  }
  #pragma unroll
  for(int o=0;o<O;++o){
   #pragma unroll
   for(int h=16;h>0;h>>=1)acc[o]+=__shfl_xor_sync(0xffffffff,acc[o],h);
   if(lane==0)red[par][warp*O+o]=acc[o];
  }
  __syncthreads();
  if(warp==0&&lane<O){float v=0.f;
   #pragma unroll
   for(int w=0;w<TH/32;++w)v+=red[par][w*O+lane];
   Y[g*O+lane]=__float2half_rn(v);
  }
 }
}
void shuffle_cuda(const void*H,const void*D,const void*Q,const void*R,const void*T,void*Y,int K,int N,int outs,int threads,int blocks,bool fused,cudaStream_t stream){
 #define L(O,TH,F) joint_shuffle<O,TH,F><<<blocks,TH,0,stream>>>((const half*)H,(const unsigned*)Q,(const unsigned*)R,(const half*)T,(half*)Y,K,N,(const signed char*)D)
 #define OS(TH,F) if(outs==4){L(4,TH,F);}else if(outs==8){L(8,TH,F);}else{L(16,TH,F);}
 if(fused){if(threads==128){OS(128,true);}else{OS(256,true);}}
 else {if(threads==128){OS(128,false);}else{OS(256,false);}}
}
