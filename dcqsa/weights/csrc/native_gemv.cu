// Exact G lookup GEMV consuming the SAME q/r buffers as the Marlin prefill kernel.
// No expanded weights, no second weight layout, no factorization of rounded T.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
template<int REPL,int QPOS>
__device__ __forceinline__ float exact_lookup(unsigned q,unsigned base){
 constexpr int L=(REPL==4?4:REPL==8?5:REPL==16?6:7);
 unsigned z;if constexpr(L>=QPOS*4)z=q<<(L-QPOS*4);else z=q>>(QPOS*4-L);
 unsigned addr;asm("lop3.b32 %0, %1, %2, %3, 0xea;":"=r"(addr):"r"(z),"n"(15<<L),"r"(base));
 float val;asm("ld.shared.f32 %0, [%1];":"=f"(val):"r"(addr));return val;
}
template<int REPL,int THREADS>
__global__ __launch_bounds__(THREADS,(THREADS==128?4:3)) void joint_single_layout(
 const half* H,const unsigned* W,const unsigned* R,const half* T,float* P,int K,int N,int splits){
 // Alignment makes index bits disjoint from the table base, enabling one LOP3 address op.
 __shared__ __align__(2048) float lut[256*REPL];
 __shared__ float red[THREADS==256?64:1];
 int tid=threadIdx.x,lane=tid&31,t=tid%128;
 for(int i=tid;i<256*REPL;i+=THREADS)lut[i]=__half2float(T[i/REPL]);
 __syncthreads();
 unsigned base=(unsigned)__cvta_generic_to_shared(lut)+(lane%REPL)*4;
 int nt=N/64,ng=K/128,per=(ng+splits-1)/splits;
 for(int tile=blockIdx.x;tile<nt*splits;tile+=gridDim.x){
  int nb=tile%nt,split=tile/nt,nlocal=(t/16)+(t%4)*16,nc=nb*64+nlocal;
  int kbase=((t/4)%4)*2;
  int begin=split*per,end=min(begin+per,ng);float a=0.f,b=0.f;
  for(int group=begin;group<end;++group){
   unsigned rr=R[group*(N/8)+nb*8+t/16]>>((t%4)*8);
   unsigned r0=base+(rr&15)*16*REPL*4,r1=base+((rr>>4)&15)*16*REPL*4;
   #pragma unroll
   for(int u=tid/128;u<8;u+=THREADS/128){
    int kb=group*128+u*16;
    unsigned q=W[(group*8+u)*(N*2)+nb*128+t];
    float2 x01=__half22float2(*reinterpret_cast<const half2*>(H+kb+kbase));
    float2 x89=__half22float2(*reinterpret_cast<const half2*>(H+kb+kbase+8));
    a=__fmaf_rn(exact_lookup<REPL,0>(q,r0),x01.x,a);
    a=__fmaf_rn(exact_lookup<REPL,1>(q,r0),x89.x,a);
    b=__fmaf_rn(exact_lookup<REPL,2>(q,r1),x01.x,b);
    b=__fmaf_rn(exact_lookup<REPL,3>(q,r1),x89.x,b);
    a=__fmaf_rn(exact_lookup<REPL,4>(q,r0),x01.y,a);
    a=__fmaf_rn(exact_lookup<REPL,5>(q,r0),x89.y,a);
    b=__fmaf_rn(exact_lookup<REPL,6>(q,r1),x01.y,b);
    b=__fmaf_rn(exact_lookup<REPL,7>(q,r1),x89.y,b);
   }
  }
  a+=__shfl_xor_sync(0xffffffff,a,4);b+=__shfl_xor_sync(0xffffffff,b,4);
  a+=__shfl_xor_sync(0xffffffff,a,8);b+=__shfl_xor_sync(0xffffffff,b,8);
  if constexpr(THREADS==256){
   if(tid>=128&&(t&12)==0){red[nlocal]=a;red[nlocal+8]=b;}
   __syncthreads();
   if(tid<128&&(t&12)==0){P[split*N+nc]=a+red[nlocal];P[split*N+nc+8]=b+red[nlocal+8];}
   __syncthreads();
  }else if((t&12)==0){P[split*N+nc]=a;P[split*N+nc+8]=b;}
 }
}
template<int B>
__global__ void reduce_post(const float* P,const signed char* D,half* Y,int N,int splits){
 constexpr int V=B/256;__shared__ float sh[B];float v[V];int tid=threadIdx.x,base=blockIdx.x*B;
 #pragma unroll
 for(int j=0;j<V;++j){int i=base+tid+j*256;float z=0;for(int s=0;s<splits;++s)z+=P[s*N+i];v[j]=__half2float(__float2half_rn(z));}
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float z=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?z-v[j]:v[j]+z;}
 }
 #pragma unroll
 for(int h=32;h<256;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)sh[j*256+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float z=sh[j*256+(tid^h)];v[j]=(tid&h)?z-v[j]:v[j]+z;}
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<V;h*=2){float nv[V];
  #pragma unroll
  for(int j=0;j<V;++j)nv[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=nv[j];
 }
 const float scale=1.f/sqrtf(float(B));
 #pragma unroll
 for(int j=0;j<V;++j){int i=base+tid+j*256;Y[i]=__float2half_rn(v[j]*scale*float(D[i]));}
}
void native_gemv_cuda(const void*H,const void*W,const void*R,const void*T,void*P,int K,int N,int splits,int repl,cudaStream_t stream){
 static int sms=0;if(!sms){int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);}
 int threads=(repl&64)?256:128;repl&=63;
 int grid=min(N/64*splits,sms*(threads==128?4:3));
 #define CALL(RR,TT) joint_single_layout<RR,TT><<<grid,TT,0,stream>>>((const half*)H,(const unsigned*)W,(const unsigned*)R,(const half*)T,(float*)P,K,N,splits)
 if(threads==128){switch(repl){case 4:CALL(4,128);break;case 8:CALL(8,128);break;case 16:CALL(16,128);break;case 32:CALL(32,128);break;default:throw std::runtime_error("invalid replicas");}}
 else {switch(repl){case 4:CALL(4,256);break;case 8:CALL(8,256);break;case 16:CALL(16,256);break;case 32:CALL(32,256);break;default:throw std::runtime_error("invalid replicas");}}

}
void reduce_post_cuda(const void*P,const void*D,void*Y,int N,int splits,int block,cudaStream_t stream){
 #define POST(BB) case BB:reduce_post<BB><<<N/BB,256,0,stream>>>((const float*)P,(const signed char*)D,(half*)Y,N,splits);break;
 switch(block){POST(1024) POST(2048) POST(4096) default:throw std::runtime_error("invalid output Hadamard");}
}
// Transpose only packed codes for prefill; scratch belongs to one Linear call.
__global__ void row_to_marlin(const unsigned* Q,unsigned* B,int K,int N){
 __shared__ __align__(16) unsigned sh[64][16];int t=threadIdx.x,n=blockIdx.x*64+t/4;
 *reinterpret_cast<uint4*>(&sh[t/4][(t%4)*4])=*reinterpret_cast<const uint4*>(Q+n*(K/8)+blockIdx.y*16+(t%4)*4);
 __syncthreads();
 #pragma unroll
 for(int it=0;it<4;++it){int j=t+it*256,u=j/128,v=j%128,n0=v/16+(v%4)*16,k0=u*16+((v/4)%4)*2,offset=(k0%8)*4;
  unsigned a=(sh[n0][k0/8]>>offset)&255,b=(sh[n0][k0/8+1]>>offset)&255;
  unsigned c=(sh[n0+8][k0/8]>>offset)&255,d=(sh[n0+8][k0/8+1]>>offset)&255;
  unsigned q=(a&15)|((b&15)<<4)|((c&15)<<8)|((d&15)<<12)|((a>>4)<<16)|((b>>4)<<20)|((c>>4)<<24)|((d>>4)<<28);
  B[(blockIdx.y*8+u)*(N*2)+blockIdx.x*128+v]=q;
 }
}
void repack_cuda(const void*Q,void*B,int K,int N,cudaStream_t stream){row_to_marlin<<<dim3(N/64,K/128),256,0,stream>>>((const unsigned*)Q,(unsigned*)B,K,N);}
