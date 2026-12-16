#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
// Exact half T[r,q] into shared B, FP32 Tensor Core accumulation.
// No factorization of rounded T. One resident row-major packed q layout.
template<int REPL>
__global__ void row_wmma(const half* H,const unsigned* Q,const unsigned* R,const half* T,float* P,int M,int K,int N,int splits){
 __shared__ __align__(32) half a[16*128],b[64*128];
 __shared__ __align__(32) float lut[256*REPL],out[16*64];
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5,nbase=blockIdx.x*64,sp=blockIdx.y;
 for(int i=tid;i<256*REPL;i+=128)lut[i]=__half2float(T[i/REPL]);
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
 int groups=K/128,lo=groups*sp/splits,hi=groups*(sp+1)/splits;
 __syncthreads();
 for(int g=lo;g<hi;++g){
  for(int i=tid;i<16*128;i+=128){int row=i/128,k=i%128;a[i]=(row<M)?H[row*K+g*128+k]:__float2half(0.f);}
  for(int j=tid;j<64*16;j+=128){int n=nbase+j/16,kw=j%16;unsigned q=Q[n*(K/8)+g*16+kw];unsigned packed=R[g*(N/8)+(n/64)*8+n%8];unsigned r=(packed>>(((n%64)/8)*4))&15;
   #pragma unroll
   for(int t=0;t<8;++t)b[(j/16)*128+kw*8+t]=__float2half_rn(lut[(r*16+((q>>(4*t))&15))*REPL+(lane%REPL)]);
  }
  __syncthreads();
  #pragma unroll
  for(int k=0;k<128;k+=16){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bf;
   wmma::load_matrix_sync(af,a+k,128);wmma::load_matrix_sync(bf,b+warp*16*128+k,128);wmma::mma_sync(acc,af,bf,acc);
  }
  __syncthreads();
 }
 wmma::store_matrix_sync(out+warp*16,acc,64,wmma::mem_row_major);__syncthreads();
 for(int i=tid;i<M*64;i+=128)P[(sp*M+i/64)*N+nbase+i%64]=out[i];
}
__global__ void sum_parts(const float* P,half* Y,int count,int splits){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){float v=0.f;for(int s=0;s<splits;++s)v+=P[s*count+i];Y[i]=__float2half_rn(v);}}
void row_wmma_cuda(const void*H,const void*Q,const void*R,const void*T,void*P,void*Y,int M,int K,int N,int splits,int replicas,cudaStream_t stream){
 #define GO(RR) row_wmma<RR><<<dim3(N/64,splits),128,0,stream>>>((const half*)H,(const unsigned*)Q,(const unsigned*)R,(const half*)T,(float*)P,M,K,N,splits)
 if(replicas==16){GO(16);}else{GO(8);}
 sum_parts<<<(M*N+255)/256,256,0,stream>>>((const float*)P,(half*)Y,M*N,splits);
}
