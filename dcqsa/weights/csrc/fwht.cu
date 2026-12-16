#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
template<int B,int THREADS,bool PRE>
__global__ void transform(const half* __restrict__ X,const signed char* __restrict__ D,half* __restrict__ Y,const half* __restrict__ R,int N) {
  constexpr int V=B/THREADS;
  __shared__ float shared[B];
  float v[V];
  int tid=threadIdx.x,group=blockIdx.x%(N/B),base=blockIdx.x*B;
  #pragma unroll
  for(int j=0;j<V;++j) {int i=tid+j*THREADS;v[j]=__half2float(X[base+i]);if(PRE)v[j]*=float(D[group*B+i]);}
  #pragma unroll
  for(int h=1;h<32 && h<B;h*=2) {
    #pragma unroll
    for(int j=0;j<V;++j) {float other=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?other-v[j]:v[j]+other;}
  }
  #pragma unroll
  for(int h=32;h<THREADS;h*=2) {
    #pragma unroll
    for(int j=0;j<V;++j)shared[j*THREADS+tid]=v[j];
    __syncthreads();
    #pragma unroll
    for(int j=0;j<V;++j) {float other=shared[j*THREADS+(tid^h)];v[j]=(tid&h)?other-v[j]:v[j]+other;}
    __syncthreads();
  }
  #pragma unroll
  for(int h=1;h<V;h*=2) {
    float next[V];
    #pragma unroll
    for(int j=0;j<V;++j)next[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
    #pragma unroll
    for(int j=0;j<V;++j)v[j]=next[j];
  }
  const float scale=1.0f/sqrtf(float(B));
  #pragma unroll
  for(int j=0;j<V;++j) {int i=tid+j*THREADS;float z=v[j]*scale;if(!PRE)z*=float(D[group*B+i]);half zh=__float2half_rn(z);Y[base+i]=R?__hadd(zh,R[base+i]):zh;}
}
#define LAUNCH(BB) case BB: if(pre) transform<BB,(BB<256?BB:256),true><<<rows*(n/BB),(BB<256?BB:256),0,stream>>>((const half*)x,(const signed char*)d,(half*)y,(const half*)r,n); else transform<BB,(BB<256?BB:256),false><<<rows*(n/BB),(BB<256?BB:256),0,stream>>>((const half*)x,(const signed char*)d,(half*)y,(const half*)r,n);break;
void fwht_cuda(const void* x,const void* d,const void* r,void* y,int rows,int n,int block,bool pre,cudaStream_t stream) {
  switch(block) {LAUNCH(32) LAUNCH(64) LAUNCH(128) LAUNCH(256) LAUNCH(512) LAUNCH(1024) LAUNCH(2048) LAUNCH(4096) LAUNCH(8192) default:throw std::runtime_error("unsupported FWHT block");}
}

void fwht_res_cuda(const void* x,const void* d,const void* r,void* y,int rows,int n,int block,cudaStream_t stream) {
  fwht_cuda(x,d,r,y,rows,n,block,false,stream);
}
