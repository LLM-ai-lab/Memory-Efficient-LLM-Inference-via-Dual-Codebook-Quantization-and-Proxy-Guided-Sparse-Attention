#include <cuda_fp16.h>
#include <cuda_runtime.h>
template<int B,int THREADS>
__global__ void transform_mul(const half* __restrict__ X,const half* __restrict__ U,
 const signed char* __restrict__ D,half* __restrict__ Y,int N){
 constexpr int V=B/THREADS;__shared__ float shared[B];float v[V];int tid=threadIdx.x,group=blockIdx.x%(N/B),base=blockIdx.x*B;
 #pragma unroll
 for(int j=0;j<V;++j){int i=tid+j*THREADS;half product=__hmul(X[base+i],U[base+i]);v[j]=__half2float(product)*float(D[group*B+i]);}
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float other=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?other-v[j]:v[j]+other;}}
 #pragma unroll
 for(int h=32;h<THREADS;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)shared[j*THREADS+tid]=v[j];__syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float other=shared[j*THREADS+(tid^h)];v[j]=(tid&h)?other-v[j]:v[j]+other;}__syncthreads();}
 #pragma unroll
 for(int h=1;h<V;h*=2){float next[V];
  #pragma unroll
  for(int j=0;j<V;++j)next[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=next[j];}
 const float scale=1.0f/sqrtf(float(B));
 #pragma unroll
 for(int j=0;j<V;++j){int i=tid+j*THREADS;Y[base+i]=__float2half_rn(v[j]*scale);}
}
void mul_fwht_cuda(const void*x,const void*u,const void*d,void*y,int n,int block,cudaStream_t s){
 if(block!=2048) return;transform_mul<2048,256><<<n/2048,256,0,s>>>((const half*)x,(const half*)u,(const signed char*)d,(half*)y,n);
}
template<int B,int THREADS>
__global__ void transform_silu_mul(const half* __restrict__ X,const half* __restrict__ U,
 const signed char* __restrict__ D,half* __restrict__ Y,int N){
 constexpr int V=B/THREADS;__shared__ float shared[B];float v[V];int tid=threadIdx.x,group=blockIdx.x%(N/B),base=blockIdx.x*B;
 #pragma unroll
 for(int j=0;j<V;++j){int i=tid+j*THREADS;float x=__half2float(X[base+i]);half activated=__float2half_rn(x/(1.0f+expf(-x)));half product=__hmul(activated,U[base+i]);v[j]=__half2float(product)*float(D[group*B+i]);}
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float other=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?other-v[j]:v[j]+other;}}
 #pragma unroll
 for(int h=32;h<THREADS;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)shared[j*THREADS+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float other=shared[j*THREADS+(tid^h)];v[j]=(tid&h)?other-v[j]:v[j]+other;}
  __syncthreads();}
 #pragma unroll
 for(int h=1;h<V;h*=2){float next[V];
  #pragma unroll
  for(int j=0;j<V;++j)next[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=next[j];}
 const float scale=1.0f/sqrtf(float(B));
 #pragma unroll
 for(int j=0;j<V;++j){int i=tid+j*THREADS;Y[base+i]=__float2half_rn(v[j]*scale);}
}
void silu_mul_fwht_cuda(const void*x,const void*u,const void*d,void*y,int n,int block,cudaStream_t s){
 if(block!=2048)return;transform_silu_mul<2048,256><<<n/2048,256,0,s>>>((const half*)x,(const half*)u,(const signed char*)d,(half*)y,n);
}
