#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace cc_prefill_mlp_bridge {
template<int T> __device__ __forceinline__ void hadamard(float (&v)[2048/T],float* shared){
 constexpr int V=2048/T;int tid=threadIdx.x;
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float other=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?other-v[j]:v[j]+other;}
 }
 #pragma unroll
 for(int h=32;h<T;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)shared[j*T+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float other=shared[j*T+(tid^h)];v[j]=(tid&h)?other-v[j]:v[j]+other;}
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<V;h*=2){float tmp[V];
  #pragma unroll
  for(int j=0;j<V;++j)tmp[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=tmp[j];
 }
}

template<int T> __device__ __forceinline__ void hadamard_pair(float (&g)[2048/T],float (&u)[2048/T],float* sh){
 constexpr int V=2048/T;int tid=threadIdx.x;
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){
   float a=__shfl_xor_sync(0xffffffff,g[j],h),b=__shfl_xor_sync(0xffffffff,u[j],h);
   g[j]=(tid&h)?a-g[j]:g[j]+a;u[j]=(tid&h)?b-u[j]:u[j]+b;
  }
 }
 #pragma unroll
 for(int h=32;h<T;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){sh[j*T+tid]=g[j];sh[2048+j*T+tid]=u[j];}
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){
   float a=sh[j*T+(tid^h)],b=sh[2048+j*T+(tid^h)];
   g[j]=(tid&h)?a-g[j]:g[j]+a;u[j]=(tid&h)?b-u[j]:u[j]+b;
  }
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<V;h*=2){float a[V],b[V];
  #pragma unroll
  for(int j=0;j<V;++j){a[j]=(j&h)?g[j^h]-g[j]:g[j]+g[j^h];b[j]=(j&h)?u[j^h]-u[j]:u[j]+u[j^h];}
  #pragma unroll
  for(int j=0;j<V;++j){g[j]=a[j];u[j]=b[j];}
 }
}

template<int T> __global__ void bridge_kernel(const half* G,const half* U,const signed char* DG,
 const signed char* DU,const signed char* DI,half* H,int N){
 constexpr int V=2048/T;
 __shared__ float scratch[4096];
 float g[V],u[V];int base=blockIdx.x*2048,tid=threadIdx.x;
 #pragma unroll
 for(int j=0;j<V;++j){g[j]=__half2float(G[base+j*T+tid]);u[j]=__half2float(U[base+j*T+tid]);}
 hadamard_pair<T>(g,u,scratch);
 const float scale=1.f/sqrtf(2048.f);
 #pragma unroll
 for(int j=0;j<V;++j){
  int i=(base%N)+j*T+tid;
  half gh=__float2half_rn(g[j]*scale*float(DG[i]));
  half uh=__float2half_rn(u[j]*scale*float(DU[i]));
  float x=__half2float(gh);
  half activated=__float2half_rn(x/(1.0f+expf(-x)));
  g[j]=__half2float(__hmul(activated,uh))*float(DI[i]);
 }
 hadamard<T>(g,scratch);
 #pragma unroll
 for(int j=0;j<V;++j)H[base+j*T+tid]=__float2half_rn(g[j]*scale);
}
}

void prefill_bridge_cuda(const void* G,const void* U,const void* DG,const void* DU,const void* DI,
 void* H,int rows,int N,int threads,cudaStream_t stream){
 using namespace cc_prefill_mlp_bridge;
 #define L(T) bridge_kernel<T><<<rows*(N/2048),T,0,stream>>>((const half*)G,(const half*)U,(const signed char*)DG,(const signed char*)DU,(const signed char*)DI,(half*)H,N)
 switch(threads){case 32:L(32);break;case 64:L(64);break;case 128:L(128);break;case 256:L(256);break;case 512:L(512);break;case 1024:L(1024);break;default:throw std::runtime_error("bridge threads");}
 #undef L
}
