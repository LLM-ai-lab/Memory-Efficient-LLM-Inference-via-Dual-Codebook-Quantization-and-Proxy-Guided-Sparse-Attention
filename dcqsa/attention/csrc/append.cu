#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ float maximum(float x) {
  for (int d=16; d; d>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
  return x;
}
__device__ __forceinline__ int int4_code(int x) {
  int a=x<0?-x:x, v=min((a+9)/18,7); return x<0?-v:v;
}
// Four query warps per KV head. K/V scales are warp reductions; the K warp
// packs the exact original INT4 code directly from registers after INT8 RN.
__global__ void append_proxy_kernel(
 const half* q,const half* k,const half* v,int8_t* qc,half* qs,
 int8_t* kc,half* ks,int8_t* vc,half* vs,half* hot,unsigned char* proxy,unsigned char* qproxy,
 int heads,int capacity,int proxy_capacity,int hot_capacity,int sink,int pos) {
 int h=blockIdx.x,w=threadIdx.x>>5,lane=threadIdx.x&31;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(q[(h*4+w)*128+lane+32*j]);m=fmaxf(m,fabsf(x[j]));}
 float s=fmaxf(maximum(m),1.e-8f)/127.f;
 #pragma unroll
 for(int j=0;j<4;j++){
  int d=lane+32*j,c=__float2int_rn(x[j]/s);
  qc[(h*4+w)*128+d]=(int8_t)c;
  int a=int4_code(c),b=__shfl_down_sync(0xffffffff,a,1);
  if((lane&1)==0)qproxy[(h*4+w)*64+d/2]=(unsigned(a)&15u)|((unsigned(b)&15u)<<4);
 }
 if(lane==0)qs[h*4+w]=__float2half_rn(s);
 if(w>=2)return;
 const half* src=w==0?k:v;
 int8_t* code=w==0?kc:vc;half* scale=w==0?ks:vs;
 m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(src[h*128+lane+32*j]);m=fmaxf(m,fabsf(x[j]));}
 s=fmaxf(maximum(m),1.e-8f)/127.f;
 if(lane==0)scale[h*capacity+pos]=__float2half_rn(s);
 int recent=hot_capacity-sink,slot=pos<sink?pos:sink+(pos-sink)%recent;
 #pragma unroll
 for(int j=0;j<4;j++){
  int d=lane+32*j,c=__float2int_rn(x[j]/s);
  code[(h*capacity+pos)*128+d]=(int8_t)c;
  hot[((w*heads+h)*hot_capacity+slot)*128+d]=src[h*128+d];
  if(w==0){
   int a=int4_code(c),b=__shfl_down_sync(0xffffffff,a,1);
   if((lane&1)==0)proxy[(h*proxy_capacity+pos)*64+d/2]=(unsigned(a)&15u)|((unsigned(b)&15u)<<4);
  }
 }
}

// Independent Q/K/V vectors occupy separate CTAs, avoiding serial query then
// KV reductions on only eight SMs. Each vector is reduced by exactly one warp.
__global__ void append_vector_kernel(
 const half*q,const half*k,const half*v,int8_t*qc,half*qs,int8_t*kc,half*ks,
 int8_t*vc,half*vs,half*hot,unsigned char*proxy,unsigned char*qproxy,
 int H,int C,int RC,int cap,int sink,int pos){
 int h=blockIdx.x,w=blockIdx.y,lane=threadIdx.x;
 const half*src=w<4?q+(h*4+w)*128:(w==4?k:v)+h*128;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(src[lane+j*32]);m=fmaxf(m,fabsf(x[j]));}
 float s=fmaxf(maximum(m),1.e-8f)/127.f;
 if(w<4){
  if(lane==0)qs[h*4+w]=__float2half_rn(s);
  #pragma unroll
  for(int j=0;j<4;j++){
   int d=lane+j*32,c=__float2int_rn(x[j]/s);qc[(h*4+w)*128+d]=c;
   int a=int4_code(c),b=__shfl_down_sync(0xffffffff,a,1);
   if(qproxy&&!(lane&1))qproxy[(h*4+w)*64+d/2]=(unsigned(a)&15)|((unsigned(b)&15)<<4);
  }
 }else{
  int kind=w-4;int8_t*code=kind==0?kc:vc;half*scale=kind==0?ks:vs;
  if(lane==0)scale[h*C+pos]=__float2half_rn(s);
  int slot=pos<sink?pos:sink+(pos-sink)%(cap-sink);
  #pragma unroll
  for(int j=0;j<4;j++){
   int d=lane+j*32,c=__float2int_rn(x[j]/s);code[(h*C+pos)*128+d]=c;
   hot[((kind*H+h)*cap+slot)*128+d]=src[d];
   if(kind==0&&proxy){int a=int4_code(c),b=__shfl_down_sync(0xffffffff,a,1);
    if(!(lane&1))proxy[(h*RC+pos)*64+d/2]=(unsigned(a)&15)|((unsigned(b)&15)<<4);}
  }
 }
}

void append_proxy(torch::Tensor q,torch::Tensor k,torch::Tensor v,
 torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor hot,torch::Tensor proxy,torch::Tensor qproxy,
 int64_t pos,int64_t sink){
 TORCH_CHECK(q.is_cuda()&&q.scalar_type()==torch::kFloat16&&q.is_contiguous());
 TORCH_CHECK(k.is_contiguous()&&v.is_contiguous()&&k.scalar_type()==torch::kFloat16&&v.scalar_type()==torch::kFloat16);
 TORCH_CHECK(q.numel()==k.numel()*4&&k.numel()==v.numel()&&k.numel()%128==0);
 TORCH_CHECK(pos>=0&&pos<kc.size(1)&&(!proxy.numel()||pos<proxy.size(1))&&hot.size(2)>sink);
 int heads=k.numel()/128;
 #ifdef DCOSA_APPEND_VECTOR
 append_vector_kernel<<<dim3(heads,6),32,0,at::cuda::getCurrentCUDAStream()>>>(
 #else
 append_proxy_kernel<<<heads,128,0,at::cuda::getCurrentCUDAStream()>>>(
 #endif
  (half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),
  kc.data_ptr<int8_t>(),(half*)ks.data_ptr(),vc.data_ptr<int8_t>(),(half*)vs.data_ptr(),
  (half*)hot.data_ptr(),proxy.numel()?proxy.data_ptr<unsigned char>():nullptr,qproxy.numel()?qproxy.data_ptr<unsigned char>():nullptr,heads,kc.size(1),proxy.size(1),hot.size(2),sink,pos);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
