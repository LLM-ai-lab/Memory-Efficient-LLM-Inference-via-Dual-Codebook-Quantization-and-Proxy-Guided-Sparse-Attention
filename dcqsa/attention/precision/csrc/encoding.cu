#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>
__device__ int p4(int x){int a=min((abs(x)+9)/18,7);return x<0?-a:a;}
__device__ float mx(float a){for(int i=16;i;i>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,i));return a;}
__global__ void encode_kv(const half*K,const half*V,void*KC,half*KS,void*VC,half*VS,unsigned char*P,half*HOT,int H,int N,int C,int offset){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x&31;
 if(row>=2*H*N)return;
 int side=row/(H*N),h=(row/N)%H,t=row%N,pos=t+offset;
 const half*src=(side?V:K)+(h*N+t)*128;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(src[l*4+j]);m=fmaxf(m,fabsf(x[j]));}
 float scale=fmaxf(mx(m),1.e-8f)*(1.f/127.f);
 #ifdef ABL_FP16
 half*dest=static_cast<half*>(side?VC:KC)+(h*C+pos)*128;
 #pragma unroll
 for(int j=0;j<4;j++)dest[l*4+j]=src[l*4+j];
 if(side)return; // V has no scale reduction requirement in optimized follow-up; compiler removes unused m above.
 #endif
 int code[4];unsigned packed=0,proxy=0;
 #pragma unroll
 for(int j=0;j<4;j++){code[j]=max(-127,min(127,__float2int_rn(__fdiv_rn(x[j],scale))));packed|=(unsigned(code[j])&255u)<<(8*j);proxy|=(unsigned(p4(code[j]))&15u)<<(4*j);}
 #ifndef ABL_FP16
 reinterpret_cast<unsigned*>(static_cast<int8_t*>(side?VC:KC)+(h*C+pos)*128)[l]=packed;
 if(l==0)(side?VS:KS)[h*C+pos]=__float2half_rn(scale);
 // On prefill, write each ring slot only for its final occupant.
 int end=offset+N;
 if(pos<4||pos>=max(4,end-60)){
  int slot=pos<4?pos:4+(pos-4)%60;
  half*dst=HOT+((side*H+h)*64+slot)*128;
  #pragma unroll
  for(int j=0;j<4;j++)dst[l*4+j]=src[l*4+j];
 }
 #else
 if(l==0)KS[h*C+pos]=__float2half_rn(scale);
 #endif
 #ifndef ABL_ROUTE8
 if(!side)reinterpret_cast<unsigned short*>(P+(h*C+pos)*64)[l]=proxy;
 #endif
}
__global__ void encode_q(const half*Q,int8_t*QC,half*QS,unsigned char*QP,int H){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x&31;
 if(row>=H*4)return;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(Q[row*128+l*4+j]);m=fmaxf(m,fabsf(x[j]));}
 float s=fmaxf(mx(m),1.e-8f)*(1.f/127.f);unsigned pk=0;
 #pragma unroll
 for(int j=0;j<4;j++){int c=max(-127,min(127,__float2int_rn(__fdiv_rn(x[j],s))));QC[row*128+l*4+j]=c;pk|=(unsigned(p4(c))&15u)<<(4*j);}
 #ifndef ABL_ROUTE8
 reinterpret_cast<unsigned short*>(QP+row*64)[l]=pk;
 #endif
 if(l==0)QS[row]=__float2half_rn(s);
}
void encode(torch::Tensor k,torch::Tensor v,torch::Tensor kc,torch::Tensor ks,torch::Tensor vc,torch::Tensor vs,torch::Tensor proxy,torch::Tensor hot,int64_t offset){
 TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&v.is_contiguous()&&k.scalar_type()==at::kHalf&&v.scalar_type()==at::kHalf);
 int H=k.size(0),N=k.size(1),C=kc.size(1);TORCH_CHECK(offset>=0&&offset+N<=C);
 encode_kv<<<(2*H*N+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>((half*)k.data_ptr(),(half*)v.data_ptr(),kc.data_ptr(),(half*)ks.data_ptr(),vc.data_ptr(),(half*)vs.data_ptr(),(unsigned char*)proxy.data_ptr(),(half*)hot.data_ptr(),H,N,C,offset);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void quant_q(torch::Tensor q,torch::Tensor qc,torch::Tensor qs,torch::Tensor qp){
 encode_q<<<q.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>((half*)q.data_ptr(),qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),(unsigned char*)qp.data_ptr(),q.size(0));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void append_all_kernel(const half*Q,const half*K,const half*V,int8_t*QC,half*QS,void*KC,half*KS,void*VC,half*VS,unsigned char*P,half*HOT,unsigned char*QP,int H,int C,int pos){
 int h=blockIdx.x,w=blockIdx.y,l=threadIdx.x;
 const half*src=w<4?Q+(h*4+w)*128:(w==4?K:V)+h*128;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(src[l*4+j]);m=fmaxf(m,fabsf(x[j]));}
 #ifdef ABL_FP16
 if(w>=4){half*dst=static_cast<half*>(w==4?KC:VC)+(h*C+pos)*128;
  #pragma unroll
  for(int j=0;j<4;j++)dst[l*4+j]=src[l*4+j];
  if(w==5)return;
 }
 #endif
 float scale=fmaxf(mx(m),1.e-8f)*(1.f/127.f);unsigned packed=0,proxy=0;
 #pragma unroll
 for(int j=0;j<4;j++){int c=max(-127,min(127,__float2int_rn(__fdiv_rn(x[j],scale))));packed|=(unsigned(c)&255u)<<(8*j);proxy|=(unsigned(p4(c))&15u)<<(4*j);}
 if(w<4){
  reinterpret_cast<unsigned*>(QC+(h*4+w)*128)[l]=packed;
  if(l==0)QS[h*4+w]=__float2half_rn(scale);
  #ifndef ABL_ROUTE8
  reinterpret_cast<unsigned short*>(QP+(h*4+w)*64)[l]=proxy;
  #endif
 }else{
  #ifndef ABL_FP16
  reinterpret_cast<unsigned*>(static_cast<int8_t*>(w==4?KC:VC)+(h*C+pos)*128)[l]=packed;
  int slot=pos<4?pos:4+(pos-4)%60;half*dst=HOT+(((w-4)*H+h)*64+slot)*128;
  #pragma unroll
  for(int j=0;j<4;j++)dst[l*4+j]=src[l*4+j];
  #endif
  if(l==0)(w==4?KS:VS)[h*C+pos]=__float2half_rn(scale);
  #ifndef ABL_ROUTE8
  if(w==4)reinterpret_cast<unsigned short*>(P+(h*C+pos)*64)[l]=proxy;
  #endif
 }
}
void append_all(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,torch::Tensor vc,torch::Tensor vs,torch::Tensor proxy,torch::Tensor hot,torch::Tensor qp,int64_t pos){
 TORCH_CHECK(q.is_contiguous()&&k.is_contiguous()&&v.is_contiguous()&&pos>=0&&pos<kc.size(1));
 append_all_kernel<<<dim3(q.size(0),6),32,0,at::cuda::getCurrentCUDAStream()>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),kc.data_ptr(),(half*)ks.data_ptr(),vc.data_ptr(),(half*)vs.data_ptr(),(unsigned char*)proxy.data_ptr(),(half*)hot.data_ptr(),(unsigned char*)qp.data_ptr(),q.size(0),kc.size(1),pos);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
