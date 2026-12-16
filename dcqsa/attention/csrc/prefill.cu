#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__device__ __forceinline__ int proxy4(int x){
 int a=x<0?-x:x;int z=min((a+9)/18,7);return x<0?-z:z;
}
// One warp owns one whole token row. Persistent layout is unchanged.
__global__ void initialize_routed_kv(const half* K,const half* V,
 signed char* KC,half* KS,signed char* VC,half* VS,unsigned char* P,half* HOT,
 int H,int N,int C,int capacity,int sink){
 int lane=threadIdx.x&31;
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 if(row<2*H*N){
  int side=row/(H*N),h=(row/N)%H,t=row%N;
  const half* x=(side?V:K)+(h*N+t)*128;
  float f[4];float m=0.f;
  #pragma unroll
  for(int i=0;i<4;++i){f[i]=__half2float(x[lane*4+i]);m=fmaxf(m,fabsf(f[i]));}
  #pragma unroll
  for(int delta=16;delta;delta>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,delta));
  // PyTorch scalar division by 127 is multiplication by its FP32 reciprocal.
  float scale=fmaxf(m,1.e-8f)*(1.f/127.f);
  int code[4];unsigned packed8=0,packed4=0;
  #pragma unroll
  for(int i=0;i<4;++i){
   code[i]=max(-127,min(127,__float2int_rn(__fdiv_rn(f[i],scale))));
   packed8|=(unsigned(code[i])&255u)<<(i*8);
   packed4|=(unsigned(proxy4(code[i]))&15u)<<(i*4);
  }
  signed char* out=(side?VC:KC)+(h*C+t)*128;
  reinterpret_cast<unsigned*>(out)[lane]=packed8;
  if(!side&&P)reinterpret_cast<unsigned short*>(P+(h*C+t)*64)[lane]=(unsigned short)packed4;
  if(lane==0)(side?VS:KS)[h*C+t]=__float2half_rn(scale);
 }
 // Write every ring slot exactly once, including zero padding for short prompts.
 if(row<2*H*capacity){
  int side=row/(H*capacity),h=(row/capacity)%H,slot=row%capacity;
  int t=slot;
  bool valid=t<N;
  if(slot>=sink){
   int recent=capacity-sink;
   int base=sink+slot-sink;
   t=base+((N-1-base)/recent)*recent;
   valid=base<N && t>=max(sink,N-recent) && t<N;
  }
  half* dst=HOT+((side*H+h)*capacity+slot)*128;
  const half* src=(side?V:K)+(h*N+max(0,t))*128;
  #pragma unroll
  for(int i=0;i<4;++i)dst[lane*4+i]=valid?src[lane*4+i]:__float2half(0.f);
 }
}

void run(torch::Tensor k,torch::Tensor v,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor proxy,torch::Tensor hot,int64_t sink,int64_t threads){
 TORCH_CHECK(k.is_cuda() && k.scalar_type()==at::kHalf && k.dim()==3 && k.size(2)==128 && k.is_contiguous());
 TORCH_CHECK(v.sizes()==k.sizes() && v.scalar_type()==at::kHalf && v.is_contiguous());
 int H=k.size(0),N=k.size(1),C=kc.size(1),cap=hot.size(2);
 TORCH_CHECK(N>0 && C>=N && sink>=0 && sink<cap && (threads==128 || threads==256));
 TORCH_CHECK(kc.scalar_type()==at::kChar && vc.scalar_type()==at::kChar && proxy.scalar_type()==at::kByte);
 TORCH_CHECK(ks.scalar_type()==at::kHalf && vs.scalar_type()==at::kHalf && hot.scalar_type()==at::kHalf);
 TORCH_CHECK(kc.sizes()==vc.sizes() && kc.size(0)==H && kc.size(2)==128 && ks.size(0)==H && ks.size(1)==C && ks.sizes()==vs.sizes());
 TORCH_CHECK((!proxy.numel()||(proxy.size(0)==H && proxy.size(1)==C && proxy.size(2)==64)) && hot.size(0)==2 && hot.size(1)==H && hot.size(3)==128);
 for(auto t:{v,kc,ks,vc,vs,proxy,hot})TORCH_CHECK(t.is_cuda() && t.device()==k.device() && t.is_contiguous());
 auto stream=at::cuda::getCurrentCUDAStream();
 int warps=2*H*std::max(N,cap),blocks=(warps+threads/32-1)/(threads/32);
 initialize_routed_kv<<<blocks,threads,0,stream>>>((half*)k.data_ptr(),(half*)v.data_ptr(),kc.data_ptr<signed char>(),(half*)ks.data_ptr(),vc.data_ptr<signed char>(),(half*)vs.data_ptr(),proxy.numel()?proxy.data_ptr<unsigned char>():nullptr,(half*)hot.data_ptr(),H,N,C,cap,sink);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
