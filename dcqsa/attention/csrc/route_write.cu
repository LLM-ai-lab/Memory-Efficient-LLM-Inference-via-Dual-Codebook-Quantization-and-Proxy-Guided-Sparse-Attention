// The four queries served by each KV head are distinct in Llama-3-8B.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__device__ __forceinline__ int proxy_code(int x) {
  int magnitude=min((abs(x)+9)/18,7);
  return x<0 ? -magnitude : magnitude;
}

template<bool Proxy>
__global__ void rotate_append(const half* q,const half* k,const half* v,const half* cs,const half* sn,
    half* rotary_q,int8_t* qc,half* qs,unsigned char* qp,int8_t* kc,half* ks,
    int8_t* vc,half* vs,unsigned char* proxy,half* hot,int capacity,int hot_count,int sink,int pos) {
  int h=blockIdx.x, w=blockIdx.y, lane=threadIdx.x;
  int query_head=4*h+w;
  const half* src=w<4?q+query_head*128:(w==4?k:v)+h*128;
  half vals[4];float peak=0;
  #pragma unroll
  for(int j=0;j<4;++j){
    int d=lane+32*j;
    half y=src[d];
    if(w!=5){
      half other=src[d^64];
      if(d<64) other=__hneg(other);
      y=__hadd_rn(__hmul_rn(y,cs[d]),__hmul_rn(other,sn[d]));
    }
    vals[j]=y;peak=fmaxf(peak,fabsf(__half2float(y)));
  }
  #pragma unroll
  for(int step=16;step;step/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
  float scale=fmaxf(peak,1.e-8f)/127.f;
  if(lane==0){
    half s=__float2half_rn(scale);
    if(w<4) qs[query_head]=s;
    else (w==4?ks:vs)[h*capacity+pos]=s;
  }
  int slot=pos<sink?pos:sink+(pos-sink)%(hot_count-sink);
  #pragma unroll
  for(int j=0;j<4;++j){
    int d=lane+j*32;
    int code=__float2int_rn(__half2float(vals[j])/scale);
    if(w<4){
      qc[query_head*128+d]=code;
      rotary_q[query_head*128+d]=vals[j];
    }else{
      (w==4?kc:vc)[(h*capacity+pos)*128+d]=code;
      hot[(((w-4)*8+h)*hot_count+slot)*128+d]=vals[j];
    }
    if constexpr(Proxy){
      if(w<5){
        int a=proxy_code(code),b=__shfl_down_sync(0xffffffff,a,1);
        if(!(lane&1)){
          unsigned char packed=(a&15)|((b&15)<<4);
          if(w<4)qp[query_head*64+d/2]=packed;
          else proxy[(h*capacity+pos)*64+d/2]=packed;
        }
      }
    }
  }
}

at::Tensor append8(at::Tensor q,at::Tensor k,at::Tensor v,at::Tensor cs,at::Tensor sn,
    at::Tensor qc,at::Tensor qs,at::Tensor qp,at::Tensor kc,at::Tensor ks,at::Tensor vc,
    at::Tensor vs,at::Tensor proxy,at::Tensor hot,int pos,int sink) {
  TORCH_CHECK(kc.dim()==3&&kc.size(0)==8&&kc.size(2)==128&&hot.dim()==4&&hot.size(0)==2&&hot.size(1)==8&&hot.size(3)==128,"Llama-3-8B KV geometry");
  int c=kc.size(1),p=hot.size(2),dev=kc.get_device();
  TORCH_CHECK(pos>=0&&pos<c&&sink>=0&&sink<p,"position out of bounds");
  for(auto t:{q,k,v,cs,sn,qc,qs,qp,kc,ks,vc,vs,proxy,hot})TORCH_CHECK(t.is_cuda()&&t.get_device()==dev&&t.is_contiguous(),"expected same-device contiguous tensors");
  for(auto t:{q,k,v,cs,sn,qs,ks,vs,hot})TORCH_CHECK(t.scalar_type()==at::kHalf,"expected FP16");
  for(auto t:{qc,kc,vc})TORCH_CHECK(t.scalar_type()==at::kChar,"expected INT8");
  TORCH_CHECK(q.numel()==4096&&k.numel()==1024&&v.numel()==1024&&cs.numel()==128&&sn.numel()==128,"invalid single-row projections");
  TORCH_CHECK(vc.sizes()==kc.sizes()&&ks.numel()==8*c&&vs.numel()==8*c&&qs.numel()==32&&qc.numel()==4096,"invalid quantized state");
  TORCH_CHECK(qp.scalar_type()==at::kByte&&proxy.scalar_type()==at::kByte,"invalid proxy dtype");
  bool route=proxy.numel()>0;
  TORCH_CHECK((route&&proxy.numel()==8*c*64&&qp.numel()==32*64)||(!route&&qp.numel()==0),"invalid proxy layout");
  c10::cuda::CUDAGuard guard(dev);
  auto y=at::empty({8,4,128},q.options());
  auto kernel=route?rotate_append<true>:rotate_append<false>;
  kernel<<<dim3(8,6),32,0,at::cuda::getCurrentCUDAStream(dev)>>>
    ((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)cs.data_ptr(),(half*)sn.data_ptr(),
     (half*)y.data_ptr(),qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),qp.data_ptr<uint8_t>(),
     kc.data_ptr<int8_t>(),(half*)ks.data_ptr(),vc.data_ptr<int8_t>(),(half*)vs.data_ptr(),
     proxy.data_ptr<uint8_t>(),(half*)hot.data_ptr(),c,p,sink,pos);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("append",&append8);}
