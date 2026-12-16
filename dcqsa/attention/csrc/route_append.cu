// 13B MHA adapter for DCQ's four-lane INT4 proxy router. Each warp reads a
// contiguous vector and broadcasts the original query and proxy to four lanes.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__device__ int encode4(int x){
  int magnitude=min((abs(x)+9)/18,7);
  return x<0 ? -magnitude : magnitude;
}

__global__ void append(const half* qkv,const half* cs,const half* sn,half* expanded,
             int8_t* qc,half* qs,unsigned char* qp,int8_t* kc,half* ks,
             int8_t* vc,half* vs,unsigned char* proxy,half* hot,
             int heads,int capacity,int protected_slots,int sink,int pos){
  int h=blockIdx.x,kind=blockIdx.y,lane=threadIdx.x;
  const half* src=qkv+(kind*heads+h)*128;
  half vals[4]; float m=0;
  #pragma unroll
  for(int j=0;j<4;++j){
    int d=lane+j*32;
    half y=src[d];
    if(kind<2){
      half other=src[d^64];
      if(d<64)other=__hneg(other);
      // Explicit FP16 rounding at each point in the original rotary expression.
      y=__hadd_rn(__hmul_rn(y,cs[d]),__hmul_rn(other,sn[d]));
    }
    vals[j]=y; m=fmaxf(m,fabsf(__half2float(y)));
  }
  for(int step=16;step;step/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,step));
  float scale=fmaxf(m,1.e-8f)/127.f;
  half stored=__float2half_rn(scale);
  if(kind==0 && !lane){
    #pragma unroll
    for(int g=0;g<4;++g)qs[h*4+g]=stored;
  }else if(kind>0 && !lane)(kind==1?ks:vs)[h*capacity+pos]=stored;
  int slot=pos<sink ? pos : sink+(pos-sink)%(protected_slots-sink);
  #pragma unroll
  for(int j=0;j<4;++j){
    int d=lane+j*32,code=__float2int_rn(__half2float(vals[j])/scale);
    int a=encode4(code),b=__shfl_down_sync(0xffffffff,a,1);
    unsigned char pair=(a&15)|((b&15)<<4);
    if(kind==0){
      #pragma unroll
      for(int g=0;g<4;++g){
        expanded[(h*4+g)*128+d]=vals[j];
        qc[(h*4+g)*128+d]=code;
        if(!(lane&1))qp[(h*4+g)*64+d/2]=pair;
      }
    }else{
      (kind==1?kc:vc)[(h*capacity+pos)*128+d]=code;
      hot[(((kind-1)*heads+h)*protected_slots+slot)*128+d]=vals[j];
      if(kind==1&&!(lane&1))proxy[(h*capacity+pos)*64+d/2]=pair;
    }
  }
}

at::Tensor append_rotary(at::Tensor qkv,at::Tensor cs,at::Tensor sn,at::Tensor qc,at::Tensor qs,at::Tensor qp,
                         at::Tensor kc,at::Tensor ks,at::Tensor vc,at::Tensor vs,at::Tensor proxy,at::Tensor hot,int pos,int sink){
  TORCH_CHECK(kc.dim()==3&&kc.size(2)==128&&hot.dim()==4,"invalid KV storage rank");
  int h=kc.size(0),c=kc.size(1),p=hot.size(2),dev=kc.get_device();
  TORCH_CHECK(h==40&&c>pos&&pos>=0&&p>sink&&sink>=0,"invalid DCQ MHA state");
  for(auto t:{qkv,cs,sn,qc,qs,qp,kc,ks,vc,vs,proxy,hot}) TORCH_CHECK(t.is_cuda()&&t.get_device()==dev&&t.is_contiguous(),"invalid device or strides");
  for(auto t:{qkv,cs,sn,qs,ks,vs,hot}) TORCH_CHECK(t.scalar_type()==at::kHalf,"expected fp16");
  for(auto t:{qc,kc,vc}) TORCH_CHECK(t.scalar_type()==at::kChar,"expected int8");
  TORCH_CHECK(proxy.scalar_type()==at::kByte&&qp.scalar_type()==at::kByte&&vc.sizes()==kc.sizes()&&ks.numel()==h*c&&vs.numel()==h*c,"KV geometry");
  TORCH_CHECK(proxy.numel()==h*c*64&&hot.numel()==2*h*p*128&&qc.numel()==h*4*128&&qp.numel()==h*4*64&&qs.numel()==h*4,"proxy geometry");
  TORCH_CHECK(qkv.numel()==3*h*128&&cs.numel()==128&&sn.numel()==128,"packed QKV geometry");
  c10::cuda::CUDAGuard guard(dev);
  auto expanded=at::empty({h,4,128},qkv.options());
  append<<<dim3(h,3),32,0,at::cuda::getCurrentCUDAStream(dev)>>>
    ((const half*)qkv.data_ptr(),(const half*)cs.data_ptr(),(const half*)sn.data_ptr(),(half*)expanded.data_ptr(),
    qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),qp.data_ptr<uint8_t>(),kc.data_ptr<int8_t>(),(half*)ks.data_ptr(),
    vc.data_ptr<int8_t>(),(half*)vs.data_ptr(),proxy.data_ptr<uint8_t>(),(half*)hot.data_ptr(),h,c,p,sink,pos);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return expanded;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("append",&append_rotary);}
