#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "grouped.h"

// Bind immutable packed projections once at model load. All activations and
// partial buffers are per call, including the returned output.
struct Group {
  std::vector<at::Tensor> weights,scales,tables,input_signs,output_signs;
  DeviceGroup data{};
  int k,n,br,bl,splits,engine,device,count;
  bool gate;
  Group(std::vector<at::Tensor> w,std::vector<at::Tensor> r,std::vector<at::Tensor> t,
        std::vector<at::Tensor> di,std::vector<at::Tensor> dout,int br,int bl,int splits,int engine,bool gate)
    : weights(w),scales(r),tables(t),input_signs(di),output_signs(dout),br(br),bl(bl),splits(splits),engine(engine),gate(gate) {
    count=w.size();
    TORCH_CHECK(count>=1&&count<=3&&r.size()==count&&t.size()==count&&di.size()==count&&dout.size()==count,"projection count");
    device=w[0].get_device(); k=di[0].numel(); n=dout[0].numel();
    TORCH_CHECK(((n==5120&&bl==1024)||(n==13824&&bl==512))&&((k==5120&&br==1024)||(k==13824&&br==512)),"unsupported shape");
    TORCH_CHECK(!gate||(count==2&&bl==512),"invalid gate pairing");
    TORCH_CHECK(splits>=1&&splits<=k/128&&engine>=0&&engine<=3,"invalid engine/splits");
    TORCH_CHECK(engine==0||(k/128)%splits==0,"TC split must start at a group boundary");
    for(int i=0;i<count;++i){
      for(const auto& a:{w[i],r[i],t[i],di[i],dout[i]}) TORCH_CHECK(a.is_cuda()&&a.get_device()==device&&a.is_contiguous(),"invalid tensor layout");
      TORCH_CHECK(w[i].scalar_type()==at::kInt&&w[i].numel()==(int64_t)n*k/8&&r[i].scalar_type()==at::kInt&&r[i].numel()==(int64_t)n*k/1024,"invalid packed codes");
      TORCH_CHECK((engine==0&&t[i].scalar_type()==at::kHalf&&t[i].numel()==256)||(engine>0&&t[i].scalar_type()==at::kInt&&t[i].numel()==4096),"invalid LUT");
      TORCH_CHECK(di[i].scalar_type()==at::kChar&&di[i].numel()==k&&dout[i].scalar_type()==at::kChar&&dout[i].numel()==n,"invalid signs");
      data.w[i]=(const unsigned*)w[i].data_ptr();data.r[i]=(const unsigned*)r[i].data_ptr();
      data.table[i]=t[i].data_ptr();data.di[i]=di[i].data_ptr<int8_t>();data.dout[i]=dout[i].data_ptr<int8_t>();
    }
  }
  at::Tensor forward(at::Tensor x){
    TORCH_CHECK(x.is_cuda()&&x.get_device()==device&&x.scalar_type()==at::kHalf&&x.is_contiguous()&&x.numel()==k,"expected one contiguous FP16 activation");
    c10::cuda::CUDAGuard guard(device);
    auto h=at::empty({count,k},x.options());
    auto part=at::empty({count,splits,n},x.options().dtype(at::kFloat));
    auto y=at::empty({gate?1:count,n},x.options());
    grouped_cuda(data,x.data_ptr(),h.data_ptr(),part.data_ptr(),y.data_ptr(),count,k,n,br,bl,splits,gate,engine,at::cuda::getCurrentCUDAStream(device));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  using T=std::vector<at::Tensor>;
  pybind11::class_<Group>(m,"Group")
    .def(pybind11::init<T,T,T,T,T,int,int,int,int,bool>())
    .def("forward",&Group::forward);
}
