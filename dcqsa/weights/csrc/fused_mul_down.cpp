#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
void mul_fwht_cuda(const void*,const void*,const void*,void*,int,int,cudaStream_t);
void silu_mul_fwht_cuda(const void*,const void*,const void*,void*,int,int,cudaStream_t);
void strict_gemv_cuda(const void*,const void*,const void*,const void*,void*,int,int,int,int,int,cudaStream_t);
void fwht_cuda(const void*,const void*,const void*,void*,int,int,int,bool,cudaStream_t);
torch::Tensor launch(torch::Tensor gate,torch::Tensor up,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,int64_t BL,int64_t BR,int64_t outs,int64_t blocks,bool silu,const void* residual=nullptr){
 TORCH_CHECK(gate.is_cuda()&&gate.is_contiguous()&&gate.sizes()==up.sizes(),"gate/up shape");TORCH_CHECK(gate.dim()==2&&gate.size(0)==1&&gate.scalar_type()==torch::kFloat16&&up.scalar_type()==torch::kFloat16,"decode FP16 only");
 int K=gate.size(1),N=DO.numel();TORCH_CHECK(K==14336&&BR==2048&&N==4096,"Llama-3-8B down shape");auto H=torch::empty_like(gate),mid=torch::empty({1,N},gate.options()),out=torch::empty_like(mid);auto s=at::cuda::getCurrentCUDAStream();
 if(silu)silu_mul_fwht_cuda(gate.data_ptr(),up.data_ptr(),DI.data_ptr(),H.data_ptr(),K,BR,s);else mul_fwht_cuda(gate.data_ptr(),up.data_ptr(),DI.data_ptr(),H.data_ptr(),K,BR,s);
 strict_gemv_cuda(H.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),mid.data_ptr(),K,N,BR,outs,blocks,s);fwht_cuda(mid.data_ptr(),DO.data_ptr(),residual,out.data_ptr(),1,N,BL,false,s);C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
torch::Tensor fused_mul_down(torch::Tensor a,torch::Tensor u,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,int64_t BL,int64_t BR,int64_t o,int64_t b){return launch(a,u,Q,R,T,DI,DO,BL,BR,o,b,false);}
torch::Tensor fused_silu_down(torch::Tensor a,torch::Tensor u,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,int64_t BL,int64_t BR,int64_t o,int64_t b){return launch(a,u,Q,R,T,DI,DO,BL,BR,o,b,true);}
torch::Tensor fused_silu_down_residual(torch::Tensor a,torch::Tensor u,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,torch::Tensor residual,int64_t BL,int64_t BR,int64_t o,int64_t b){
 TORCH_CHECK(residual.is_cuda()&&residual.is_contiguous()&&residual.scalar_type()==torch::kFloat16&&residual.numel()==4096,"residual must be contiguous CUDA FP16[4096]");
 return launch(a,u,Q,R,T,DI,DO,BL,BR,o,b,true,residual.data_ptr());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&fused_mul_down);m.def("run_silu",&fused_silu_down);m.def("run_silu_residual",&fused_silu_down_residual);}
