#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
void projection_cuda(const void*,const void**,const void**,const void**,const void**,const void**,void**,void**,void**,const int*,const int*,int,int,int,cudaStream_t);
std::vector<torch::Tensor> run(torch::Tensor X,std::vector<torch::Tensor> Q,std::vector<torch::Tensor> R,std::vector<torch::Tensor> T,std::vector<torch::Tensor> DI,std::vector<torch::Tensor> DO,std::vector<int64_t> bl,int blocks,int ratio){
 int c=Q.size(),dev=X.get_device();TORCH_CHECK((c==2||c==3)&&R.size()==c&&T.size()==c&&DI.size()==c&&DO.size()==c&&bl.size()==c,"projection count");
 TORCH_CHECK(X.is_cuda()&&X.is_contiguous()&&X.scalar_type()==torch::kFloat16&&X.dim()==2&&X.size(0)==1&&X.size(1)==4096,"projection X");
 TORCH_CHECK(blocks>0&&ratio>=1&&ratio<=3,"projection launch");
 c10::cuda::CUDAGuard guard(dev);std::vector<torch::Tensor> mids,outs,hs;const void* qp[3],*rp[3],*tp[3],*dip[3],*dop[3];void* mp[3],*op[3],*hp[3]={};int N[3],BL[3];
 for(int i=0;i<c;++i){N[i]=DO[i].numel();BL[i]=bl[i];TORCH_CHECK((BL[i]==1024||BL[i]==2048||BL[i]==4096)&&N[i]%BL[i]==0&&DI[i].numel()==4096,"projection rotations");
  for(auto t:{Q[i],R[i],T[i],DI[i],DO[i]})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==dev,"projection device/layout");
  TORCH_CHECK(Q[i].scalar_type()==torch::kInt32&&R[i].scalar_type()==torch::kInt32&&T[i].scalar_type()==torch::kFloat16&&DI[i].scalar_type()==torch::kInt8&&DO[i].scalar_type()==torch::kInt8&&Q[i].numel()==(int64_t)N[i]*4096/8&&R[i].numel()==(int64_t)N[i]*4096/1024&&T[i].numel()==256,"projection dtype/packing");
  mids.push_back(torch::empty({1,N[i]},X.options()));outs.push_back(torch::empty_like(mids.back()));mp[i]=mids.back().data_ptr();op[i]=outs.back().data_ptr();qp[i]=Q[i].data_ptr();rp[i]=R[i].data_ptr();tp[i]=T[i].data_ptr();dip[i]=DI[i].data_ptr();dop[i]=DO[i].data_ptr();
  if(c==2){hs.push_back(torch::empty_like(X));hp[i]=hs.back().data_ptr();}
 }
 TORCH_CHECK((c==3&&N[0]==4096&&N[1]==1024&&N[2]==1024&&blocks*ratio<=512&&blocks<=256)||(c==2&&N[0]==14336&&N[1]==14336&&blocks<=1792),"projection supported shapes");
 projection_cuda(X.data_ptr(),qp,rp,tp,dip,dop,mp,op,hp,N,BL,c,blocks,ratio,at::cuda::getCurrentCUDAStream(dev));C10_CUDA_KERNEL_LAUNCH_CHECK();return outs;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
