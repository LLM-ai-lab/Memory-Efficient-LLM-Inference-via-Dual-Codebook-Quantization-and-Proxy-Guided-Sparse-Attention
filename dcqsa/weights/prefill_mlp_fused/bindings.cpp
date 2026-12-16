#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
int e2e_prefill_mlp_fused_pair_prefill_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,int,int,int,int,cudaStream_t);
void run(torch::Tensor H,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor Y,torch::Tensor locks,int threads,int replicas,int mb,int tile,int gridmult){
 TORCH_CHECK(H.dim()==2&&Y.dim()==2&&H.size(0)==Y.size(0)&&H.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kInt32&&Y.scalar_type()==torch::kFloat16&&locks.scalar_type()==torch::kInt32,"invalid opt dtype");
 int M=H.size(0),K=H.size(1),N=Y.size(1);TORCH_CHECK(M>0&&K%128==0&&N%256==0&&threads==128&&(replicas==1||replicas==2||replicas==4)&&mb>=1&&mb<=8&&tile==128&&gridmult>=1&&gridmult<=3,"opt launch");
 TORCH_CHECK(Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==4096&&locks.numel()>=N/128*16,"opt packing");
 for(auto t:{H,Q,R,T,Y,locks})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"opt device/layout");
 c10::cuda::CUDAGuard guard(H.get_device());int e=e2e_prefill_mlp_fused_pair_prefill_cuda(H.data_ptr(),Q.data_ptr(),Y.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,locks.data_ptr(),H.get_device(),threads,replicas,mb,tile,gridmult,at::cuda::getCurrentCUDAStream(H.get_device()));TORCH_CHECK(e==0,"opt error ",e);C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void fwht_cuda(const void*,const void*,const void*,void*,int,int,int,bool,cudaStream_t);
void repack_cuda(const void*,void*,int,int,cudaStream_t);
torch::Tensor linear(torch::Tensor X,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,torch::Tensor locks,int BL,int BR,std::vector<int64_t> cfg,bool pre,bool post){
 TORCH_CHECK(X.dim()==2&&X.scalar_type()==torch::kFloat16&&DI.scalar_type()==torch::kInt8&&DO.scalar_type()==torch::kInt8,"pair linear dtype");
 int M=X.size(0),K=X.size(1),N=DO.numel();TORCH_CHECK(M>1&&DI.numel()==K&&N>0&&K>0&&N%256==0&&K%128==0&&(BL==1024||BL==2048||BL==4096)&&N%BL==0&&(BR==2048||BR==4096)&&K%BR==0&&cfg.size()==5,"pair linear shape/config");
 for(auto z:{X,Q,R,T,DI,DO,locks})TORCH_CHECK(z.is_cuda()&&z.is_contiguous()&&z.get_device()==X.get_device(),"pair linear device/layout");
 TORCH_CHECK(Q.scalar_type()==torch::kInt32&&Q.numel()==(int64_t)N*K/8,"rowwise packing");
 c10::cuda::CUDAGuard guard(X.get_device());auto stream=at::cuda::getCurrentCUDAStream(X.get_device());auto H=pre?torch::empty_like(X):X,mid=torch::empty({M,N},X.options()),out=post?torch::empty_like(mid):mid,packed=torch::empty({K/16,N*2},Q.options());
 // Validate the launch before issuing GPU work, including metadata sizes.
 TORCH_CHECK(R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kInt32&&locks.scalar_type()==torch::kInt32&&R.numel()==(int64_t)N*K/1024&&T.numel()==4096&&locks.numel()>=N/128*16,"pair linear packing");
 TORCH_CHECK(cfg[0]==128&&(cfg[1]==1||cfg[1]==2||cfg[1]==4)&&cfg[2]>=1&&cfg[2]<=8&&cfg[3]==128&&cfg[4]>=1&&cfg[4]<=3,"pair linear launch");
 if(pre) fwht_cuda(X.data_ptr(),DI.data_ptr(),nullptr,H.data_ptr(),M,K,BR,true,stream);repack_cuda(Q.data_ptr(),packed.data_ptr(),K,N,stream);
 run(H,packed,R,T,mid,locks,cfg[0],cfg[1],cfg[2],cfg[3],cfg[4]);
 if(post) fwht_cuda(mid.data_ptr(),DO.data_ptr(),nullptr,out.data_ptr(),M,N,BL,false,stream);C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
void set_fwht_threads(int,int);
void fwht(torch::Tensor X,torch::Tensor D,torch::Tensor Y,int B,bool pre){
 TORCH_CHECK(X.is_cuda()&&X.is_contiguous()&&D.is_cuda()&&D.is_contiguous()&&Y.is_cuda()&&Y.is_contiguous(),"layout");
 TORCH_CHECK(X.dim()==2&&Y.sizes()==X.sizes()&&X.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16&&D.scalar_type()==torch::kInt8&&D.numel()==X.size(1)&&X.size(1)%B==0,"shape/dtype");
 c10::cuda::CUDAGuard guard(X.get_device());
 fwht_cuda(X.data_ptr(),D.data_ptr(),nullptr,Y.data_ptr(),X.size(0),X.size(1),B,pre,at::cuda::getCurrentCUDAStream(X.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void prefill_bridge_cuda(const void*,const void*,const void*,const void*,const void*,void*,int,int,int,cudaStream_t);
torch::Tensor run_bridge(torch::Tensor G,torch::Tensor U,torch::Tensor DG,torch::Tensor DU,torch::Tensor DI,int threads){
 TORCH_CHECK(G.dim()==2&&G.scalar_type()==torch::kFloat16&&U.scalar_type()==G.scalar_type()&&U.sizes()==G.sizes()&&G.size(0)>0&&G.size(1)%2048==0,"shape");
 for(auto t:{G,U,DG,DU,DI})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==G.get_device(),"layout/device");
 for(auto t:{DG,DU,DI})TORCH_CHECK(t.scalar_type()==torch::kInt8&&t.numel()==G.size(1),"sign");
 TORCH_CHECK(threads==32||threads==64||threads==128||threads==256||threads==512||threads==1024,"threads");
 c10::cuda::CUDAGuard guard(G.get_device());auto H=torch::empty_like(G);
 prefill_bridge_cuda(G.data_ptr(),U.data_ptr(),DG.data_ptr(),DU.data_ptr(),DI.data_ptr(),H.data_ptr(),G.size(0),G.size(1),threads,at::cuda::getCurrentCUDAStream(G.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();return H;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("bridge",&run_bridge);m.def("run",&run);m.def("linear",&linear);m.def("fwht",&fwht);m.def("set_threads",&set_fwht_threads);}
