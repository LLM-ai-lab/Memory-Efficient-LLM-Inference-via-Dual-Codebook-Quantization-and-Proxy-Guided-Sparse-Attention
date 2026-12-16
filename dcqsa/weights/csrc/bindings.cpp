#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
int joint_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,cudaStream_t,int,int,int,int);
int factor_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,cudaStream_t,int,int,int,int);
void fwht_cuda(const void*,const void*,const void*,void*,int,int,int,bool,cudaStream_t);
void mul(torch::Tensor A,torch::Tensor B,torch::Tensor C,torch::Tensor S,torch::Tensor T,torch::Tensor workspace,bool joint,int tk,int tn) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda() && S.is_cuda() && T.is_cuda() && workspace.is_cuda(),"CUDA tensors required");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous() && S.is_contiguous() && T.is_contiguous() && workspace.is_contiguous(),"contiguous tensors required");
  TORCH_CHECK(A.scalar_type()==torch::kFloat16 && C.scalar_type()==torch::kFloat16 && B.scalar_type()==torch::kInt32 && workspace.scalar_type()==torch::kInt32,"invalid tensor dtype");
  TORCH_CHECK(A.dim()==2 && C.dim()==2 && A.size(0)==C.size(0),"invalid A/C shape");
  int m=A.size(0),k=A.size(1),n=C.size(1),dev=A.get_device();
  TORCH_CHECK(m>0 && k>0 && n>0 && k%128==0 && n%256==0,"kernel requires k%128=0 and n%256=0");
  TORCH_CHECK(B.numel()==(int64_t)k*n/8 && workspace.numel()>=n/128*16,"invalid packed weight/workspace size");
  TORCH_CHECK(S.numel()==(joint?(int64_t)(k/128)*(n/8):(int64_t)(k/128)*n),"invalid scale storage size");
  TORCH_CHECK(S.scalar_type()==(joint?torch::kInt32:torch::kFloat32) && T.scalar_type()==(joint?torch::kFloat16:torch::kFloat32) && T.numel()==(joint?256:16),"invalid lookup/scale dtype or size");
  for (auto t : {B,C,S,T,workspace}) TORCH_CHECK(t.get_device()==dev,"tensor device mismatch");
  c10::cuda::CUDAGuard guard(dev);
  auto f=joint?joint_marlin_cuda:factor_marlin_cuda;
  int err=f(A.data_ptr(),B.data_ptr(),C.data_ptr(),S.data_ptr(),T.data_ptr(),m,n,k,workspace.data_ptr(),128,dev,at::cuda::getCurrentCUDAStream(dev),tk,tn,-1,16);
  TORCH_CHECK(err==0,"unsupported Marlin launch configuration: ",err);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fwht(torch::Tensor X,torch::Tensor signs,torch::Tensor Y,int block,bool pre) {
  TORCH_CHECK(X.is_cuda() && signs.is_cuda() && Y.is_cuda() && X.is_contiguous() && signs.is_contiguous() && Y.is_contiguous(),"contiguous CUDA tensors required");
  TORCH_CHECK(X.scalar_type()==torch::kFloat16 && Y.scalar_type()==torch::kFloat16 && signs.scalar_type()==torch::kInt8,"invalid FWHT dtype");
  TORCH_CHECK(X.dim()>=1 && X.numel()>0 && X.numel()<=2147483647LL && block>=32 && block<=8192 && (block & (block-1))==0,"invalid FWHT block or empty input");
  int n=X.size(-1);TORCH_CHECK(X.sizes()==Y.sizes() && signs.numel()==n && n%block==0,"invalid FWHT dimensions");
  TORCH_CHECK(X.get_device()==Y.get_device() && X.get_device()==signs.get_device(),"FWHT device mismatch");
  c10::cuda::CUDAGuard guard(X.get_device());
  fwht_cuda(X.data_ptr(),signs.data_ptr(),nullptr,Y.data_ptr(),X.numel()/n,n,block,pre,at::cuda::getCurrentCUDAStream(X.get_device()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void native_gemv_cuda(const void*,const void*,const void*,const void*,void*,int,int,int,int,cudaStream_t);
void reduce_post_cuda(const void*,const void*,void*,int,int,int,cudaStream_t);
void strict_gemv_cuda(const void*,const void*,const void*,const void*,void*,int,int,int,int,int,cudaStream_t);
void native(torch::Tensor H,torch::Tensor W,torch::Tensor R,torch::Tensor T,torch::Tensor P,int repl){
 TORCH_CHECK(H.is_cuda()&&H.is_contiguous()&&H.dim()==2&&H.size(0)==1&&H.scalar_type()==torch::kFloat16,"H must be 1xK CUDA half");
 int K=H.size(1),N=P.size(1),sp=P.size(0);TORCH_CHECK(K%128==0&&N%256==0&&sp>0&&sp<=K/128,"invalid dimensions");
 TORCH_CHECK(W.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&P.scalar_type()==torch::kFloat32,"invalid dtype");
 TORCH_CHECK(W.numel()==(int64_t)K*N/8&&R.numel()==(int64_t)K*N/1024&&T.numel()==256,"invalid packing");
 for(auto t:{W,R,T,P})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"device/layout mismatch");
 c10::cuda::CUDAGuard guard(H.get_device());native_gemv_cuda(H.data_ptr(),W.data_ptr(),R.data_ptr(),T.data_ptr(),P.data_ptr(),K,N,sp,repl,at::cuda::getCurrentCUDAStream(H.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void post(torch::Tensor P,torch::Tensor D,torch::Tensor Y,int block){
 TORCH_CHECK(P.is_cuda()&&P.dim()==2&&P.scalar_type()==torch::kFloat32&&D.scalar_type()==torch::kInt8&&Y.scalar_type()==torch::kFloat16,"invalid post tensors");
 int N=P.size(1);TORCH_CHECK((block==1024||block==2048||block==4096)&&N%block==0&&Y.numel()==N&&D.numel()==N,"invalid post size");
 for(auto t:{P,D,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==P.get_device(),"device/layout mismatch");
 c10::cuda::CUDAGuard guard(P.get_device());reduce_post_cuda(P.data_ptr(),D.data_ptr(),Y.data_ptr(),N,P.size(0),block,at::cuda::getCurrentCUDAStream(P.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void strict(torch::Tensor H,torch::Tensor W,torch::Tensor R,torch::Tensor T,torch::Tensor Y,int br,int outs,int blocks){
 TORCH_CHECK(H.size(0)==1&&H.scalar_type()==torch::kFloat16&&W.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16,"invalid strict GEMV dtype");
 int K=H.size(1),N=Y.size(1);TORCH_CHECK((K==4096&&br==4096)||(K==14336&&br==2048),"unsupported strict dimensions");
 TORCH_CHECK((outs==4||outs==8)&&N%outs==0&&blocks>0&&blocks<=N/outs&&W.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256,"invalid strict packing");
 for(auto t:{H,W,R,T,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"device/layout mismatch");
 c10::cuda::CUDAGuard guard(H.get_device());strict_gemv_cuda(H.data_ptr(),W.data_ptr(),R.data_ptr(),T.data_ptr(),Y.data_ptr(),K,N,br,outs,blocks,at::cuda::getCurrentCUDAStream(H.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void repack_cuda(const void*,void*,int,int,cudaStream_t);
void repack(torch::Tensor Q,torch::Tensor B,int K,int N){
 TORCH_CHECK(K%128==0&&N%256==0&&Q.numel()==(int64_t)K*N/8&&B.numel()==Q.numel()&&Q.scalar_type()==torch::kInt32&&B.scalar_type()==torch::kInt32,"invalid repack tensors");
 TORCH_CHECK(Q.is_cuda()&&B.is_cuda()&&Q.is_contiguous()&&B.is_contiguous()&&Q.get_device()==B.get_device(),"repack device/layout");
 c10::cuda::CUDAGuard guard(Q.get_device());repack_cuda(Q.data_ptr(),B.data_ptr(),K,N,at::cuda::getCurrentCUDAStream(Q.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void row_wmma_cuda(const void*,const void*,const void*,const void*,void*,void*,int,int,int,int,int,cudaStream_t);
void small(torch::Tensor H,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor P,torch::Tensor Y,int splits,int replicas){
 TORCH_CHECK(H.dim()==2&&Y.dim()==2&&H.size(0)==Y.size(0)&&H.size(0)>0&&H.size(0)<=16,"M must be 1..16");
 int M=H.size(0),K=H.size(1),N=Y.size(1);
 TORCH_CHECK(K%128==0&&N%64==0&&splits>0&&splits<=K/128&&(replicas==8||replicas==16),"invalid small launch");
 TORCH_CHECK(H.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&P.scalar_type()==torch::kFloat32,"dtype mismatch");
 TORCH_CHECK(Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256&&P.numel()==(int64_t)splits*M*N,"invalid storage");
 for(auto t:{H,Q,R,T,P,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"device/layout mismatch");
 c10::cuda::CUDAGuard guard(H.get_device());row_wmma_cuda(H.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),P.data_ptr(),Y.data_ptr(),M,K,N,splits,replicas,at::cuda::getCurrentCUDAStream(H.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fused_strict_cuda(const void*,const void*,const void*,const void*,const void*,void*,int,int,int,int,cudaStream_t);
void fused(torch::Tensor X,torch::Tensor D,torch::Tensor W,torch::Tensor R,torch::Tensor T,torch::Tensor Y,int outs,int blocks){
 TORCH_CHECK(X.dim()==2&&X.size(0)==1&&X.size(1)==4096&&Y.dim()==2&&Y.size(0)==1,"fused requires 1x4096");
 int N=Y.size(1);TORCH_CHECK((outs==4||outs==8)&&N%outs==0&&blocks>0&&blocks<=N/outs,"fused launch");
 TORCH_CHECK(X.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16&&D.scalar_type()==torch::kInt8&&W.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16,"fused dtype");
 TORCH_CHECK(D.numel()==4096&&W.numel()==(int64_t)N*4096/8&&R.numel()==(int64_t)N*4096/1024&&T.numel()==256,"fused packing");
 for(auto t:{X,D,W,R,T,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==X.get_device(),"fused device/layout");
 c10::cuda::CUDAGuard guard(X.get_device());fused_strict_cuda(X.data_ptr(),D.data_ptr(),W.data_ptr(),R.data_ptr(),T.data_ptr(),Y.data_ptr(),4096,N,outs,blocks,at::cuda::getCurrentCUDAStream(X.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int row_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,cudaStream_t,int,int,int,int);
void rowmul(torch::Tensor A,torch::Tensor Q,torch::Tensor C,torch::Tensor S,torch::Tensor T,torch::Tensor workspace){
 int m=A.size(0),k=A.size(1),n=C.size(1),dev=A.get_device();
 TORCH_CHECK(A.scalar_type()==torch::kFloat16&&C.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&S.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&workspace.scalar_type()==torch::kInt32,"invalid dtype");
 TORCH_CHECK(k%128==0&&n%256==0&&C.size(0)==m&&Q.numel()==(int64_t)n*k/8&&S.numel()==(int64_t)n*k/1024&&T.numel()==256&&workspace.numel()>=n/128*16,"invalid shape");
 for(auto t:{A,Q,C,S,T,workspace})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==dev,"invalid device/layout");
 c10::cuda::CUDAGuard guard(dev);int err=row_marlin_cuda(A.data_ptr(),Q.data_ptr(),C.data_ptr(),S.data_ptr(),T.data_ptr(),m,n,k,workspace.data_ptr(),128,dev,at::cuda::getCurrentCUDAStream(dev),-1,-1,-1,16);TORCH_CHECK(err==0,"row Marlin launch ",err);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
int opt_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,int,int,int,int,cudaStream_t);
int opt2_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,int,int,int,int,cudaStream_t);
torch::Tensor linear(torch::Tensor X,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor DI,torch::Tensor DO,torch::Tensor workspace,int BL,int BR,int outs,int blocks,bool fused_pre,bool direct_row,std::vector<int64_t> cfg){
 TORCH_CHECK(X.dim()==2&&X.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&DI.scalar_type()==torch::kInt8&&DO.scalar_type()==torch::kInt8&&workspace.scalar_type()==torch::kInt32,"invalid linear dtype");
 int M=X.size(0),K=X.size(1),N=DO.numel(),dev=X.get_device();
 TORCH_CHECK(cfg.size()==6,"prefill config length");
 TORCH_CHECK((cfg[0]==0||cfg[0]==2||cfg[0]==4)&&(cfg[1]==128||cfg[1]==256)&&(cfg[2]==4||cfg[2]==8||cfg[2]==16||cfg[2]==32)&&cfg[3]>=1&&cfg[3]<=4&&(cfg[4]==256||(cfg[4]==128&&cfg[3]==1))&&cfg[5]>=1&&cfg[5]<=3,"invalid prefill config");
 TORCH_CHECK(M>0&&N%256==0&&K%128==0&&DI.numel()==K&&Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256&&workspace.numel()>=N/128*16,"invalid linear packing");
 TORCH_CHECK((BL==1024||BL==2048||BL==4096)&&N%BL==0&&((K==4096&&BR==4096)||(K==14336&&BR==2048)),"unsupported rotation shape");
 TORCH_CHECK((outs==4||outs==8)&&blocks>0&&blocks<=N/outs,"invalid GEMV launch");
 for(auto t:{X,Q,R,T,DI,DO,workspace})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==dev,"invalid linear device/layout");
 c10::cuda::CUDAGuard guard(dev);auto stream=at::cuda::getCurrentCUDAStream(dev);
 auto mid=torch::empty({M,N},X.options()),out=torch::empty_like(mid);
 if(M==1&&K==4096&&fused_pre){fused_strict_cuda(X.data_ptr(),DI.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),mid.data_ptr(),K,N,outs,blocks,stream);}
 else{
  auto H=torch::empty_like(X);fwht_cuda(X.data_ptr(),DI.data_ptr(),nullptr,H.data_ptr(),M,K,BR,true,stream);
  if(M==1)strict_gemv_cuda(H.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),mid.data_ptr(),K,N,BR,outs,blocks,stream);
  else{
   int err=0;
   if(direct_row)err=row_marlin_cuda(H.data_ptr(),Q.data_ptr(),mid.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,workspace.data_ptr(),128,dev,stream,-1,-1,-1,16);
   else{auto B=torch::empty({K/16,N*2},Q.options());repack_cuda(Q.data_ptr(),B.data_ptr(),K,N,stream);if(cfg[0]){auto fn=cfg[0]==2?opt2_marlin_cuda:opt_marlin_cuda;err=fn(H.data_ptr(),B.data_ptr(),mid.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,workspace.data_ptr(),dev,cfg[1],cfg[2],cfg[3],cfg[4],cfg[5],stream);}else{err=joint_marlin_cuda(H.data_ptr(),B.data_ptr(),mid.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,workspace.data_ptr(),128,dev,stream,-1,-1,-1,16);}}
   TORCH_CHECK(err==0,"linear Marlin launch ",err);
  }
 }
 fwht_cuda(mid.data_ptr(),DO.data_ptr(),nullptr,out.data_ptr(),M,N,BL,false,stream);C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}

void pair_gemv_cuda(const void*,const void*,const void*,const void*,void*,int,int,int,int,int,cudaStream_t);
void pair(torch::Tensor H,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor Y,int br,int outs,int blocks){
 TORCH_CHECK(H.size(0)==1&&H.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16,"invalid pair dtype");
 int K=H.size(1),N=Y.size(1);TORCH_CHECK((K==4096&&br==4096)||(K==14336&&br==2048),"invalid pair size");
 TORCH_CHECK((outs==4||outs==8)&&N%outs==0&&blocks>0&&blocks<=N/outs&&Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256,"pair packing");
 for(auto t:{H,Q,R,T,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"pair device/layout");
 c10::cuda::CUDAGuard guard(H.get_device());pair_gemv_cuda(H.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),Y.data_ptr(),K,N,br,outs,blocks,at::cuda::getCurrentCUDAStream(H.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int opt_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,int,int,int,int,cudaStream_t);
void opt(torch::Tensor H,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor Y,torch::Tensor locks,int threads,int replicas,int mb,int tile,int gridmult){
 TORCH_CHECK(H.dim()==2&&Y.dim()==2&&H.size(0)==Y.size(0)&&H.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16&&locks.scalar_type()==torch::kInt32,"invalid opt dtype");
 int M=H.size(0),K=H.size(1),N=Y.size(1);TORCH_CHECK(M>0&&K%128==0&&N%256==0&&(threads==128||threads==256)&&(replicas==4||replicas==8||replicas==16||replicas==32)&&mb>=1&&mb<=4&&(tile==256||(tile==128&&mb==1))&&gridmult>=1&&gridmult<=3,"opt launch");
 TORCH_CHECK(Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256&&locks.numel()>=N/128*16,"opt packing");
 for(auto t:{H,Q,R,T,Y,locks})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"opt device/layout");
 c10::cuda::CUDAGuard guard(H.get_device());int e=opt_marlin_cuda(H.data_ptr(),Q.data_ptr(),Y.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,locks.data_ptr(),H.get_device(),threads,replicas,mb,tile,gridmult,at::cuda::getCurrentCUDAStream(H.get_device()));TORCH_CHECK(e==0,"opt error ",e);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
int opt2_marlin_cuda(const void*,const void*,void*,void*,const void*,int,int,int,void*,int,int,int,int,int,int,cudaStream_t);
void opt2(torch::Tensor H,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor Y,torch::Tensor locks,int threads,int replicas,int mb,int tile,int gridmult){
 TORCH_CHECK(H.dim()==2&&Y.dim()==2&&H.size(0)==Y.size(0)&&H.scalar_type()==torch::kFloat16&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16&&locks.scalar_type()==torch::kInt32,"invalid opt dtype");
 int M=H.size(0),K=H.size(1),N=Y.size(1);TORCH_CHECK(M>0&&K%128==0&&N%256==0&&(threads==128||threads==256)&&(replicas==4||replicas==8||replicas==16||replicas==32)&&mb>=1&&mb<=4&&(tile==256||(tile==128&&mb==1))&&gridmult>=1&&gridmult<=3,"opt launch");
 TORCH_CHECK(Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256&&locks.numel()>=N/128*16,"opt packing");
 for(auto t:{H,Q,R,T,Y,locks})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"opt device/layout");
 c10::cuda::CUDAGuard guard(H.get_device());int e=opt2_marlin_cuda(H.data_ptr(),Q.data_ptr(),Y.data_ptr(),R.data_ptr(),T.data_ptr(),M,N,K,locks.data_ptr(),H.get_device(),threads,replicas,mb,tile,gridmult,at::cuda::getCurrentCUDAStream(H.get_device()));TORCH_CHECK(e==0,"opt error ",e);C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shuffle_cuda(const void*,const void*,const void*,const void*,const void*,void*,int,int,int,int,int,bool,cudaStream_t);
void shuffle(torch::Tensor H,torch::Tensor D,torch::Tensor Q,torch::Tensor R,torch::Tensor T,torch::Tensor Y,int outs,int threads,int blocks,bool fused){
 TORCH_CHECK(H.dim()==2&&H.size(0)==1&&Y.dim()==2&&Y.size(0)==1&&H.scalar_type()==torch::kFloat16&&D.scalar_type()==torch::kInt8&&Q.scalar_type()==torch::kInt32&&R.scalar_type()==torch::kInt32&&T.scalar_type()==torch::kFloat16&&Y.scalar_type()==torch::kFloat16,"invalid shuffle dtype");
 int K=H.size(1),N=Y.size(1);TORCH_CHECK((K==4096||K==14336)&&(!fused||K==4096)&&D.numel()==K,"shuffle shape");
 TORCH_CHECK((outs==4||outs==8||outs==16)&&(threads==128||threads==256)&&K%(threads*8)==0&&N%outs==0&&blocks>0&&blocks<=N/outs&&Q.numel()==(int64_t)N*K/8&&R.numel()==(int64_t)N*K/1024&&T.numel()==256,"shuffle packing");
 for(auto t:{H,D,Q,R,T,Y})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.get_device()==H.get_device(),"shuffle device/layout");
 c10::cuda::CUDAGuard guard(H.get_device());shuffle_cuda(H.data_ptr(),D.data_ptr(),Q.data_ptr(),R.data_ptr(),T.data_ptr(),Y.data_ptr(),K,N,outs,threads,blocks,fused,at::cuda::getCurrentCUDAStream(H.get_device()));C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("opt",&opt);m.def("opt2",&opt2);m.def("shuffle",&shuffle);m.def("pair",&pair);m.def("linear",&linear);m.def("rowmul",&rowmul);m.def("fused",&fused);m.def("small",&small);m.def("mul",&mul);m.def("fwht",&fwht);m.def("native",&native);m.def("repack",&repack);m.def("post",&post);m.def("strict",&strict);}
