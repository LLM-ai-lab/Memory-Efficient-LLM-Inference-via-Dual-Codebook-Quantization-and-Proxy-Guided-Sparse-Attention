#include <torch/extension.h>
torch::Tensor fused_lag_route_attention_cuda(
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,torch::Tensor,torch::Tensor);
void append_proxy(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);
void initial_route(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);
torch::Tensor attend_append_cuda(
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);

torch::Tensor decode_cuda(
 torch::Tensor q,torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor counter,torch::Tensor hot,
 torch::Tensor current,torch::Tensor pm,torch::Tensor pd,torch::Tensor pn,
 torch::Tensor route_code,torch::Tensor route_scale,torch::Tensor joint,torch::Tensor next,
 int64_t n,int64_t block,int64_t sink,int64_t tile,int64_t ring,int64_t mode,
 torch::Tensor trace,torch::Tensor query4,torch::Tensor k,torch::Tensor v,bool initialize){
 TORCH_CHECK(ring==1,"decode append uses the existing ring hot cache");
 #ifdef DCOSA_INLINE_APPEND
 if(!initialize)return attend_append_cuda(q,qc,qs,kc,ks,vc,vs,counter,hot,current,pm,pd,pn,
   route_code,route_scale,joint,next,n,block,sink,tile,ring,mode,trace,query4,k,v);
 #endif
 append_proxy(q,k,v,qc,qs,kc,ks,vc,vs,hot,route_code,query4,n-1,sink);
 if(initialize)initial_route(qc,qs,kc,ks,joint,current,counter,n,current.size(1),hot.size(2)-sink);
 return fused_lag_route_attention_cuda(q,qc,qs,kc,ks,vc,vs,counter,hot,current,pm,pd,pn,
     route_code,route_scale,joint,next,n,block,sink,tile,ring,mode,trace,query4);
}
