#include <torch/extension.h>
torch::Tensor fused_lag_route_attention_cuda(
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
 torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,torch::Tensor,torch::Tensor);
void encode(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);
void quant_q(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
void append_all(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("attend_route",&fused_lag_route_attention_cuda);m.def("encode",&encode);m.def("quant_q",&quant_q);m.def("append_all",&append_all);}
