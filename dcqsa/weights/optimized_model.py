"""Selected exact-G runtime for Llama-8B on A800 (v3 projection fusion)."""
from .kernel_model import load_kernel_model,GKernelLinear
from .projection_fusion import install

def load_optimized_model(export_dir,decode_batch_size=1):
 model=load_kernel_model(export_dir,'optimized',decode_batch_size=decode_batch_size)
 for layer in model.modules():
  if isinstance(layer,GKernelLinear):
   layer.cpp=True
   # Selected prefill remains the validated v2 path. Exploratory tuning is opt-in.
   layer.tuned_prefill=False
 if decode_batch_size==1:model.g_projection_info=install(model)
 else:model.g_projection_info=dict(projection_fusion_only=False,reason='M>1 uses original exact joint Tensor Core path')
 return model
