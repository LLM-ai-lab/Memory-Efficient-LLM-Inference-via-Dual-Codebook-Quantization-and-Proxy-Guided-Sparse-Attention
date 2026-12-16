"""Fuse only exact G projections; preserve HF attention and activation math."""
import inspect,textwrap,types,hashlib,json
import torch
from .kernel_model import GKernelLinear
from .extension import CONFIGS, get_projection
from transformers.models.llama import modeling_llama as hf
class Projector:
 def __init__(self,layers,kind):
  self.layers=tuple(layers);self.ext=get_projection();self.kind=kind
  self.blocks,self.ratio=json.loads((CONFIGS/'projection_tuning.json').read_text())['chosen'][kind]
  self.args=[[getattr(l,n) for l in layers] for n in ['strict_weight','scale_data','lookup','sign_input','sign_output','B_L']]
  assert all(l.B_R==4096 and l.in_features==4096 and l.bias is None and l.mode=='rowwise' for l in layers)
 def __call__(self,x):
  if x.numel()!=4096:return tuple(l(x) for l in self.layers)
  assert x.dtype==torch.float16
  for l in self.layers:l.calls+=1
  ys=self.ext.run(x.reshape(1,4096).contiguous(),*self.args,self.blocks,self.ratio)
  return tuple(y.reshape(*x.shape[:-1],l.out_features) for y,l in zip(ys,self.layers))
def install(model):
 source=textwrap.dedent(inspect.getsource(hf.LlamaAttention.forward))
 old='''query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)'''
 new='''q, k, v = self._g_projection(hidden_states)
    query_states = q.view(hidden_shape).transpose(1, 2)
    key_states = k.view(hidden_shape).transpose(1, 2)
    value_states = v.view(hidden_shape).transpose(1, 2)'''
 assert source.count(old)==1,'Unsupported HF attention implementation'
 namespace=dict(hf.__dict__);exec(compile(source.replace(old,new),__file__,'exec'),namespace);attention_forward=namespace['forward']
 def mlp_forward(self,x):
  gate,up=self._g_projection(x)
  return self.down_proj(self.act_fn(gate)*up)
 for layer in model.model.layers:
  a=layer.self_attn;a._g_projection=Projector([a.q_proj,a.k_proj,a.v_proj],'qkv');a.forward=types.MethodType(attention_forward,a)
  m=layer.mlp;m._g_projection=Projector([m.gate_proj,m.up_proj],'gateup');m.forward=types.MethodType(mlp_forward,m)
 return dict(hf_attention_source_sha256=hashlib.sha256(source.encode()).hexdigest(),projection_fusion_only=True,qkv=list(model.model.layers[0].self_attn._g_projection.args[-1]),fused_layers=len(model.model.layers))
