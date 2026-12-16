"""Exact two-weight LUT for prefill, with one persistent packed weight layout."""
import json,types
import torch
from .kernel_model import GKernelLinear
from .extension import CONFIGS, get_pair_linear

def packed_pairs(table):
 bits=table.view(torch.int16).int()&65535
 index=torch.arange(256,device=table.device)
 return (bits[:,index&15] | (bits[:,index>>4]<<16)).contiguous()

def forward(self,x):
 if x.numel()==self.in_features:return GKernelLinear.forward(self,x)
 self.calls+=1;shape=x.shape;inp=x.reshape(-1,self.in_features).contiguous();m=inp.shape[0]
 cfg=self.pair_configs['8' if m<=16 else '128' if m<=512 else '2048']
 y=self.pair_ext.linear(inp,self.strict_weight,self.scale_data,self.pair_lookup,self.sign_input,self.sign_output,self.workspace,self.B_L,self.B_R,cfg)
 if self.bias is not None:y=y+self.bias
 return y.reshape(*shape[:-1],self.out_features)

def install_pair_prefill(model):
 ext=get_pair_linear();configs=json.loads((CONFIGS/'pair_prefill_tuning.json').read_text())['shapes'];count=0
 for l in model.modules():
  if isinstance(l,GKernelLinear) and l.mode=='rowwise':
   l.pair_ext=ext;l.pair_configs=configs[f'{l.out_features}x{l.in_features}'];l.register_buffer('pair_lookup',packed_pairs(l.lookup));l.forward=types.MethodType(forward,l);count+=1
 model.pair_prefill_count=count
 return dict(layers=count,extra_lut_bytes=count*16384,weights_duplicated=False)
