"""Install the validated byte-pair prefill kernels for Llama-3-8B."""
import json,types
from pathlib import Path
from .loader import extension
from ..extension import CONFIGS
class InstalledBytePairPrefill:
 def __init__(self,model):
  root=Path(__file__).resolve().parent
  admission=json.loads((root/'trial_admission.json').read_text())
  assert admission['complete'] and admission['exploratory_model_trial'] and not admission['passed_original_five_pct_gate']
  self.configs=admission['configs'];assert self.configs and 'v_proj' not in self.configs
  for file in ('validation.json','extra_validation.json'):
   check=json.loads((root/file).read_text());assert check['complete'] and all(x['bit_equal'] and x['finite'] for x in check['linear_checks']) and all(x['all_output_bits_equal'] for x in check['irregular_table_checks'])
  ext=extension()
  for b,t in json.loads((CONFIGS/'fwht_search.json').read_text())['selected'].items():ext.set_threads(int(b),t)
  self.entries=[];self.extra_bytes=0;self.candidate_calls={leaf:0 for leaf in self.configs}
  for decoder in model.model.layers:
   for leaf,cfg in self.configs.items():
    owner=decoder.self_attn if leaf in ('q_proj','k_proj','o_proj') else decoder.mlp
    layer=getattr(owner,leaf);old=layer.forward;controller=self
    def fused(self,x,_old=old,_cfg=cfg,_leaf=leaf,_controller=controller):
     if x.numel()//self.in_features<=512:return _old(x)
     self.calls+=1;_controller.candidate_calls[_leaf]+=1;shape=x.shape
     y=ext.linear(x.reshape(-1,self.in_features).contiguous(),self.strict_weight,self.scale_data,self.pair_lookup,self.sign_input,self.sign_output,self.workspace,self.B_L,self.B_R,_cfg)
     if self.bias is not None:y=y+self.bias
     return y.reshape(*shape[:-1],self.out_features)
    self.entries.append((layer,old,types.MethodType(fused,layer)))
  self.enabled=False
 def activate(self,on):
  for layer,old,new in self.entries:layer.forward=new if on else old
  self.enabled=bool(on)
