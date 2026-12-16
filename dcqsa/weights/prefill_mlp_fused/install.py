from pathlib import Path
import json,types
from .loader import extension
from ..extension import CONFIGS
class InstalledPrefillMLPFused:
 def __init__(self,model):
  R=Path(__file__).resolve().parent;d=json.loads((R/'search.json').read_text());assert d['complete'] and d['selected'] and all(x['bit_equal'] and x['finite'] for x in d['checks'])
  self.configs={'gemm':[128,1,8,128,1],'bridge_threads':128};self.extra_bytes=0;self.candidate_calls={'mlp':0};self.entries=[]
  ext=extension()
  for b,t in json.loads((CONFIGS/'fwht_search.json').read_text())['selected'].items():ext.set_threads(int(b),t)
  for decoder in model.model.layers:
   mlp=decoder.mlp;g,u,dn=mlp.gate_proj,mlp.up_proj,mlp.down_proj
   assert g.B_L==u.B_L==dn.B_R==2048 and g.bias is None and u.bias is None and dn.bias is None
   def args(l):return (l.strict_weight,l.scale_data,l.pair_lookup,l.sign_input,l.sign_output,l.workspace,l.B_L,l.B_R,[128,1,8,128,1])
   ga,ua,da=args(g),args(u),args(dn);old=mlp.forward;controller=self
   def fused(this,x,_old=old,_ga=ga,_ua=ua,_da=da,_g=g,_u=u,_d=dn,_controller=controller):
    if x.numel()//_g.in_features<=512:return _old(x)
    _controller.candidate_calls['mlp']+=1;shape=x.shape;x=x.reshape(-1,_g.in_features).contiguous()
    gm=ext.linear(x,*_ga,True,False);um=ext.linear(x,*_ua,True,False)
    h=ext.bridge(gm,um,_g.sign_output,_u.sign_output,_d.sign_input,128)
    y=ext.linear(h,*_da,False,True)
    return y.reshape(*shape[:-1],_d.out_features)
   self.entries.append((mlp,old,types.MethodType(fused,mlp)))
 def activate(self,on):
  for m,old,new in self.entries:m.forward=new if on else old
