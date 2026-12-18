import torch
from .kernels import extension
import math
from types import SimpleNamespace
from transformers.cache_utils import Cache
from flash_attn import flash_attn_func

ARMS=('fp16_k4','int8_k8','int8_k4')
class State:
 def __init__(self,H,C,arm,ext=None):
  self.H=H;self.C=C;self.arm=arm;self.ext=ext or extension(arm);self.length=0;self.active=0;self.shape=None
  def empty(shape,dtype=torch.float16):return torch.empty(shape,device='cuda',dtype=dtype)
  dtype=torch.float16 if arm=='fp16_k4' else torch.int8
  self.k=empty((H,C,128),dtype);self.v=empty((H,C,128),dtype)
  self.ks=empty((H,C));self.vs=empty((H,C)) if arm!='fp16_k4' else self.ks
  self.proxy=empty((H,C,64),torch.uint8) if arm!='int8_k8' else self.k
  self.hot=empty((2,H,64,128)) # FP16 arm unused placeholder, included physical memory.
  self.qc=empty((H,4,128),torch.int8);self.qs=empty((H,4));self.qp=empty((H,4,64),torch.uint8)
  P=math.ceil(C/16);S=math.ceil(P**(2/3));NT=math.ceil(S*16/32)
  self.ps=[empty((H*S,),torch.int32) for _ in range(2)]
  self.joint=empty((H,P),torch.float32);self.counter=torch.zeros(H,device='cuda',dtype=torch.int32)
  self.pm=empty((H,NT,4),torch.float32);self.pd=empty((H,NT,4),torch.float32);self.pn=empty((H,NT,4,128),torch.float32)
  self.trace=empty((0,),torch.int64)
 def reset(self):self.length=0;self.active=0;self.shape=None;self.counter.zero_()
 def encode(self,k,v,offset=0):self.ext.encode(k,v,self.k,self.ks,self.v,self.vs,self.proxy,self.hot,offset)
 def append(self,q,k,v,pos):self.ext.append_all(q,k,v,self.qc,self.qs,self.k,self.ks,self.v,self.vs,self.proxy,self.hot,self.qp,pos)
 def quant_q(self,q):self.ext.quant_q(q,self.qc,self.qs,self.qp)
 def views(self,n):
  P=math.ceil(n/16);S=math.ceil(P**(2/3))
  return P,S,[x[:self.H*S].view(self.H,S) for x in self.ps]
 def run(self,q,n,current,target,mode=128):
  return self.ext.attend_route(q,self.qc,self.qs,self.k,self.ks,self.v,self.vs,self.counter,self.hot,current,self.pm,self.pd,self.pn,self.proxy,self.ks,self.joint,target,n,16,4,32,1,mode,self.trace,self.qp)
 def decode(self,q,k,v):
  self.append(q,k,v,self.length);self.length+=1
  P,S,views=self.views(self.length);current=views[self.active];target=views[1-self.active]
  if self.shape!=(P,S):self.run(q,self.length,current,current,-128);self.shape=(P,S)
  out=self.run(q,self.length,current,target);self.active=1-self.active
  return out
 def bytes(self):
  seen={}
  for value in vars(self).values():
   for t in value if isinstance(value,list) else [value]:
    if torch.is_tensor(t):seen[t.untyped_storage().data_ptr()]=t.untyped_storage().nbytes()
  return sum(seen.values())

class AblationCache(Cache):
 def __init__(self,config,capacity,arm,ext=None):
  super().__init__();self.H=config.num_key_value_heads;self.G=config.num_attention_heads//self.H
  self.capacity=capacity
  assert self.G in (1,4)
  self.layers=[State(self.H,capacity,arm,ext) for _ in range(config.num_hidden_layers)]
  self._seen_tokens=0;self.arm=arm;self.stats=[]
 def get_seq_length(self,layer_idx=0):return self.layers[layer_idx].length
 def get_max_cache_shape(self):return None
 def get_usable_length(self,new_seq_length,layer_idx=0):return self.get_seq_length(layer_idx)
 def reset(self):
  for l in self.layers:l.reset()
  self._seen_tokens=0;self.stats=[]
 def attend(self,q,k,v,layer_idx):
  layer=self.layers[layer_idx];n=k.shape[2];kk=k[0].contiguous();vv=v[0].contiguous()
  if layer_idx==0:self._seen_tokens+=n
  if n>1:
   assert layer.length==0
   layer.encode(kk,vv);layer.length=n
   return flash_attn_func(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),causal=True)
  qg=q[0,:,0].reshape(self.H,self.G,128).contiguous()
  if self.G==1:qg=qg.expand(-1,4,-1).contiguous()
  out=layer.decode(qg,kk,vv)
  if layer_idx==0:
   pages,selected,_=layer.views(layer.length)
   self.stats.append(dict(length=layer.length,selected=selected))
  if self.G==1:out=out[:,:1].contiguous()
  return out.reshape(1,1,self.H*self.G,128)
 def allocation(self):return {"ablation_cache":sum(l.bytes() for l in self.layers)}

 def logical(self):
  length = self.get_seq_length()
  heads = self.H * len(self.layers)
  selected = math.ceil(math.ceil(length / 16) ** (2 / 3))
  # FP16 KV uses only a key scale for its INT4 proxy. Its hot buffer is
  # an unused kernel placeholder. Direct INT8 routing aliases the keys.
  fp16 = self.arm == "fp16_k4"
  return {
   "fp16_kv" if fp16 else "codes": heads * length * (512 if fp16 else 256),
   "scales": heads * length * (2 if fp16 else 4),
   "proxy_or_bounds": 0 if self.arm == "int8_k8" else heads * length * 64,
   "fp16_protected": 0 if fp16 else heads * 64 * 512,
   "page_tables": heads * selected * 2 * 4,
  }
