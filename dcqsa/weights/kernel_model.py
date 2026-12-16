"""Actual compressed W4A16 G linears; no dense weight cache or fallback."""
import sys,json,math,time
from pathlib import Path
from .extension import CONFIGS, get_extension
import torch
import numpy as np
from torch import nn
from transformers import AutoConfig,AutoModelForCausalLM
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device

NF4=torch.tensor([-1.,-.69619280,-.52507305,-.39491749,-.28444138,-.18477343,-.09105004,0.,.07958029,.16093020,.24611230,.33791524,.44070983,.56261700,.72295684,1.],dtype=torch.float32)

def permutations(device):
    perm=[]
    for i in range(32):
        p=[];col=i//4
        for block in [0,1]:
            for row in [2*(i%4),2*(i%4)+1,2*(i%4+4),2*(i%4+4)+1]:p.append(16*row+col+8*block)
        for j in range(4):perm.extend([x+256*j for x in p])
    perm=np.array(perm).reshape(-1,8)[:,[0,2,4,6,1,3,5,7]].ravel()
    sp=[i+8*j for i in range(8) for j in range(8)]
    return torch.tensor(perm,device=device),torch.tensor(sp,device=device)

def unpack(p):return torch.stack((p&15,p>>4),dim=-1).reshape(p.shape[0],-1)

def pack8(values):
    values=values.int();out=torch.zeros(values.shape[0],values.shape[1]//8,dtype=torch.int32,device=values.device)
    for i in range(8):out|=values[:,i::8]<<(i*4)
    return out.contiguous()

@torch.no_grad()
def pack_q(q):
    n,k=q.shape;perm,_=permutations(q.device)
    w=q.T.contiguous().int().reshape(k//16,16,n//16,16).permute(0,2,1,3).reshape(k//16,n*16)
    return pack8(w.reshape(-1,1024)[:,perm].reshape(k//16,n*16))

def permute_scale(s):
    _,p=permutations(s.device)
    return s.T.contiguous().reshape(-1,64)[:,p].reshape(s.shape[1],s.shape[0]).contiguous()

class GKernelLinear(nn.Module):
    def __init__(self,a,mode='rowwise',bias=None):
        super().__init__();self.mode=mode;self.in_features=a['shape'][1];self.out_features=a['shape'][0];self.calls=0
        assert a['group_size']==128 and 'r' in a
        self.B_L=int(a['B_L']);self.B_R=int(a['B_R']);self.ext=get_extension();self.thread_k=-1;self.thread_n=-1
        q=unpack(a['q'].cuda());r=unpack(a['r'].cuda()) if a.get('r_packed',False) else a['r'].cuda()
        self.register_buffer('packed_weight',None if mode=='rowwise' else pack_q(q));self.register_buffer('scale_data',pack8(permute_scale(r)))
        self.register_buffer('lookup',a['T'].cuda().contiguous());self.register_buffer('sign_input',a['D2'].cuda().contiguous());self.register_buffer('sign_output',a['D1'].cuda().contiguous())
        self.register_buffer('workspace',torch.zeros(self.out_features//128*16,device='cuda',dtype=torch.int32),persistent=False)
        self.splits=8;self.replicas=16;self.threads=128;self.outs=8;self.blocks=min(self.out_features//8,324)
        tuning=CONFIGS/'tuning.json'
        if tuning.exists():
            cfg=json.loads(tuning.read_text())['shapes'].get(f'{self.out_features}x{self.in_features}',dict(splits=8,replicas=16));self.splits=cfg['splits'];self.replicas=cfg['replicas'];self.threads=cfg.get('threads',128)
            self.outs=cfg.get('outs',8);self.blocks=cfg.get('blocks',min(self.out_features//self.outs,324))
        self.cpp=True;self.direct_row=False;self.tuned_prefill=False;self.prefill_cfg={}
        tuning3=CONFIGS/'opt2_tuning.json'
        if tuning3.exists():self.prefill_cfg=json.loads(tuning3.read_text())['shapes'].get(f'{self.out_features}x{self.in_features}',{})
        self.fused_pre=False
        v2=CONFIGS/'v2_tuning.json'
        if v2.exists():
            opt=json.loads(v2.read_text())['chosen'].get(f'{self.out_features}x{self.in_features}',{}).get('1','strict')
            if opt.startswith('fused_'):
                _,o,b=opt.split('_');self.fused_pre=True;self.outs=int(o);self.blocks=int(b)
        if mode in ['strict','rowwise']:
            self.register_buffer('strict_weight',pack8(q));self.register_buffer('strict_r',self.scale_data)
        if bias is None:self.register_parameter('bias',None)
        else:self.bias=nn.Parameter(bias.detach(),requires_grad=False)
    def forward(self,x):
        if x.dtype!=torch.float16:raise ValueError('FP16 activations required')
        self.calls+=1;shape=x.shape;inp=x.reshape(-1,self.in_features).contiguous()
        if self.mode=='rowwise' and self.cpp:
            y=self.ext.linear(inp,self.strict_weight,self.scale_data,self.lookup,self.sign_input,self.sign_output,self.workspace,self.B_L,self.B_R,self.outs,self.blocks,self.fused_pre,self.direct_row,self.prefill_cfg.get('8' if inp.shape[0]<=16 else '128' if inp.shape[0]<=512 else '2048',[0,256,32,4,256,1]) if self.tuned_prefill else [0,256,32,4,256,1])
            if self.bias is not None:y=y+self.bias
            return y.reshape(*shape[:-1],self.out_features)
        h=torch.empty_like(inp)
        fused=h.shape[0]==1 and self.mode=='rowwise' and self.fused_pre
        if not fused:self.ext.fwht(inp,self.sign_input,h,self.B_R,True)
        out=torch.empty((h.shape[0],self.out_features),device=x.device,dtype=torch.float16)
        if h.shape[0]==1 and self.mode=='native':
            part=torch.empty((self.splits,self.out_features),device=x.device,dtype=torch.float32)
            self.ext.native(h,self.packed_weight,self.scale_data,self.lookup,part,self.replicas+(64 if self.threads==256 else 0));self.ext.post(part,self.sign_output,out,self.B_L)
        else:
            mid=torch.empty_like(out)
            if fused:self.ext.fused(inp,self.sign_input,self.strict_weight,self.scale_data,self.lookup,mid,self.outs,self.blocks)
            elif h.shape[0]==1 and self.mode in ['strict','rowwise']:self.ext.strict(h,self.strict_weight,self.strict_r,self.lookup,mid,self.B_R,self.outs,self.blocks)
            else:
                packed=self.packed_weight
                if packed is None:
                    packed=torch.empty((self.in_features//16,self.out_features*2),device=x.device,dtype=torch.int32)
                    self.ext.repack(self.strict_weight,packed,self.in_features,self.out_features)
                self.ext.mul(h,packed,mid,self.scale_data,self.lookup,self.workspace,True,-1,-1)
            self.ext.fwht(mid,self.sign_output,out,self.B_L,False)
        if self.bias is not None:out=out+self.bias
        return out.reshape(*shape[:-1],self.out_features)

@torch.no_grad()
def load_kernel_model(export_dir,mode='optimized',baseline_dir=None,decode_batch_size=1):
    # Static packed layout choice at load, one resident copy in either case.
    # Batch>1 retains the existing Tensor Core kernel: no claimed new speedup.
    if mode=='optimized':mode='rowwise' if decode_batch_size==1 else 'joint'
    folder=Path(export_dir);manifest=json.loads((folder/'manifest.json').read_text());get_extension()
    cfg=AutoConfig.from_pretrained(folder/'configuration',local_files_only=True)
    with init_empty_weights(include_buffers=False):model=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.float16,attn_implementation='sdpa')
    hp=torch.load(folder/'high_precision.pt',weights_only=True,map_location='cpu',mmap=True)
    for k,v in hp.items():set_module_tensor_to_device(model,k,'cuda',value=v)
    count=0
    for b in manifest['blocks']:
        for m in b['matrices']:
            if baseline_dir:
                leaf=m['weight_key'].split('.')[-2];p=Path(baseline_dir)/f"layer{b['index']:02d}.{leaf}.pt"
            else:p=folder/m['artifact']
            a=torch.load(p,weights_only=True,map_location='cpu')
            module_path=m['weight_key'].rsplit('.',1)[0];parent,leaf=module_path.rsplit('.',1)
            old=model.get_submodule(module_path)
            replacement=GKernelLinear(a,mode,bias=old.bias)
            setattr(model.get_submodule(parent),leaf,replacement);count+=1
            if count%56==0:print('compressed linears loaded',count,flush=True)
    model.tie_weights();model.to('cuda').eval();model.config.use_cache=False
    generation_config = folder / 'configuration' / 'generation_config.json'
    if generation_config.is_file():
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(folder / 'configuration', local_files_only=True)
    assert count==manifest['matrices'] and sum(isinstance(m,GKernelLinear) for m in model.modules())==count
    assert not any(p.is_meta for p in model.parameters())
    model.kernel_mode=mode;model.compressed_linear_count=count
    return model
