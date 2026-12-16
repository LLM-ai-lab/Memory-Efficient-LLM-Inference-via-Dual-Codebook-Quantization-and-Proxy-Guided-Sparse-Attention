"""Portable model discovery, data handling and dense reference loading for G."""
import os,sys,json,hashlib,math
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import torch
import numpy as np
from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
from .backend.quant_core import decode

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()

def signature(model_dir):
    p=Path(model_dir).resolve()
    files=[x for x in p.iterdir() if x.is_file() and (x.suffix in ['.json','.safetensors'] or x.name.startswith('pytorch_model'))]
    return dict(path=str(p),config_sha256=sha(p/'config.json'),files={x.name:dict(size=x.stat().st_size,mtime_ns=x.stat().st_mtime_ns) for x in sorted(files)})

def check_source(config):
    if signature(config['model'])!=config['model_signature']:
        raise ValueError('Model source changed since preparation; create a new run directory.')

def output_path(path):
    return Path(path).resolve()

def discover(model,group_size):
    if getattr(model.config,'num_local_experts',0)>0 or getattr(model.config,'num_experts',0)>0:
        raise ValueError('MoE calibration/routing is not supported by this dense-model adapter.')
    block_path=next((p for p in ['model.layers','transformer.h','gpt_neox.layers'] if _has(model,p)),None)
    if block_path is None:raise ValueError('Unsupported decoder structure; add a block adapter instead of guessing layer names.')
    blocks=model.get_submodule(block_path)
    if not isinstance(blocks,torch.nn.ModuleList):raise ValueError('Decoder blocks must be an nn.ModuleList')
    records=[]
    for i,block in enumerate(blocks):
        mats=[]
        for name,mod in block.named_modules():
            if isinstance(mod,torch.nn.Linear):
                if mod.in_features%(group_size*2):raise ValueError(f'{block_path}.{i}.{name}: input width must be divisible by 2*group_size for current nibble format')
                mats.append(dict(name=name,weight_key=f'{block_path}.{i}.{name}.weight',shape=list(mod.weight.shape)))
        if not mats:raise ValueError('Block contains no supported nn.Linear; fused/Conv1D models need an adapter.')
        records.append(dict(index=i,matrices=mats))
    return block_path,records

def _has(model,path):
    try:model.get_submodule(path);return True
    except AttributeError:return False

def load_model(config,device='cuda'):
    return AutoModelForCausalLM.from_pretrained(config['model'],torch_dtype=torch.float16,attn_implementation='sdpa',local_files_only=True).to(device).eval()

def read_tokens(path,model):
    path=Path(path).resolve()
    if path.suffix=='.pt':
        ids=torch.load(path,map_location='cpu',weights_only=True)
        if isinstance(ids,dict):ids=ids['input_ids']
        ids=ids.flatten().long()
    else:
        if path.suffix=='.parquet':
            import pyarrow.parquet as pq
            text='\n\n'.join(t or '' for t in pq.read_table(path,columns=['text'])['text'].to_pylist())
        elif path.suffix=='.txt':text=path.read_text()
        else:raise ValueError('Data must be .parquet(text column), .txt, or .pt(input_ids)')
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
        ids=tok(text,add_special_tokens=False,return_tensors='pt').input_ids[0]
    if ids.numel()==0:raise ValueError('Empty token stream')
    return ids,dict(path=str(path),file_sha256=sha(path),token_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),tokens=ids.numel())

def windows(ids,n,length,rng,excluded=()):
    pool=[i for i in range(0,len(ids)-length+1,length) if i not in set(excluded)]
    if n>len(pool):raise ValueError(f'Requested {n} nonoverlapping windows, only {len(pool)} available')
    starts=rng.choice(pool,size=n,replace=False).tolist()
    return torch.stack([ids[s:s+length] for s in starts]),starts

@torch.inference_mode()
def score(model,samples,device='cuda'):
    total=0.;count=0
    for row in samples:
        x=row.unsqueeze(0).to(device)
        logits=model(x,use_cache=False).logits[0,:-1].float()
        loss=torch.nn.functional.cross_entropy(logits,x[0,1:],reduction='none')
        total+=loss.double().sum().item();count+=loss.numel()
    if not math.isfinite(total):raise ValueError('Nonfinite validation loss')
    return dict(nll=total,tokens=count,ppl=math.exp(total/count))


def artifact_path(work,matrix,family):
    p=Path(matrix['candidates'][family]);return p if p.is_absolute() else Path(work)/p

@torch.inference_mode()
def apply_block(model,work,block,family,device='cuda'):
    for matrix in block['matrices']:
        a=torch.load(artifact_path(work,matrix,family),map_location='cpu',weights_only=True)
        if a['weight_key']!=matrix['weight_key'] or a['shape']!=matrix['shape']:raise ValueError('Candidate metadata mismatch')
        model.get_parameter(matrix['weight_key']).copy_(decode(a,device=device))

@torch.inference_mode()
def load_export(folder,device='cuda'):
    """Reference correctness loader: only exported files needed; expands to FP16."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    cfg=AutoConfig.from_pretrained(folder/'configuration',local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.float16,attn_implementation='sdpa')
    assigned=set()
    hp=torch.load(folder/'high_precision.pt',map_location='cpu',weights_only=True,mmap=True)
    for key,value in hp.items():
        set_module_tensor_to_device(model,key,device,value=value);assigned.add(key)
    for block in manifest['blocks']:
        for m in block['matrices']:
            a=torch.load(folder/m['artifact'],map_location='cpu',weights_only=True)
            if a['weight_key']!=m['weight_key']:raise ValueError('Exported key mismatch')
            set_module_tensor_to_device(model,m['weight_key'],device,value=decode(a,device));assigned.add(m['weight_key'])
    if assigned!=set(model.state_dict()):raise ValueError('Incomplete exported state')
    model.tie_weights();model.to(device);model.eval();model.config.use_cache=False
    if any(x.is_meta for x in model.parameters()) or any(x.is_meta for x in model.buffers()):raise ValueError('Uninitialized meta tensor')
    return model
