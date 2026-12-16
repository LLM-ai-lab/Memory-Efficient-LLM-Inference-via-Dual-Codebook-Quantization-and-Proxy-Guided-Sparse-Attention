"""Generate calibration-dependent C/D/E candidates for a new dense decoder."""
import json,time,gc
from pathlib import Path
from .runtime import *
from .backend.quant_core import initialize,pack_candidate,constrained_gptq,learn_centers,output_error,reconstruct,table
from .backend.rht_utils import rand_signs,make_seed,largest_pow2_divisor,apply_rht,had_on_last_dim
from .backend.obs_utils import gptq_pnuq_quantize

class Captured(Exception):pass

def tree_to(value,device):
    if torch.is_tensor(value):return value.detach().to(device)
    if isinstance(value,tuple):return tuple(tree_to(x,device) for x in value)
    if isinstance(value,list):return [tree_to(x,device) for x in value]
    if isinstance(value,dict):return {k:tree_to(v,device) for k,v in value.items()}
    if value is None or isinstance(value,(int,float,str,bool)):return value
    raise ValueError(f'Unsupported layer kwarg type {type(value)}; add an architecture adapter')

@torch.inference_mode()
def capture(model,block,samples,device):
    chunks=[];template=[]
    def hook(mod,args,kwargs):
        if len(args)>1:raise ValueError('Additional positional block inputs require an architecture adapter')
        hidden=args[0] if args else kwargs['hidden_states']
        chunks.append(hidden.detach().cpu())
        if not template:template.append(tree_to({k:v for k,v in kwargs.items() if k!='hidden_states'},'cpu'))
        raise Captured()
    handle=block.register_forward_pre_hook(hook,with_kwargs=True)
    try:
        for row in samples:
            try:model(row.unsqueeze(0).to(device),use_cache=False)
            except Captured:pass
    finally:handle.remove()
    if len(chunks)!=len(samples):raise ValueError('Failed to capture one input per calibration window')
    return torch.cat(chunks),template[0]

@torch.inference_mode()
def collect(block,hidden,kwargs,matrices,signs,device):
    hs={m['name']:torch.zeros(m['shape'][1],m['shape'][1],device=device) for m in matrices}
    counts={m['name']:0 for m in matrices};handles=[];outputs=[]
    def make_hook(name):
        def fn(mod,args):
            x=args[0].detach().reshape(-1,args[0].shape[-1]).float()
            d2=signs[name][1]
            x=had_on_last_dim(x*d2,largest_pow2_divisor(x.shape[-1])).float()
            hs[name].addmm_(x.T,x,beta=1,alpha=2);counts[name]+=len(x)
        return fn
    for m in matrices:handles.append(block.get_submodule(m['name']).register_forward_pre_hook(make_hook(m['name'])))
    try:
        kw=tree_to(kwargs,device)
        for row in hidden:
            value=block(row.unsqueeze(0).to(device),**kw)
            outputs.append((value[0] if isinstance(value,tuple) else value).detach().cpu())
    finally:
        for h in handles:h.remove()
    for name in hs:
        if counts[name]==0:raise ValueError('No calibration observations for '+name)
        hs[name]/=counts[name]
    return hs,torch.cat(outputs)

@torch.inference_mode()
def candidates(W,H,Hv,extra,cfg):
    gs=cfg['group_size'];damp=cfg['damping']
    q,s,_=gptq_pnuq_quantize(W,H,group_size=gs,damp=damp,scale_method='mse_nf4',mse_grid=cfg['mse_grid'],mse_cmin=.4)
    D,r=initialize(q,s);C=pack_candidate(q,r,D,extra)
    def err(q,r,D):return output_error(W,reconstruct(q,r,table(D),gs),Hv)['relative']
    records={'C_validation_relative':err(q,r,D)}
    q,r,_=constrained_gptq(W,H,D,group_size=gs,damp=damp)
    fixed=pack_candidate(q,r,D,extra);best=fixed;best_loss=err(q,r,D);records['D_validation_relative']=best_loss
    best_label='D';history=[]
    for outer in range(cfg['outer_rounds']):
        D,log=learn_centers(W,H,q,r,D,steps=cfg['cg_steps'])
        loss=err(q,r,D);history.append(dict(round=outer,stage='centers',validation_relative=loss,learning=log))
        if loss<best_loss:best=pack_candidate(q,r,D,extra);best_loss=loss;best_label=f'centers_{outer}'
        q,r,_=constrained_gptq(W,H,D,group_size=gs,damp=damp)
        loss=err(q,r,D);history.append(dict(round=outer,stage='gptq',validation_relative=loss))
        if loss<best_loss:best=pack_candidate(q,r,D,extra);best_loss=loss;best_label=f'gptq_{outer}'
    records.update(E_validation_relative=best_loss,E_selected=best_label,E_history=history)
    return {'C':C,'D':fixed,'E':best},records

@torch.inference_mode()
def prepare(cfg,work,device):
    work=Path(work);check_source(cfg)
    model=load_model(cfg,device);block_path,blocks=discover(model,cfg['group_size']);layers=model.get_submodule(block_path)
    train,tmeta=read_tokens(cfg['train_data'],cfg['model']);val,vmeta=read_tokens(cfg['validation_data'],cfg['model'])
    if tmeta['token_sha256']==vmeta['token_sha256']:raise ValueError('Calibration and validation token streams must be different')
    for ids in [train,val]:
        if ids.min()<0 or ids.max()>=model.config.vocab_size:raise ValueError('Data token id outside model vocabulary')
    length=cfg['sequence_length'];rng=np.random.default_rng(cfg['seed'])
    ts,tstarts=windows(train,cfg['calibration_samples'],length,rng)
    vs,vstarts=windows(val,cfg['local_validation_samples'],length,rng)
    ss,sstarts=windows(val,cfg['search_samples'],length,np.random.default_rng(cfg['search_seed']),vstarts)
    sampling=dict(train=tmeta,validation=vmeta,train_starts=tstarts,local_validation_starts=vstarts,search_starts=sstarts,sequence_length=length,test_data_read=False)
    save(work/'sampling.json',sampling);torch.save(ss,work/'search_tokens.pt')
    keys={m['weight_key'] for b in blocks for m in b['matrices']}
    hp=work/'high_precision.pt'
    if not hp.exists():torch.save({k:v.detach().cpu() for k,v in model.state_dict().items() if k not in keys},hp)
    hidden,kw=capture(model,layers[0],ts,device);vhidden,vkw=capture(model,layers[0],vs,device)
    for block in blocks:
        i=block['index'];layer=layers[i];signs={}
        for m in block['matrices']:
            # Seeds depend on this model's layer index/name, not the old 8B choices.
            signs[m['name']]=tuple(rand_signs(n,make_seed(cfg['rotation_seed'],i,m['name'],side)).to(device) for n,side in zip(m['shape'],['L','R']))
        H,next_hidden=collect(layer,hidden,kw,block['matrices'],signs,device)
        Hv,next_vhidden=collect(layer,vhidden,vkw,block['matrices'],signs,device)
        for m in block['matrices']:
            filename=f"block{i:04d}/{m['name']}.pt"
            m['candidates']={family:f'candidates/{family}/{filename}' for family in ['C','D','E']}
            metric=work/'metrics'/f"block{i:04d}.{m['name']}.json"
            if metric.exists() and all((work/p).exists() for p in m['candidates'].values()):continue
            d1,d2=signs[m['name']];W,bl,br=apply_rht(layer.get_submodule(m['name']).weight.float(),d1,d2)
            extra=dict(shape=m['shape'],weight_key=m['weight_key'],group_size=cfg['group_size'],group_axis=1,D1=d1.cpu().to(torch.int8),D2=d2.cpu().to(torch.int8),B_L=bl,B_R=br,dtype='float16',act_order=False)
            start=time.time();arts,metrics=candidates(W,H[m['name']],Hv[m['name']],extra,cfg)
            for family,a in arts.items():
                p=work/m['candidates'][family];p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(a,tmp);tmp.replace(p)
            save(metric,dict(**metrics,seconds=time.time()-start))
            print('prepared',i,m['name'],metrics['E_validation_relative'],flush=True)
            del W,arts
        hidden,vhidden=next_hidden,next_vhidden;del H,Hv,signs
        save(work/'prepare_progress.json',dict(completed_block=i,total_blocks=len(blocks)))
        gc.collect()
    manifest=dict(block_path=block_path,blocks=blocks,families=['C','D','E'],group_size=cfg['group_size'],weight_bits=4,scale_bits=4,table_shape=[16,16],source='fresh calibration candidates',test_data_read=False)
    # Stat signatures guard against stale/mutated candidate files on resume.
    for block in blocks:
        for m in block['matrices']:
            m['candidate_stats']={f:dict(size=(work/p).stat().st_size,mtime_ns=(work/p).stat().st_mtime_ns) for f,p in m['candidates'].items()}
    save(work/'candidates.json',manifest)
    save(work/'prepare_complete.json',dict(complete=True,blocks=len(blocks),matrices=len(keys)))
    return manifest
