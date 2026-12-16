#!/usr/bin/env python
"""Calibrate candidates -> search a new block combination -> export selected G.
Candidate construction necessarily performs trial quantization. No test split is
accepted by the search stage, and no 32-layer/14C9D9E choice is hard-coded.
"""
import argparse,json,time,gc,shutil
from pathlib import Path
from .runtime import *
from .export_metadata import copy_configuration, public_metadata


def verify_candidates(work,manifest):
    for block in manifest['blocks']:
        for m in block['matrices']:
            for family,expected in m['candidate_stats'].items():
                path=artifact_path(work,m,family)
                actual=dict(size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
                if actual!=expected:raise ValueError('Candidate changed since preparation: '+str(path))

@torch.inference_mode()
def search(work,schedule,passes,device,min_improvement=1e-6):
    cfg=json.loads((work/'config.json').read_text());check_source(cfg)
    manifest=json.loads((work/'candidates.json').read_text());verify_candidates(work,manifest)
    if any(x not in manifest['families'] for x in schedule):raise ValueError('Unknown family in schedule')
    token_path=work/'search_tokens.pt';samples=torch.load(token_path,weights_only=True)
    fingerprint=dict(config_sha256=sha(work/'config.json'),manifest_sha256=sha(work/'candidates.json'),tokens_sha256=sha(token_path),schedule=schedule,passes=passes,min_improvement=min_improvement)
    checkpoint=work/'search_progress.json'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        if state['fingerprint']!=fingerprint:raise ValueError('Search settings changed; use a fresh run directory')
    else:state=dict(fingerprint=fingerprint,choices=['C']*len(manifest['blocks']),history=[],next_trial=0)
    model=load_model(cfg,device)
    for block,choice in zip(manifest['blocks'],state['choices']):apply_block(model,work,block,choice,device)
    best=score(model,samples,device)
    if 'best' in state and abs(best['nll']-state['best']['nll'])>1e-6:raise ValueError('Resume NLL differs from checkpoint')
    state.setdefault('initial',best.copy());state['best']=best
    tasks=[(p,f,b['index']) for p in range(passes) for f in schedule for b in manifest['blocks']]
    start=time.time()
    for j in range(state['next_trial'],len(tasks)):
        p,f,i=tasks[j];old=state['choices'][i]
        if f==old:
            state['next_trial']=j+1;save(checkpoint,state);continue
        block=manifest['blocks'][i]
        apply_block(model,work,block,f,device);trial=score(model,samples,device)
        accept=trial['nll']<best['nll']-min_improvement
        if accept:best=trial;state['choices'][i]=f
        else:apply_block(model,work,block,old,device)
        state['history'].append(dict(pass_index=p,block=i,candidate=f,previous=old,trial=trial,accepted=accept,best=best.copy()))
        state.update(best=best.copy(),next_trial=j+1,elapsed_this_invocation_seconds=time.time()-start)
        save(checkpoint,state)
        print('search',j+1,'/',len(tasks),'block',i,f,'accept',accept,'PPL',best['ppl'],flush=True)
    checked=score(model,samples,device)
    assert abs(checked['nll']-best['nll'])<=1e-6
    state.update(complete=True,block_count=len(manifest['blocks']),counts={f:state['choices'].count(f) for f in manifest['families']},objective='end-to-end validation NLL',global_optimum_claim=False,test_data_read=False,selection_tokens_sha256=sha(token_path),final_score_rechecked=True)
    save(work/'selection.json',state)
    return state


def export(work,destination):
    cfg=json.loads((work/'config.json').read_text());check_source(cfg)
    manifest=json.loads((work/'candidates.json').read_text());verify_candidates(work,manifest)
    sel=json.loads((work/'selection.json').read_text())
    if not sel.get('complete'):raise ValueError('Search must finish before final export')
    if sel['fingerprint']['config_sha256']!=sha(work/'config.json') or sel['fingerprint']['manifest_sha256']!=sha(work/'candidates.json') or sel['selection_tokens_sha256']!=sha(work/'search_tokens.pt'):raise ValueError('Frozen selection inputs changed')
    if destination.exists():raise FileExistsError('Export target already exists; choose a new directory')
    staging=destination.with_name(destination.name+'.incomplete')
    if staging.exists():raise FileExistsError('Incomplete export exists; inspect it before retrying')
    staging.mkdir(parents=True);(staging/'configuration').mkdir()
    model_dir=Path(cfg['model'])
    for name in ['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','tokenizer.model','added_tokens.json','chat_template.jinja']:
        if (model_dir/name).exists():copy_configuration(model_dir/name, staging/'configuration'/name)
    for name in ('LICENSE', 'LICENSE.txt', 'NOTICE', 'Notice', 'NOTICE.txt', 'USE_POLICY.md'):
        if (model_dir / name).is_file():
            shutil.copy2(model_dir / name, staging / name)
    shutil.copy2(work/'high_precision.pt',staging/'high_precision.pt')
    out_blocks=[];total=0
    for block,family in zip(manifest['blocks'],sel['choices']):
        new=dict(index=block['index'],family=family,matrices=[])
        for m in block['matrices']:
            relative=f"weights/block{block['index']:04d}/{m['name']}.pt";dst=staging/relative;dst.parent.mkdir(parents=True,exist_ok=True)
            source=artifact_path(work,m,family);shutil.copy2(source,dst)
            source_sha=sha(source);assert sha(dst)==source_sha
            new['matrices'].append(dict(weight_key=m['weight_key'],artifact=relative,sha256=source_sha,shape=m['shape']));total+=1
        out_blocks.append(new)
    save(staging/'manifest.json',dict(format_version=1,method='G',blocks=out_blocks,matrices=total,weight_bits=4,scale_bits=4,group_size=cfg['group_size'],runtime='DCQ-SA packed W4A16',selection=public_metadata(sel),source_model_signature=public_metadata(cfg['model_signature']),high_precision_sha256=sha(staging/'high_precision.pt')))
    save(staging / 'search_config.json', public_metadata(cfg))
    save(staging / 'sampling.json', public_metadata(json.loads((work / 'sampling.json').read_text())))
    staging.rename(destination)
    save(work/'export_complete.json',dict(path=str(destination),matrices=total,selection_sha256=sha(work/'selection.json')))
    print('exported',destination,flush=True)


def import_legacy(args,work):
    legacy=Path(args.legacy_dir).resolve();cfg=base_config(args)
    original=json.loads((legacy/'config.json').read_text())
    if cfg['group_size']!=original['group_size']:raise ValueError('Legacy group size differs')
    work.mkdir(parents=True,exist_ok=True)
    if (work/'config.json').exists():raise FileExistsError('Legacy import requires a fresh run directory')
    cfg['origin']='import-existing-CDE-with-fresh-search';save(work/'config.json',cfg)
    files=sorted((legacy/'models/C').glob('layer*.pt'));blocks={}
    for path in files:
        a=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        key=a['weight_key'];parts=key.split('.')
        if parts[:2]!=['model','layers']:raise ValueError('Legacy adapter expects model.layers; fresh calibration has dynamic discovery')
        i=int(parts[2]);name='.'.join(parts[3:-1])
        m=dict(name=name,weight_key=key,shape=a['shape'],candidates={},candidate_stats={})
        for f in ['C','D','E']:
            p=legacy/'models'/f/path.name
            m['candidates'][f]=str(p);m['candidate_stats'][f]=dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
        blocks.setdefault(i,dict(index=i,matrices=[]))['matrices'].append(m)
    if sorted(blocks)!=list(range(len(blocks))):raise ValueError('Noncontiguous block indices')
    # Discover actual model config without instantiating its parameter storage.
    with torch.device('meta'):
        model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.model,local_files_only=True),torch_dtype=torch.float16)
    _,expected=discover(model,args.group_size)
    expected_keys={m['weight_key']:m['shape'] for b in expected for m in b['matrices']}
    actual={m['weight_key']:m['shape'] for b in blocks.values() for m in b['matrices']}
    if expected_keys!=actual:raise ValueError('Legacy candidates do not fit requested model architecture')
    del model
    fsel=json.loads((legacy/'F_selection.json').read_text())
    ids,meta=read_tokens(args.validation_data,args.model)
    if meta['token_sha256']!=fsel['validation_token_sha256']:raise ValueError('Legacy validation tokens differ')
    starts=fsel['starts'];length=fsel['sequence_length'];ss=torch.stack([ids[s:s+length] for s in starts]);torch.save(ss,work/'search_tokens.pt')
    sampling=dict(validation=meta,search_starts=starts,sequence_length=length,imported_selection_windows=True,test_data_read=False)
    save(work/'sampling.json',sampling);shutil.copy2(legacy/'models/high_precision.pt',work/'high_precision.pt')
    save(work/'candidates.json',dict(block_path='model.layers',blocks=[blocks[i] for i in sorted(blocks)],families=['C','D','E'],source='legacy candidates; old block choices intentionally ignored',group_size=cfg['group_size']))
    save(work/'prepare_complete.json',dict(complete=True,imported=True))


def base_config(args):
    if not args.model:raise ValueError('--model is required for prepare/import')
    return dict(model=str(Path(args.model).resolve()),model_signature=signature(args.model),train_data_sha256=sha(args.train_data) if args.train_data else None,validation_data_sha256=sha(args.validation_data) if args.validation_data else None,train_data=str(Path(args.train_data).resolve()) if args.train_data else None,validation_data=str(Path(args.validation_data).resolve()) if args.validation_data else None,group_size=args.group_size,sequence_length=args.sequence_length,calibration_samples=args.calibration_samples,local_validation_samples=args.local_validation_samples,search_samples=args.search_samples,seed=args.seed,search_seed=args.search_seed,rotation_seed=args.rotation_seed,damping=args.damping,mse_grid=args.mse_grid,outer_rounds=args.outer_rounds,cg_steps=args.cg_steps,weight_bits=4,scale_bits=4,codebook_centers=16,table_dtype='float16')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','prepare','search','export','import-legacy'],default='all')
    p.add_argument('--run-dir',required=True);p.add_argument('--model');p.add_argument('--train-data');p.add_argument('--validation-data');p.add_argument('--legacy-dir');p.add_argument('--export-dir')
    p.add_argument('--device',default='cuda');p.add_argument('--group-size',type=int,default=128);p.add_argument('--sequence-length',type=int,default=2048)
    p.add_argument('--calibration-samples',type=int,default=128);p.add_argument('--local-validation-samples',type=int,default=8);p.add_argument('--search-samples',type=int,default=32)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--search-seed',type=int,default=1);p.add_argument('--rotation-seed',type=int,default=20251101)
    p.add_argument('--damping',type=float,default=.01);p.add_argument('--mse-grid',type=int,default=20);p.add_argument('--outer-rounds',type=int,default=2);p.add_argument('--cg-steps',type=int,default=8)
    p.add_argument('--schedule',default='E,D',help='Default reproduces G: all E trials, then all D trials; C,E,D allows revisiting C')
    p.add_argument('--passes',type=int,default=1);p.add_argument('--min-improvement',type=float,default=1e-6)
    a=p.parse_args()
    if a.group_size<2 or a.group_size%2 or a.sequence_length<2 or a.passes<1 or a.outer_rounds<0 or a.cg_steps<1 or a.mse_grid<2 or a.min_improvement<0 or a.damping<=0:raise ValueError('Invalid numeric setting')
    if min(a.calibration_samples,a.local_validation_samples,a.search_samples)<1:raise ValueError('Sample counts must be positive')
    if not [x.strip() for x in a.schedule.split(',') if x.strip()]:raise ValueError('Empty search schedule')
    work=output_path(a.run_dir);work.mkdir(parents=True,exist_ok=True)
    if a.stage=='import-legacy':
        if not a.legacy_dir or not a.validation_data:raise ValueError('Import requires --legacy-dir and --validation-data')
        import_legacy(a,work);return
    if a.stage in ['prepare','all']:
        if not a.train_data or not a.validation_data:raise ValueError('Prepare requires train and validation data; search does not use test data')
        cfg=base_config(a);path=work/'config.json'
        if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('Preparation configuration changed; use a new run directory')
        save(path,cfg)
        if not (work/'prepare_complete.json').exists():
            from .prepare import prepare
            prepare(cfg,work,a.device)
        else:check_source(cfg)
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if a.stage in ['search','all']:search(work,[x.strip() for x in a.schedule.split(',') if x.strip()],a.passes,a.device,a.min_improvement)
    if a.stage in ['export','all']:
        destination=output_path(a.export_dir) if a.export_dir else work/'exported_G'
        export(work,destination)

if __name__=='__main__':main()
