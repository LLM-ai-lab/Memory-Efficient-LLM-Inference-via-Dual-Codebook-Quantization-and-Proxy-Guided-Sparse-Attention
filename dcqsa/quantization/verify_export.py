"""Verify a finalized G package without reading original model weight shards."""
import argparse,json
from pathlib import Path
from .runtime import *

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True);p.add_argument('--export-dir');p.add_argument('--device',default='cuda')
    a=p.parse_args();work=output_path(a.run_dir);folder=output_path(a.export_dir) if a.export_dir else work/'exported_G'
    manifest=json.loads((folder/'manifest.json').read_text())
    assert sha(folder/'high_precision.pt')==manifest['high_precision_sha256']
    matrices=0
    for b in manifest['blocks']:
        for m in b['matrices']:
            assert sha(folder/m['artifact'])==m['sha256'];matrices+=1
    assert sha(work/'search_tokens.pt')==manifest['selection']['selection_tokens_sha256']
    samples=torch.load(work/'search_tokens.pt',weights_only=True)
    model=load_export(folder,a.device)
    measured=score(model,samples,a.device);expected=manifest['selection']['best']
    assert measured['tokens']==expected['tokens']
    difference=abs(measured['nll']-expected['nll'])
    assert difference<=1e-6,(measured,expected)
    result=dict(passed=True,artifact_hashes_checked=matrices,high_precision_hash_checked=True,original_weight_shards_read=False,measured=measured,expected=expected,nll_abs_difference=difference)
    save(work/'verification.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
