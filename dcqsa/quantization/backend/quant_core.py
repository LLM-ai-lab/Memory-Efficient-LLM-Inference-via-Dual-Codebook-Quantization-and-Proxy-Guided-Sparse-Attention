"""Scale-constrained extension of W4A16Csvd/obs_utils.py.

The original GPTQ feedback loop, damping and group order are retained.
Only the group scale choice and actual FP16 reconstruction grid differ.
"""
import numpy as np
import torch
from .rht_utils import NF4_LUT, pack_int4, unpack_int4, invert_rht
from .obs_utils import gptq_pnuq_quantize, invert_and_chol_upper

def table(D):
    return (D.float()[:, None] * NF4_LUT.to(D.device)[None, :]).half()

def reconstruct(q, r, T, group_size=128):
    return T[(r.long().unsqueeze(-1)*16 + q.reshape(*r.shape,group_size).long()).reshape(-1)].reshape(q.shape) if T.ndim == 1 else reconstruct(q,r,T.flatten(),group_size)

@torch.no_grad()
def initialize(q, s, k=16):
    c = NF4_LUT.to(q.device)[q.long()].reshape(*s.shape, -1)
    a = c.square().sum(-1).flatten().clamp_min(1e-12)
    x = s.flatten()
    D = torch.quantile(x, torch.linspace(0,1,k,device=x.device)).clamp_min(1e-12)
    for _ in range(30):
        r = torch.bucketize(x, (D[1:]+D[:-1])*0.5)
        mass = torch.zeros_like(D).scatter_add_(0,r,a)
        sums = torch.zeros_like(D).scatter_add_(0,r,a*x)
        D = torch.where(mass>0,sums/mass.clamp_min(1e-12),D).sort().values
    r = torch.bucketize(x, (D[1:]+D[:-1])*0.5).reshape(s.shape).to(torch.uint8)
    return D, r

@torch.no_grad()
def select_scale(W, T, h, candidate_count=16):
    # Exhaustive scoring in chunks: actual FP16 table midpoints, FP32 weighted errors.
    best = torch.full((W.shape[0],),float('inf'),device=W.device)
    ri = torch.zeros(W.shape[0],device=W.device,dtype=torch.long)
    for start in range(0,len(T),8):
        t = T[start:start+8].float()
        b = ((t[:,1:]+t[:,:-1])*0.5)[:,None,:].expand(-1,W.shape[0],-1).contiguous()
        w = W[None,:,:].expand(len(t),-1,-1).contiguous()
        qi = torch.searchsorted(b,w)
        y = t[:,None,:].expand(-1,W.shape[0],-1).gather(2,qi)
        losses = ((w-y).square()*h[None,None,:]).sum(-1)
        val, ix = losses.min(0)
        update = val < best
        ri = torch.where(update,ix+start,ri)
        best = torch.minimum(best,val)
    return ri

@torch.no_grad()
def constrained_gptq(W,H,D,group_size=128,damp=0.01):
    # Adapted directly from original gptq_pnuq_quantize; no act-order in source.
    out_dim,in_dim=W.shape
    assert in_dim % group_size == 0
    W=W.float().clone(); H=H.float().clone()
    hdiag=H.diag().clone()
    dead=H.diag()==0
    if dead.any(): H[dead,dead]=1.; W[:,dead]=0.
    H.diagonal().add_(damp*H.diag().mean().clamp_min(1e-8))
    Hinv_U=invert_and_chol_upper(H)
    T=table(D)
    Q=torch.zeros(out_dim,in_dim,dtype=torch.uint8,device=W.device)
    R=torch.zeros(out_dim,in_dim//group_size,dtype=torch.uint8,device=W.device)
    for blk_start in range(0,in_dim,group_size):
        blk_end=blk_start+group_size; gi=blk_start//group_size
        W_blk=W[:,blk_start:blk_end].clone()
        Hinv_blk=Hinv_U[blk_start:blk_end,blk_start:blk_end]
        r=select_scale(W_blk,T,hdiag[blk_start:blk_end])
        R[:,gi]=r.byte()
        grid=T[r].float()
        Err_acc=torch.zeros_like(W_blk)
        for j in range(group_size):
            w_col=W_blk[:,j]
            d=Hinv_blk[j,j].clamp_min(1e-12)
            q_idx=(w_col[:,None]-grid).abs().argmin(-1)
            w_hat=grid.gather(1,q_idx[:,None]).squeeze(-1)
            Q[:,blk_start+j]=q_idx.byte()
            err=(w_col-w_hat)/d
            Err_acc[:,j]=err
            if j+1<group_size:
                W_blk[:,j+1:]-=err[:,None]*Hinv_blk[j,j+1:][None,:]
        if blk_end<in_dim:
            W[:,blk_end:]-=Err_acc@Hinv_U[blk_start:blk_end,blk_end:]
    return Q,R,T

@torch.no_grad()
def output_error(W,Wq,H):
    # H=2 X^T X/N. No damping in measured loss.
    E=Wq.float()-W
    loss=(E*(E@H)).sum().item()*0.5
    denom=(W*(W@H)).sum().item()*0.5
    return dict(mse_per_output=loss/W.shape[0], relative=loss/max(denom,1e-30))

@torch.no_grad()
def learn_centers(W,H,q,r,D,steps=8):
    # Matrix-free preconditioned conjugate gradients on the FULL output quadratic.
    # No per-codebook-center weight copies. Positivity via line segment clipping.
    c=NF4_LUT.to(W.device)[q.long()]
    rid=r.long().flatten(); gs=W.shape[1]//r.shape[1]
    def expand(v): return (c.reshape(*r.shape,gs)*v[r.long(),None]).reshape(W.shape)
    def reduce(v):
        grouped=(v*c).reshape(*r.shape,gs).sum(-1).flatten()
        return torch.zeros_like(D).scatter_add_(0,rid,grouped)
    def op(v): return reduce(expand(v)@H)
    b=reduce(W@H)
    diag=reduce(c*H.diag()[None,:]).clamp_min(1e-12)
    x=D.clone(); resid=b-op(x); z=resid/diag; p=z.clone(); rz=(resid*z).sum()
    records=[]; candidates=[D.clone()]
    for step in range(steps):
        Ap=op(p); denom=(p*Ap).sum()
        if not torch.isfinite(denom) or denom<=1e-30: break
        alpha=rz/denom
        x=x+alpha*p
        delta=x-D
        negatives=delta<0
        frac=min(1.,float(((-0.99*D[negatives])/delta[negatives]).min())) if negatives.any() else 1.
        candidate=(D+frac*delta).clamp_min(1e-12)
        candidates.append(candidate.clone())
        resid=resid-alpha*Ap; z=resid/diag; new_rz=(resid*z).sum()
        p=z+(new_rz/rz.clamp_min(1e-30))*p; rz=new_rz
    # Training objective selection uses real cast table; validation only selects full rounds.
    for d in candidates:
        e=output_error(W,reconstruct(q,r,table(d),group_size=gs),H)
        records.append(e['relative'])
    best=int(np.argmin(records))
    return candidates[best], dict(cg_steps=steps, selected_step=best, train_relative_errors=records)

def pack_candidate(q,r,D,extra):
    assert len(D)==16 and int(r.max())<16
    return dict(q=pack_int4(q).cpu(),r=pack_int4(r).cpu(),r_shape=list(r.shape),r_bits=4,r_packed=True,D=D.cpu(),T=table(D).cpu(),**extra)

def scale_indices(artifact,device='cuda'):
    packed=artifact['r'].to(device)
    return unpack_int4(packed,artifact['r_shape'][1]) if artifact.get('r_packed',False) else packed

def decode(artifact,device='cuda'):
    q=unpack_int4(artifact['q'].to(device),artifact['shape'][1])
    if 'scale' in artifact:
        w=(NF4_LUT.to(device)[q.long()].reshape(*artifact['scale'].shape,-1)*artifact['scale'].to(device)[...,None]).reshape(q.shape)
    else: w=reconstruct(q,scale_indices(artifact,device),artifact['T'].to(device),group_size=artifact['group_size'])
    return invert_rht(w.float(),artifact['D1'].to(device),artifact['D2'].to(device),artifact['B_L'],artifact['B_R']).half()
