import numpy as np
import torch
from scipy.linalg import hadamard as scipy_hadamard
from typing import Optional, Dict

SEED_BASE = 20251101

NF4_LUT = torch.tensor([
    -1.00000000, -0.69619280, -0.52507305, -0.39491749,
    -0.28444138, -0.18477343, -0.09105004,  0.00000000,
     0.07958029,  0.16093020,  0.24611230,  0.33791524,
     0.44070983,  0.56261700,  0.72295684,  1.00000000,
], dtype=torch.float32)

A_PERCHANNEL_NAMES = {"q_proj", "gate_proj", "up_proj", "k_proj"}
A_ODV_NAMES = {"o_proj", "down_proj", "v_proj"}
A_FP16_NAMES = set()

A_INT8_NAMES = A_ODV_NAMES

ALL_PROJ_NAMES = A_PERCHANNEL_NAMES | A_ODV_NAMES | A_FP16_NAMES

A_CG_SWITCH_NAMES = set()
A_TG_SWITCH_NAMES = A_CG_SWITCH_NAMES

CG_LOW = 128
CG_HIGH = 128
CG_DEFAULT = 128
LAYER_SWITCH_THRESHOLD = 5
TG_LOW = CG_LOW
TG_HIGH = CG_HIGH
TG_DEFAULT = CG_DEFAULT

A_OUTLIER_K = {
    "down_proj": 144,
    "o_proj":    32,
    "v_proj":    16,
}

A_USE_KL_FOR_OUTLIER = True

K_OUTLIER_GLOBAL = 0
CG_K_MAP = {32: 0}

A_PERCHANNEL_SCALE_METHOD = "mse_clip"

A_QUANT_GRANULARITY = "per_token"

_GRAN_TAG = {"per_channel": "PC", "per_token": "PT"}

ODV_BITS = 4
ODV_SCALE_METHOD = "nf4_mseclip"

DOWN_NF4_LAYERS = "ALL"

ODV_SCALE_METHOD_OVERRIDES = {}

ODV_CG = 32
ODV_MSE_GRID = 20
ODV_MSE_CMIN = 0.4
ODV_PCT = 99.9

ODV_USE_KL = A_USE_KL_FOR_OUTLIER

KL_CLIP_GRID = 12
KL_CLIP_MIN = 0.55
HC_USE_HESSIAN_DIAG = False


# ============================================================
# ★ 主开关: 是否量化激活 A.
#   W4A16 (只量化权重, 激活保持 fp16) -> QUANTIZE_A = False.
#
#   置 False 后, 通过下面几个 gate 函数自动传导到全部下游:
#     - 离线: GPTQ 的 Hessian 走纯 RHT fp16 激活 (fakequant=identity),
#             误差传播 pre-hook=None (纯 fp16), 与真实推理口径一致 -> W 精度更准.
#     - 推理: W4RHTLinear 只做 RHT + NF4 GEMM + RHT, 无任何 A 量化.
#     - outlier / KL / clip_a 对 W4A16 无意义, 一并关闭.
#
#   注意: 输入/输出的两个 Hadamard + 两个对角 (还原 W_rot) 与 A 量化无关,
#         始终保留, 不受此开关影响.
# ============================================================
QUANTIZE_A = False


def down_nf4_layer_list(num_layers: Optional[int] = None):
    if DOWN_NF4_LAYERS == "ALL":
        if num_layers is None:
            return "ALL"
        return list(range(int(num_layers)))
    if not DOWN_NF4_LAYERS:
        return []
    return sorted(int(x) for x in DOWN_NF4_LAYERS)


def _down_uses_nf4(layer_idx: Optional[int]) -> bool:
    if DOWN_NF4_LAYERS == "ALL":
        return True
    if layer_idx is None:
        return bool(DOWN_NF4_LAYERS)
    try:
        return layer_idx in DOWN_NF4_LAYERS
    except TypeError:
        return False


def get_k_outlier_for(cg: int, proj: Optional[str] = None) -> int:
    # ★ W4A16: 激活不量化 -> 无 outlier 旁路
    if not QUANTIZE_A:
        return 0
    if proj is not None and proj in A_OUTLIER_K:
        return int(A_OUTLIER_K[proj])
    return 0


def uses_kl_for(proj: Optional[str], k_outlier: int) -> bool:
    return bool(QUANTIZE_A and A_USE_KL_FOR_OUTLIER and k_outlier > 0)


def uses_per_channel(name: str) -> bool:
    # ★ gate: 激活不量化时恒为 False
    return QUANTIZE_A and (name in A_PERCHANNEL_NAMES)


def uses_odv(name: str) -> bool:
    # ★ gate: 激活不量化时恒为 False
    return QUANTIZE_A and (name in A_ODV_NAMES)


def uses_int8(name: str) -> bool:
    return QUANTIZE_A and (name in A_ODV_NAMES)


def uses_fp16_activation(name: str) -> bool:
    # W4A16: 所有 proj 的激活都是 fp16
    if not QUANTIZE_A:
        return name in ALL_PROJ_NAMES
    return name in A_FP16_NAMES


def should_quantize_A(name: str) -> bool:
    return uses_per_channel(name) or uses_odv(name)


def get_n_bits_for(name: str) -> int:
    if not QUANTIZE_A:
        return 0
    if name in A_ODV_NAMES:
        return int(ODV_BITS)
    if name in A_PERCHANNEL_NAMES:
        return 4
    return 0


def get_channel_group_for(layer_idx: int, name: str) -> int:
    if name in A_ODV_NAMES:
        return int(ODV_CG)
    if name in A_CG_SWITCH_NAMES:
        return CG_LOW if layer_idx <= LAYER_SWITCH_THRESHOLD else CG_HIGH
    return CG_DEFAULT


def get_token_group_for(layer_idx: int, name: str) -> int:
    return get_channel_group_for(layer_idx, name)


def get_odv_scale_method_for(name: str, layer_idx: Optional[int] = None) -> str:
    if name == "down_proj" and _down_uses_nf4(layer_idx):
        return "nf4_mseclip"
    return ODV_SCALE_METHOD_OVERRIDES.get(name, ODV_SCALE_METHOD)


def get_scale_method_for(name: str, layer_idx: Optional[int] = None) -> str:
    if name in A_ODV_NAMES:
        return get_odv_scale_method_for(name, layer_idx)
    if name in A_PERCHANNEL_NAMES:
        return A_PERCHANNEL_SCALE_METHOD
    return "minmax"


def describe_A_strategy(name: str, layer_idx: Optional[int] = None) -> str:
    if not QUANTIZE_A:
        return "FP16 (A not quantized, W4A16)"
    g = _GRAN_TAG.get(A_QUANT_GRANULARITY, "?")
    cg = get_channel_group_for(layer_idx if layer_idx is not None else 0, name)
    k = get_k_outlier_for(cg, proj=name)
    kl = "KL" if uses_kl_for(name, k) else "abs"
    if name in A_ODV_NAMES:
        sm = get_odv_scale_method_for(name, layer_idx)
        fmt = "NF4" if sm == "nf4_mseclip" else f"INT{ODV_BITS}"
        if name == "down_proj" and layer_idx is None:
            nf4_tag = "ALL" if DOWN_NF4_LAYERS == "ALL" else str(sorted(DOWN_NF4_LAYERS)) if DOWN_NF4_LAYERS else "none"
            return (f"{g}+INT{ODV_BITS}/{sm}[NF4@{nf4_tag}]"
                    f"+TopK(CG={cg},K={k},{kl})")
        return f"{g}+{fmt}+{sm}+TopK(CG={cg},K={k},{kl})"
    if name in A_PERCHANNEL_NAMES:
        sm = A_PERCHANNEL_SCALE_METHOD
        return f"{g}+INT4+{sm}+TopK(CG={cg},K={k},{kl})"
    return "UNKNOWN"


def make_seed(base: int, layer_idx: int, name: str, side: str = "") -> int:
    with np.errstate(over="ignore"):
        h = np.uint32(base)
        h = np.bitwise_xor(h, np.uint32(layer_idx) * np.uint32(2654435761))
        tag = name + "|" + side
        for b in tag.encode("utf-8"):
            h = np.bitwise_xor(np.uint32(h * np.uint32(16777619)), np.uint32(b))
    return int(h) % (2**31 - 1)


def rand_signs(n: int, seed: int) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    s = (rng.rand(n) > 0.5).astype(np.float32) * 2.0 - 1.0
    return torch.from_numpy(s)


def largest_pow2_divisor(n: int) -> int:
    B = 1
    while n % (2 * B) == 0:
        B *= 2
    return B


_HADAMARD_CACHE = {}


def _get_hadamard(B: int, device, dtype):
    key = (B, str(device), str(dtype))
    if key not in _HADAMARD_CACHE:
        H = scipy_hadamard(B).astype(np.float32) / np.sqrt(B)
        _HADAMARD_CACHE[key] = torch.from_numpy(H).to(device=device, dtype=dtype)
    return _HADAMARD_CACHE[key]


def block_hadamard_left(W, B=None):
    out_dim, in_dim = W.shape
    if B is None:
        B = largest_pow2_divisor(out_dim)
    if B < 2:
        return W, B
    H = _get_hadamard(B, W.device, W.dtype)
    nBlk = out_dim // B
    W3 = W.reshape(nBlk, B, in_dim)
    W3 = torch.einsum("ij,kjl->kil", H, W3)
    return W3.reshape(out_dim, in_dim), B


def block_hadamard_right(W, B=None):
    out_dim, in_dim = W.shape
    if B is None:
        B = largest_pow2_divisor(in_dim)
    if B < 2:
        return W, B
    H = _get_hadamard(B, W.device, W.dtype)
    nBlk = in_dim // B
    W3 = W.reshape(out_dim, nBlk, B)
    W3 = torch.einsum("kij,jl->kil", W3, H)
    return W3.reshape(out_dim, in_dim), B


def had_on_last_dim(x: torch.Tensor, B: int) -> torch.Tensor:
    if B < 2:
        return x
    N = x.shape[-1]
    orig_dtype = x.dtype
    assert N % B == 0, f"last dim {N} must be divisible by B={B}"
    H = _get_hadamard(B, x.device, torch.float32)
    nBlk = N // B
    x_r = x.reshape(*x.shape[:-1], nBlk, B).to(torch.float32)
    x_r = torch.matmul(x_r, H)
    return x_r.reshape(*x.shape[:-1], N).to(orig_dtype)


def apply_rht(W, D1, D2):
    W_rot = (D1.to(W.dtype).unsqueeze(1) * W * D2.to(W.dtype).unsqueeze(0))
    W_rot, B_L = block_hadamard_left(W_rot)
    W_rot, B_R = block_hadamard_right(W_rot)
    return W_rot, B_L, B_R


def invert_rht(W_rot, D1, D2, B_L, B_R):
    W = W_rot
    W, _ = block_hadamard_right(W, B_R)
    W, _ = block_hadamard_left(W, B_L)
    W = (D1.to(W.dtype).unsqueeze(1) * W * D2.to(W.dtype).unsqueeze(0))
    return W


@torch.no_grad()
def compute_hc_from_wrot(W_rot, H_rot=None, use_hessian_diag=HC_USE_HESSIAN_DIAG, eps=1e-12):
    W_rot = W_rot.to(torch.float32)
    hc = (W_rot ** 2).sum(dim=0)
    if use_hessian_diag and H_rot is not None:
        d = torch.diag(H_rot.to(torch.float32)).clamp_min(0)
        hc = hc * d
    hc = hc.clamp_min(0)
    m = hc.mean().clamp_min(eps)
    return hc / m


def pack_int4(q_storage):
    assert q_storage.dtype == torch.uint8
    out, in_dim = q_storage.shape
    assert in_dim % 2 == 0
    low = q_storage[:, 0::2]
    high = q_storage[:, 1::2]
    packed = (low & 0x0F) | ((high & 0x0F) << 4)
    return packed.contiguous()


def unpack_int4(packed, in_dim):
    assert packed.dtype == torch.uint8
    assert in_dim % 2 == 0
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    out = torch.empty(packed.shape[0], in_dim, dtype=torch.uint8, device=packed.device)
    out[:, 0::2] = low
    out[:, 1::2] = high
    return out


def unpack_int4_fast(packed):
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    stacked = torch.stack((low, high), dim=-1)
    return stacked.reshape(packed.shape[0], -1)


def build_lut(alpha=None):
    return NF4_LUT


def _nearest_index_nf4(w_norm, lut):
    lut_b = lut.view(1, 1, 1, -1).to(w_norm.device)
    diff = (w_norm.unsqueeze(-1) - lut_b).abs()
    return diff.argmin(dim=-1)


@torch.no_grad()
def quantize_groupwise_poly_int4(W, alpha=None, group_size=64):
    W = W.float()
    out_dim, in_dim = W.shape
    assert in_dim % group_size == 0
    n_group = in_dim // group_size
    Wg = W.reshape(out_dim, n_group, group_size)
    scale = Wg.abs().amax(dim=-1).clamp_min(1e-8)
    w_norm = Wg / scale.unsqueeze(-1)
    lut = build_lut().to(device=W.device, dtype=torch.float32)
    q_idx = _nearest_index_nf4(w_norm, lut)
    q_storage = q_idx.to(torch.uint8).reshape(out_dim, in_dim).contiguous()
    alpha_dummy = torch.tensor([1.0], dtype=torch.float32, device=W.device)
    return q_storage, scale.contiguous(), alpha_dummy.contiguous(), group_size


@torch.no_grad()
def dequantize_groupwise_poly_int4(q_storage, scale, alpha=None, group_size=64):
    out_dim, in_dim = q_storage.shape
    assert in_dim % group_size == 0
    n_group = in_dim // group_size
    lut = build_lut().to(device=q_storage.device, dtype=torch.float32)
    lut_full = lut.view(1, 1, -1).expand(out_dim, n_group, -1)
    qg = q_storage.reshape(out_dim, n_group, group_size).long()
    yq = torch.gather(lut_full, dim=-1, index=qg)
    Wg = yq * scale.float().unsqueeze(-1)
    return Wg.reshape(out_dim, in_dim)


def search_best_alpha(W, group_size=64, alpha_min=0.20, alpha_max=1.00,
                      alpha_step=0.02, granularity="per_channel"):
    out_dim = W.shape[0]
    if granularity == "per_tensor":
        best_alpha = torch.tensor(1.0, dtype=torch.float32, device=W.device)
        best_mse = torch.tensor(0.0, dtype=torch.float32, device=W.device)
    elif granularity == "per_channel":
        best_alpha = torch.ones(out_dim, dtype=torch.float32, device=W.device)
        best_mse = torch.zeros(out_dim, dtype=torch.float32, device=W.device)
    elif granularity == "per_group":
        n_group = W.shape[1] // group_size
        best_alpha = torch.ones(out_dim, n_group, dtype=torch.float32, device=W.device)
        best_mse = torch.zeros(out_dim, n_group, dtype=torch.float32, device=W.device)
    else:
        raise ValueError(granularity)
    return best_alpha, best_mse


MIN_TOKENS_FOR_QUANT = 8


@torch.no_grad()
def _per_token_quant_one_group(x_tc, qmax):
    x_min = x_tc.min(dim=1, keepdim=True).values
    x_max = x_tc.max(dim=1, keepdim=True).values
    scale = (x_max - x_min) / qmax
    scale = scale.clamp_min(1e-8)
    zp = torch.round(-x_min / scale).clamp(0, qmax)
    q = torch.round(x_tc / scale) + zp
    q = q.clamp(0, qmax)
    return (q - zp) * scale


@torch.no_grad()
def _nf4_quant_dequant(xg, s, lut, boundaries):
    xn = (xg / s).clamp(-1.0, 1.0)
    idx = torch.bucketize(xn, boundaries)
    return lut[idx] * s


@torch.no_grad()
def _quant_block(xg, red, qmax, method, mse_grid, mse_cmin, pct, a_cache=None):
    """分块量化. 若 a_cache 非 None (且 method 为 mse_clip/nf4_mseclip),
    走快路径: 直接用缓存的 clip 比例 a 算一次 scale, 跳过 mse_grid 网格搜索.
    (注: W4A16 下激活不量化, 此函数不会被调用, 保留仅为兼容/回退.)
    """
    if method == "minmax":
        lo = xg.min(red, keepdim=True).values
        hi = xg.max(red, keepdim=True).values
        s = ((hi - lo) / qmax).clamp_min(1e-8)
        zp = torch.round(-lo / s).clamp(0, qmax)
        return ((torch.round(xg / s) + zp).clamp(0, qmax) - zp) * s
    if method == "pct_clip":
        lo = torch.quantile(xg, 1.0 - pct / 100.0, dim=red, keepdim=True)
        hi = torch.quantile(xg, pct / 100.0, dim=red, keepdim=True)
        s = ((hi - lo) / qmax).clamp_min(1e-8)
        zp = torch.round(-lo / s).clamp(0, qmax)
        return ((torch.round(xg / s) + zp).clamp(0, qmax) - zp) * s
    if method == "nf4_mseclip":
        lut = NF4_LUT.to(device=xg.device, dtype=xg.dtype)
        boundaries = (lut[1:] + lut[:-1]) / 2.0
        amax = xg.abs().amax(red, keepdim=True).clamp_min(1e-8)
        if a_cache is not None:
            a = _reshape_a_cache(a_cache, amax, red)
            s = amax * a
            return _nf4_quant_dequant(xg, s, lut, boundaries)
        best = None
        best_mse = None
        for i in range(mse_grid):
            a = mse_cmin + (1.0 - mse_cmin) * i / (mse_grid - 1)
            s = amax * a
            xq = _nf4_quant_dequant(xg, s, lut, boundaries)
            mse = ((xg - xq) ** 2).mean(red, keepdim=True)
            if best is None:
                best, best_mse = xq, mse
            else:
                b = mse < best_mse
                best = torch.where(b, xq, best)
                best_mse = torch.where(b, mse, best_mse)
        return best
    # mse_clip
    lo0 = xg.min(red, keepdim=True).values
    hi0 = xg.max(red, keepdim=True).values
    if a_cache is not None:
        a = _reshape_a_cache(a_cache, lo0, red)
        lo = lo0 * a
        hi = hi0 * a
        s = ((hi - lo) / qmax).clamp_min(1e-8)
        zp = torch.round(-lo / s).clamp(0, qmax)
        return ((torch.round(xg / s) + zp).clamp(0, qmax) - zp) * s
    best = None
    best_mse = None
    for i in range(mse_grid):
        a = mse_cmin + (1.0 - mse_cmin) * i / (mse_grid - 1)
        lo = lo0 * a
        hi = hi0 * a
        s = ((hi - lo) / qmax).clamp_min(1e-8)
        zp = torch.round(-lo / s).clamp(0, qmax)
        xq = ((torch.round(xg / s) + zp).clamp(0, qmax) - zp) * s
        mse = ((xg - xq) ** 2).mean(red, keepdim=True)
        if best is None:
            best, best_mse = xq, mse
        else:
            b = mse < best_mse
            best = torch.where(b, xq, best)
            best_mse = torch.where(b, mse, best_mse)
    return best


def _reshape_a_cache(a_cache, ref, red):
    if not torch.is_tensor(a_cache):
        return float(a_cache)
    a = a_cache.to(ref.device, ref.dtype)
    if a.dim() == 0:
        return a
    if ref.dim() == 3:
        nG = ref.shape[1]
        a = a.reshape(-1)
        if a.numel() == nG:
            return a.view(1, nG, 1)
        if a.numel() == 1:
            return a.view(1, 1, 1)
        return a.mean().view(1, 1, 1)
    return a.reshape(-1).mean()


@torch.no_grad()
def search_clip_a_per_group(xg, method, red=-1, grid=ODV_MSE_GRID, cmin=ODV_MSE_CMIN):
    if method == "nf4_mseclip":
        lut = NF4_LUT.to(device=xg.device, dtype=xg.dtype)
        boundaries = (lut[1:] + lut[:-1]) / 2.0
        amax = xg.abs().amax(red, keepdim=True).clamp_min(1e-8)
        best_mse = None
        best_a = None
        for i in range(grid):
            a = cmin + (1.0 - cmin) * i / (grid - 1)
            s = amax * a
            xq = _nf4_quant_dequant(xg, s, lut, boundaries)
            mse = ((xg - xq) ** 2).mean(red)
            if best_mse is None:
                best_mse = mse
                best_a = torch.full_like(mse, a)
            else:
                upd = mse < best_mse
                best_mse = torch.where(upd, mse, best_mse)
                best_a = torch.where(upd, torch.full_like(best_a, a), best_a)
        return best_a
    qmax = 15
    lo0 = xg.min(red, keepdim=True).values
    hi0 = xg.max(red, keepdim=True).values
    best_mse = None
    best_a = None
    for i in range(grid):
        a = cmin + (1.0 - cmin) * i / (grid - 1)
        lo = lo0 * a
        hi = hi0 * a
        s = ((hi - lo) / qmax).clamp_min(1e-8)
        zp = torch.round(-lo / s).clamp(0, qmax)
        xq = ((torch.round(xg / s) + zp).clamp(0, qmax) - zp) * s
        mse = ((xg - xq) ** 2).mean(red)
        if best_mse is None:
            best_mse = mse
            best_a = torch.full_like(mse, a)
        else:
            upd = mse < best_mse
            best_mse = torch.where(upd, mse, best_mse)
            best_a = torch.where(upd, torch.full_like(best_a, a), best_a)
    return best_a


@torch.no_grad()
def _grouped_quant(x_to_q, channel_group, qmax, method="minmax",
                   mse_grid=ODV_MSE_GRID, mse_cmin=ODV_MSE_CMIN, pct=ODV_PCT,
                   granularity=None, a_cache=None):
    gran = A_QUANT_GRANULARITY if granularity is None else granularity
    N, C = x_to_q.shape

    if gran == "per_channel":
        return _quant_block(x_to_q, 0, qmax, method, mse_grid, mse_cmin, pct, a_cache=a_cache)

    if channel_group is None or channel_group <= 0 or channel_group >= C:
        return _quant_block(x_to_q, 1, qmax, method, mse_grid, mse_cmin, pct, a_cache=a_cache)
    nG_full = C // channel_group
    tail = C - nG_full * channel_group
    out = torch.empty_like(x_to_q)
    if nG_full > 0:
        head = x_to_q[:, : nG_full * channel_group].reshape(N, nG_full, channel_group)
        a_head = a_cache
        if torch.is_tensor(a_cache) and a_cache.reshape(-1).numel() >= nG_full:
            a_head = a_cache.reshape(-1)[:nG_full]
        out[:, : nG_full * channel_group] = _quant_block(
            head, -1, qmax, method, mse_grid, mse_cmin, pct, a_cache=a_head).reshape(N, -1)
    if tail > 0:
        seg = x_to_q[:, nG_full * channel_group:]
        out[:, nG_full * channel_group:] = _quant_block(
            seg, 1, qmax, method, mse_grid, mse_cmin, pct, a_cache=None)
    return out


@torch.no_grad()
def _grouped_minmax_quant(x_to_q, channel_group, qmax):
    return _grouped_quant(x_to_q, channel_group, qmax, method="minmax")


@torch.no_grad()
def a4_per_channel_int4_fakequant(x, token_group=None, k_outlier=0, n_bits=4, h_c=None,
                                  scale_method="minmax", mse_grid=ODV_MSE_GRID,
                                  mse_cmin=ODV_MSE_CMIN, pct=ODV_PCT,
                                  clip_grid=None, clip_min=None, granularity=None,
                                  a_cache=None):
    # ★ W4A16: 激活不量化, 直接返回 (保险丝: 即便被误调用也是 no-op)
    if not QUANTIZE_A:
        return x
    orig_dtype = x.dtype
    orig_shape = x.shape
    C = orig_shape[-1]
    x_flat = x.reshape(-1, C)
    N = x_flat.shape[0]
    gran = A_QUANT_GRANULARITY if granularity is None else granularity
    if gran == "per_channel" and N < MIN_TOKENS_FOR_QUANT:
        return x
    x_flat = x_flat.to(torch.float32)
    qmax = (1 << n_bits) - 1
    channel_group = token_group
    if h_c is not None:
        h_c = h_c.to(x_flat.device, torch.float32).clamp_min(0)
        m = h_c.mean().clamp_min(1e-12)
        h_c = h_c / m
    if k_outlier and k_outlier > 0:
        k = min(int(k_outlier), C)
        if h_c is not None:
            score = h_c.view(1, -1) * (x_flat ** 2)
        else:
            score = x_flat.abs()
        _, top_idx = torch.topk(score, k, dim=-1)
        outlier_mask = torch.zeros_like(x_flat, dtype=torch.bool)
        outlier_mask.scatter_(-1, top_idx, True)
        x_outlier = torch.where(outlier_mask, x_flat, torch.zeros_like(x_flat))
        x_to_q = torch.where(outlier_mask, torch.zeros_like(x_flat), x_flat)
    else:
        outlier_mask = None
        x_outlier = None
        x_to_q = x_flat
    x_q = _grouped_quant(x_to_q, channel_group, qmax, method=scale_method,
                         mse_grid=mse_grid, mse_cmin=mse_cmin, pct=pct,
                         granularity=gran, a_cache=a_cache)
    if outlier_mask is not None:
        x_q = torch.where(outlier_mask, torch.zeros_like(x_q), x_q)
        x_result = x_outlier + x_q
    else:
        x_result = x_q
    return x_result.reshape(orig_shape).to(orig_dtype)


def make_identity_fakequant():
    def fq(x):
        return x
    return fq


def make_a4_per_channel_fakequant(token_group=None, k_outlier=0, h_c=None,
                                  scale_method=None, mse_grid=ODV_MSE_GRID,
                                  mse_cmin=ODV_MSE_CMIN, pct=ODV_PCT, a_cache=None):
    # ★ W4A16: 直接给 identity
    if not QUANTIZE_A:
        return make_identity_fakequant()
    sm = A_PERCHANNEL_SCALE_METHOD if scale_method is None else scale_method

    def fq(x):
        return a4_per_channel_int4_fakequant(
            x, token_group=token_group, k_outlier=k_outlier, n_bits=4, h_c=h_c,
            scale_method=sm, mse_grid=mse_grid, mse_cmin=mse_cmin, pct=pct, a_cache=a_cache)
    return fq


def make_odv_fakequant(token_group=None, k_outlier=0, h_c=None, n_bits=None,
                       scale_method=None, mse_grid=ODV_MSE_GRID,
                       mse_cmin=ODV_MSE_CMIN, pct=ODV_PCT, proj=None,
                       layer_idx=None, a_cache=None):
    # ★ W4A16: 直接给 identity
    if not QUANTIZE_A:
        return make_identity_fakequant()
    nb = ODV_BITS if n_bits is None else n_bits
    if scale_method is not None:
        sm = scale_method
    elif proj is not None:
        sm = get_odv_scale_method_for(proj, layer_idx)
    else:
        sm = ODV_SCALE_METHOD

    def fq(x):
        return a4_per_channel_int4_fakequant(
            x, token_group=token_group, k_outlier=k_outlier, n_bits=nb, h_c=h_c,
            scale_method=sm, mse_grid=mse_grid, mse_cmin=mse_cmin, pct=pct, a_cache=a_cache)
    return fq


def make_a8_per_channel_fakequant(token_group=None, k_outlier=0, h_c=None):
    return make_odv_fakequant(token_group=token_group, k_outlier=k_outlier, h_c=h_c)


def build_fakequant_for_layer(name, token_group, k_outlier=0, h_c=None, layer_idx=None):
    if not QUANTIZE_A:
        return make_identity_fakequant()
    use_hc = h_c if uses_kl_for(name, k_outlier) else None
    if uses_per_channel(name):
        return make_a4_per_channel_fakequant(
            token_group=token_group, k_outlier=k_outlier, h_c=use_hc,
            scale_method=get_scale_method_for(name, layer_idx))
    if uses_odv(name):
        return make_odv_fakequant(
            token_group=token_group, k_outlier=k_outlier, h_c=use_hc,
            scale_method=get_scale_method_for(name, layer_idx))
    return make_identity_fakequant()


class A4SimHookPerChannel:
    def __init__(self, D2, B_R, fakequant_fn):
        self.D2 = D2
        self.B_R = B_R
        self.fakequant_fn = fakequant_fn

    @torch.no_grad()
    def __call__(self, module, inputs):
        x = inputs[0]
        orig_dtype = x.dtype
        x_rot = self._fwd_rht(x)
        x_q = self.fakequant_fn(x_rot)
        x_eff = self._inv_rht(x_q).to(orig_dtype)
        return (x_eff,) + inputs[1:]

    def _fwd_rht(self, x):
        x = x * self.D2.to(x.dtype)
        if self.B_R >= 2:
            Hh = _get_hadamard(self.B_R, x.device, torch.float32)
            *prefix, in_dim = x.shape
            nBlk = in_dim // self.B_R
            x_r = x.reshape(-1, nBlk, self.B_R).to(torch.float32)
            x_r = torch.matmul(x_r, Hh)
            x = x_r.reshape(*prefix, in_dim).to(x.dtype)
        return x

    def _inv_rht(self, x):
        if self.B_R >= 2:
            Hh = _get_hadamard(self.B_R, x.device, torch.float32)
            *prefix, in_dim = x.shape
            nBlk = in_dim // self.B_R
            x_r = x.reshape(-1, nBlk, self.B_R).to(torch.float32)
            x_r = torch.matmul(x_r, Hh)
            x = x_r.reshape(*prefix, in_dim).to(x.dtype)
        x = x * self.D2.to(x.dtype)
        return x


def make_pre_hook_for_layer(name, D2, B_R, fakequant_fn):
    # ★ W4A16: 激活不量化 -> 误差传播走纯 fp16, 不挂 pre-hook
    if not QUANTIZE_A:
        return None
    if uses_per_channel(name) or uses_odv(name):
        return A4SimHookPerChannel(D2=D2, B_R=B_R, fakequant_fn=fakequant_fn)
    return None


class HessianCollectorQAH:
    def __init__(self, in_features, D2, B_R, fakequant_fn, device, dtype=torch.float32):
        self.in_features = in_features
        self.device = device
        self.dtype = dtype
        self.D2 = D2.to(device)
        self.B_R = B_R
        self.fakequant_fn = fakequant_fn
        self.H = torch.zeros(in_features, in_features, device=device, dtype=dtype)
        self.n_tokens = 0
        self._handle = None

    @torch.no_grad()
    def hook(self, module, inp, out):
        x = inp[0].detach()
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])
        x = x.to(self.device, dtype=torch.float16)
        x_rot = x * self.D2.to(x.dtype)
        if self.B_R >= 2:
            Hh = _get_hadamard(self.B_R, x_rot.device, torch.float32)
            N, n_dim = x_rot.shape
            nBlk = n_dim // self.B_R
            x_rot = x_rot.reshape(N, nBlk, self.B_R).to(torch.float32)
            x_rot = torch.matmul(x_rot, Hh)
            x_rot = x_rot.reshape(N, n_dim)
        x_rot = x_rot.to(torch.float32)
        x_eff = self.fakequant_fn(x_rot)   # ★ W4A16: fakequant=identity -> 纯 fp16 RHT Hessian
        x_eff = x_eff.to(self.dtype)
        self.H.addmm_(x_eff.t(), x_eff, beta=1.0, alpha=2.0)
        self.n_tokens += x_eff.shape[0]

    def attach(self, module):
        self._handle = module.register_forward_hook(self.hook)
        return self

    def detach(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def finalize(self):
        N = max(self.n_tokens, 1)
        return self.H / N


def compute_mse(original, reconstructed):
    return ((original - reconstructed) ** 2).mean()


def compute_snr(original, reconstructed):
    mse = compute_mse(original, reconstructed)
    signal_power = (original ** 2).mean()
    return 10 * torch.log10(signal_power / (mse + 1e-10))


def _parse_layer_idx_from_name(full_name):
    parts = full_name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def _short_proj_name(full_name):
    last = full_name.split(".")[-1]
    if last in ALL_PROJ_NAMES:
        return last
    return None


def set_a4_for_model(model, enable, verbose=False):
    from w4_linear import (W4RHTLinear, A_MODE_PER_CHANNEL, A_MODE_ODV, A_MODE_OFF)
    n = 0
    counts = {A_MODE_PER_CHANNEL: 0, A_MODE_ODV: 0, A_MODE_OFF: 0}
    for full_name, m in model.named_modules():
        if not isinstance(m, W4RHTLinear):
            continue
        # ★ W4A16 (QUANTIZE_A=False) 或 enable=False: 全部强制 OFF (纯 W4 + fp16 A)
        if not enable or not QUANTIZE_A:
            m.a_mode = A_MODE_OFF
            m.pc_token_group = 0
            m.pc_k_outlier = 0
            m.enable_a4 = False
            m.a4_enabled = False
            m.use_a4 = False
            m.clip_a = None
            counts[A_MODE_OFF] += 1
            n += 1
            continue
        proj = _short_proj_name(full_name)
        if proj is None:
            m.a_mode = A_MODE_OFF
            counts[A_MODE_OFF] += 1
            n += 1
            continue
        layer_idx = _parse_layer_idx_from_name(full_name)
        m.layer_idx = layer_idx
        m.layer_name = proj
        # ★ 修复原 bug: else 分支未被 uses_per_channel 守卫; 现显式早退
        if not should_quantize_A(proj):
            m.a_mode = A_MODE_OFF
            m.pc_token_group = 0
            m.pc_k_outlier = 0
            m.enable_a4 = False
            m.a4_enabled = False
            m.use_a4 = False
            counts[A_MODE_OFF] += 1
            n += 1
            continue
        m.enable_a4 = True
        m.a4_enabled = True
        m.use_a4 = True
        m._hc_cache = None
        cg = get_channel_group_for(layer_idx if layer_idx is not None else 0, proj)
        k_out = get_k_outlier_for(cg, proj=proj)
        kl_on = uses_kl_for(proj, k_out)
        if uses_odv(proj):
            sm = get_odv_scale_method_for(proj, layer_idx)
            m.pc_token_group = int(cg)
            m.pc_k_outlier = int(k_out)
            m.odv_bits = int(ODV_BITS)
            m.odv_scale_method = sm
            m.odv_mse_grid = int(ODV_MSE_GRID)
            m.odv_mse_cmin = float(ODV_MSE_CMIN)
            m.odv_pct = float(ODV_PCT)
            m.use_kl_weight = bool(kl_on)
            m.a_mode = A_MODE_ODV
            counts[A_MODE_ODV] += 1
            if verbose:
                fmt = "NF4" if sm == "nf4_mseclip" else f"INT{ODV_BITS}"
                print(f"  [A ODV {fmt} {sm}] {full_name} "
                      f"layer={layer_idx} cg={cg} k={k_out} kl={kl_on}")
        else:
            m.pc_token_group = int(cg)
            m.pc_k_outlier = int(k_out)
            m.pc_scale_method = A_PERCHANNEL_SCALE_METHOD
            m.pc_mse_grid = int(ODV_MSE_GRID)
            m.pc_mse_cmin = float(ODV_MSE_CMIN)
            m.use_kl_weight = bool(kl_on)
            m.a_mode = A_MODE_PER_CHANNEL
            counts[A_MODE_PER_CHANNEL] += 1
            if verbose:
                print(f"  [A INT4 {A_PERCHANNEL_SCALE_METHOD}] {full_name} "
                      f"layer={layer_idx} cg={cg} k={k_out} kl={kl_on}")
        n += 1
    if verbose:
        print(f"[set_a4_for_model] total={n}, INT4={counts[A_MODE_PER_CHANNEL]}, "
              f"ODV={counts[A_MODE_ODV]}, OFF={counts[A_MODE_OFF]} "
              f"(QUANTIZE_A={QUANTIZE_A})")
    return n
