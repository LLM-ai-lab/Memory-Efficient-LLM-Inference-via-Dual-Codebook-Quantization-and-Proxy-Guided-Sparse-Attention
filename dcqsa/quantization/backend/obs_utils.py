# """
# obs_utils.py
# ============
# GPTQ-style OBS + NF4 quantization.

# 注意:
#     本文件不区分层名。
#     调用方需要保证:
#         W 是 RHT-space W_rot
#         H 是匹配 W_rot 的 RHT-space Hessian

#     对 o_proj/down_proj:
#         H 应该是 Hessian(RHT(A))，但不含 A4 TopK/NF4。
# """

# from __future__ import annotations

# import torch
# from typing import Optional, Tuple

# from .rht_utils import NF4_LUT


# def build_hessian(
#     X: torch.Tensor,
#     damp: float = 0.0,
# ) -> torch.Tensor:
#     X = X.to(torch.float32)

#     in_dim, N = X.shape

#     H = (2.0 / N) * (X @ X.t())

#     if damp > 0:
#         diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
#         H.diagonal().add_(damp * diag_mean)

#     return H


# def invert_and_chol_upper(
#     H: torch.Tensor,
#     extra_damp_steps: int = 4,
# ) -> torch.Tensor:
#     H = H.clone()

#     diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
#     last_err = None

#     for k in range(extra_damp_steps + 1):
#         try:
#             L = torch.linalg.cholesky(H, upper=False)

#             Hinv = torch.cholesky_inverse(L)
#             Hinv = 0.5 * (Hinv + Hinv.t())

#             U = torch.linalg.cholesky(Hinv, upper=True)

#             return U

#         except Exception as e:
#             last_err = e
#             extra = (10.0 ** (k - 2)) * diag_mean
#             H.diagonal().add_(extra)

#     raise RuntimeError(f"Cholesky 反演失败: {last_err}")


# @torch.no_grad()
# def gptq_pnuq_quantize(
#     W: torch.Tensor,
#     H: torch.Tensor,
#     alpha: Optional[torch.Tensor] = None,
#     group_size: int = 64,
#     block_size: int = 128,
#     damp: float = 0.01,
#     refine_alpha_per_group: bool = False,
#     refine_delta: float = 0.10,
#     refine_grid: int = 11,
#     return_per_group_alpha: bool = False,
#     layer_name: Optional[str] = None,
# ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """
#     GPTQ-OBS + NF4.

#     Returns:
#         Q:
#             uint8 [out_dim, in_dim], values in [0, 15]
#         S_all:
#             fp32 [out_dim, n_group]
#         out_alpha:
#             dummy tensor([1.0])
#     """
#     assert W.dim() == 2
#     assert H.dim() == 2

#     out_dim, in_dim = W.shape

#     assert H.shape == (in_dim, in_dim)
#     assert in_dim % group_size == 0

#     n_group = in_dim // group_size

#     device = W.device

#     W = W.to(torch.float32).clone()
#     H = H.to(device=device, dtype=torch.float32).clone()

#     lut = NF4_LUT.to(device=device, dtype=torch.float32)

#     dead = torch.diag(H) == 0

#     if dead.any():
#         H[dead, dead] = 1.0
#         W[:, dead] = 0.0

#     if damp > 0:
#         diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
#         H.diagonal().add_(damp * diag_mean)

#     Hinv_U = invert_and_chol_upper(H)

#     Q = torch.zeros(
#         out_dim,
#         in_dim,
#         dtype=torch.uint8,
#         device=device,
#     )

#     S_all = torch.zeros(
#         out_dim,
#         n_group,
#         dtype=torch.float32,
#         device=device,
#     )

#     # 当前实现 block 和 group 对齐
#     block_size = group_size

#     for blk_start in range(0, in_dim, block_size):
#         blk_end = blk_start + block_size
#         gi = blk_start // group_size

#         W_blk = W[:, blk_start:blk_end].clone()

#         Q_blk = torch.zeros_like(
#             W_blk,
#             dtype=torch.uint8,
#         )

#         Hinv_blk = Hinv_U[blk_start:blk_end, blk_start:blk_end]

#         S_g = W_blk.abs().amax(dim=1).clamp_min(1e-8)
#         S_all[:, gi] = S_g

#         lut_per_row = lut.unsqueeze(0).expand(out_dim, -1).contiguous()

#         Err_acc = torch.zeros_like(W_blk)

#         for j in range(block_size):
#             w_col = W_blk[:, j]

#             d = Hinv_blk[j, j].clamp_min(1e-12)

#             w_norm = (w_col / S_g).unsqueeze(-1)

#             diff = (w_norm - lut_per_row).abs()
#             q_idx = diff.argmin(dim=-1)

#             yq = lut_per_row.gather(
#                 1,
#                 q_idx.unsqueeze(-1),
#             ).squeeze(-1)

#             w_hat = yq * S_g

#             Q_blk[:, j] = q_idx.to(torch.uint8)

#             err = (w_col - w_hat) / d
#             Err_acc[:, j] = err

#             if j + 1 < block_size:
#                 W_blk[:, j + 1:] -= (
#                     err.unsqueeze(1)
#                     * Hinv_blk[j, j + 1:].unsqueeze(0)
#                 )

#         Q[:, blk_start:blk_end] = Q_blk

#         if blk_end < in_dim:
#             W[:, blk_end:] -= (
#                 Err_acc
#                 @ Hinv_U[blk_start:blk_end, blk_end:]
#             )

#     out_alpha = torch.tensor(
#         [1.0],
#         dtype=torch.float32,
#         device=device,
#     )

#     return Q.contiguous(), S_all.contiguous(), out_alpha


# @torch.no_grad()
# def rtn_pnuq_quantize(
#     W: torch.Tensor,
#     alpha: Optional[torch.Tensor] = None,
#     group_size: int = 64,
# ):
#     from .rht_utils import quantize_groupwise_poly_int4

#     q, s, a, _ = quantize_groupwise_poly_int4(
#         W,
#         alpha=alpha,
#         group_size=group_size,
#     )

#     return q, s, a
"""
obs_utils.py
============
GPTQ-style OBS + NF4 quantization.

★ 本版改动: W 的 NF4 scale 从 "absmax" 改为 "mse_clip 搜 scale"
   (每组 scale = absmax * a, a 在 [mse_cmin, 1.0] 网格搜, 逐(行,组)选 NF4 量化 MSE 最小)
   依据离线 SNR 验证: NF4+mse 比 NF4(absmax) 高约 +0.48 dB (gs64 下 20.73->21.26)。
   纯离线一次性成本, 推理零开销 (scale 存下来即可)。

注意:
    本文件不区分层名。
    调用方需保证: W 是 RHT-space W_rot; H 是匹配 W_rot 的 RHT-space Hessian。
    对 o_proj/down_proj: H 应是 Hessian(RHT(A)), 但不含 A4 TopK/NF4。
"""

from __future__ import annotations

import torch
from typing import Optional, Tuple

from .rht_utils import NF4_LUT


def build_hessian(X: torch.Tensor, damp: float = 0.0) -> torch.Tensor:
    X = X.to(torch.float32)
    in_dim, N = X.shape
    H = (2.0 / N) * (X @ X.t())
    if damp > 0:
        diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
        H.diagonal().add_(damp * diag_mean)
    return H


def invert_and_chol_upper(H: torch.Tensor, extra_damp_steps: int = 4) -> torch.Tensor:
    H = H.clone()
    diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
    last_err = None
    for k in range(extra_damp_steps + 1):
        try:
            L = torch.linalg.cholesky(H, upper=False)
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.t())
            U = torch.linalg.cholesky(Hinv, upper=True)
            return U
        except Exception as e:
            last_err = e
            extra = (10.0 ** (k - 2)) * diag_mean
            H.diagonal().add_(extra)
    raise RuntimeError(f"Cholesky 反演失败: {last_err}")


@torch.no_grad()
def _nf4_mse_scale(W_blk, lut, bnd, mse_grid, mse_cmin):
    """对一个 block (W_blk: [out, gs]) 搜每行最优 NF4 scale.
       scale = amax * a, a in [mse_cmin, 1.0] 网格; 逐行选 NF4 量化 MSE 最小的 a。
       返回 S_g: [out] (每行一个 scale)。
       ★ 用原始(未误差补偿) W_blk 算, 与 forward/推理 NF4 口径一致。
    """
    out_dim, gs = W_blk.shape
    amax = W_blk.abs().amax(dim=1).clamp_min(1e-8)        # [out]
    best_S = amax.clone()                                  # 默认 a=1 (absmax)
    best_mse = torch.full((out_dim,), float("inf"), device=W_blk.device)
    # lut/bnd 预备成可广播形状
    lut_row = lut.view(1, 1, -1)                           # [1,1,16]
    for i in range(mse_grid):
        a = mse_cmin + (1.0 - mse_cmin) * i / (mse_grid - 1)
        S = (amax * a).clamp_min(1e-12)                    # [out]
        Wn = (W_blk / S.unsqueeze(1)).clamp(-1.0, 1.0)     # [out, gs]
        # 最近邻 NF4 (bucketize 中点边界)
        idx = torch.bucketize(Wn, bnd)                     # [out, gs] in 0..15
        Wq = lut[idx] * S.unsqueeze(1)                     # [out, gs]
        mse = ((W_blk - Wq) ** 2).mean(dim=1)              # [out]
        upd = mse < best_mse
        best_S = torch.where(upd, S, best_S)
        best_mse = torch.where(upd, mse, best_mse)
    return best_S


@torch.no_grad()
def gptq_pnuq_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    group_size: int = 64,
    block_size: int = 128,
    damp: float = 0.01,
    refine_alpha_per_group: bool = False,
    refine_delta: float = 0.10,
    refine_grid: int = 11,
    return_per_group_alpha: bool = False,
    layer_name: Optional[str] = None,
    scale_method: str = "mse_nf4",     # ★新增: "mse_nf4"(搜scale) 或 "absmax"(旧行为)
    mse_grid: int = 20,                # ★新增: mse 网格点数
    mse_cmin: float = 0.4,             # ★新增: scale 下界比例 a in [cmin,1]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPTQ-OBS + NF4.

    scale_method:
      - "mse_nf4" (★默认): 每组 scale = absmax*a, a 网格搜 NF4 量化 MSE 最小 (推荐, +~0.48dB)
      - "absmax"        : 每组 scale = absmax (旧行为, 回退用)

    Returns:
        Q:  uint8 [out_dim, in_dim], values in [0,15]
        S_all: fp32 [out_dim, n_group]
        out_alpha: dummy tensor([1.0])
    """
    assert W.dim() == 2
    assert H.dim() == 2
    out_dim, in_dim = W.shape
    assert H.shape == (in_dim, in_dim)
    assert in_dim % group_size == 0
    n_group = in_dim // group_size
    device = W.device

    W = W.to(torch.float32).clone()
    H = H.to(device=device, dtype=torch.float32).clone()

    lut = NF4_LUT.to(device=device, dtype=torch.float32)
    bnd = (lut[1:] + lut[:-1]) / 2.0          # [15] 中点边界, bucketize 用

    dead = torch.diag(H) == 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0

    if damp > 0:
        diag_mean = torch.mean(torch.diag(H)).clamp_min(1e-8)
        H.diagonal().add_(damp * diag_mean)

    Hinv_U = invert_and_chol_upper(H)

    Q = torch.zeros(out_dim, in_dim, dtype=torch.uint8, device=device)
    S_all = torch.zeros(out_dim, n_group, dtype=torch.float32, device=device)

    # 当前实现 block 和 group 对齐
    block_size = group_size

    for blk_start in range(0, in_dim, block_size):
        blk_end = blk_start + block_size
        gi = blk_start // group_size

        W_blk = W[:, blk_start:blk_end].clone()

        Q_blk = torch.zeros_like(W_blk, dtype=torch.uint8)
        Hinv_blk = Hinv_U[blk_start:blk_end, blk_start:blk_end]

        # ★★★ scale: 用原始 W_blk (未误差补偿前) 定 scale ★★★
        if scale_method == "mse_nf4":
            S_g = _nf4_mse_scale(W_blk, lut, bnd, mse_grid, mse_cmin)   # [out] 搜 scale
        else:
            S_g = W_blk.abs().amax(dim=1).clamp_min(1e-8)               # [out] absmax (旧)
        S_all[:, gi] = S_g

        lut_per_row = lut.unsqueeze(0).expand(out_dim, -1).contiguous()
        Err_acc = torch.zeros_like(W_blk)

        for j in range(block_size):
            w_col = W_blk[:, j]
            d = Hinv_blk[j, j].clamp_min(1e-12)

            w_norm = (w_col / S_g).unsqueeze(-1)
            diff = (w_norm - lut_per_row).abs()
            q_idx = diff.argmin(dim=-1)
            yq = lut_per_row.gather(1, q_idx.unsqueeze(-1)).squeeze(-1)
            w_hat = yq * S_g

            Q_blk[:, j] = q_idx.to(torch.uint8)

            err = (w_col - w_hat) / d
            Err_acc[:, j] = err

            if j + 1 < block_size:
                W_blk[:, j + 1:] -= (err.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0))

        Q[:, blk_start:blk_end] = Q_blk

        if blk_end < in_dim:
            W[:, blk_end:] -= (Err_acc @ Hinv_U[blk_start:blk_end, blk_end:])

    out_alpha = torch.tensor([1.0], dtype=torch.float32, device=device)
    return Q.contiguous(), S_all.contiguous(), out_alpha


@torch.no_grad()
def rtn_pnuq_quantize(
    W: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    group_size: int = 64,
):
    from .rht_utils import quantize_groupwise_poly_int4
    q, s, a, _ = quantize_groupwise_poly_int4(W, alpha=alpha, group_size=group_size)
    return q, s, a
