"""Native extensions and tuning configurations for the compressed linears."""

from functools import lru_cache
from pathlib import Path

from .._build import load_cuda

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
FLAGS = ["-O3", "-lineinfo", "--expt-relaxed-constexpr"]


@lru_cache
def get_extension():
    sources = (
        "bindings.cpp", "joint_marlin.cu", "factor_marlin.cu", "fwht.cu", "strict_gemv.cu", "native_gemv.cu",
        "row_wmma.cu", "row_marlin.cu", "pair_gemv.cu", "opt_marlin.cu", "opt2_marlin.cu", "shuffle_gemv.cu",
    )
    return load_cuda("dcqsa_weight", ROOT / "csrc", sources, FLAGS)


@lru_cache
def get_projection():
    return load_cuda("dcqsa_projection", ROOT / "csrc", ("projection_bindings.cpp", "projection.cu"), FLAGS)


@lru_cache
def get_pair_linear():
    sources = ("pair_linear_bindings.cpp", "pair_prefill.cu", "fwht.cu", "native_gemv.cu")
    return load_cuda("dcqsa_pair_linear", ROOT / "csrc", sources, FLAGS)


@lru_cache
def get_silu_down():
    sources = ("fused_mul_down.cpp", "fused_mul_down.cu", "strict_gemv.cu", "fwht.cu")
    return load_cuda("dcqsa_silu_down8_v1", ROOT / "csrc", sources, ["-O3"])


@lru_cache
def get_grouped13():
    sources = ("bindings.cpp", "grouped.cu", "mma.cu")
    return load_cuda("dcqsa_group13_v1", ROOT / "grouped13", sources, ["-O3", "-lineinfo"])
