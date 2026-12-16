"""Compile the FP16/INT4 and INT8/INT8 sparse variants from Table 2(a)."""

from functools import lru_cache
from pathlib import Path

from ..._build import load_cuda


@lru_cache
def extension(arm):
    flags = [
        "-DDCOSA_REGISTER_MMA=1", "-DDCOSA_FIXED_ADDRESS=1", "-DDCOSA_EXACT_REDUCE=1",
        "-DDCOSA_TENSOR_PV=1", "-DDCOSA_TENSOR_ATTENTION=1", "-DDCOSA_TC_TILE=32",
        "-DDCOSA_DIRECT_PV=1", "-DDCOSA_PREPACKED_Q=1", "-DDCOSA_COUNT_SORT=1",
        "-DDCOSA_REUSE_SORT=1", "-DDCOSA_ROUTE_ITER=8",
    ]
    variants = {"fp16_k4": ["-DABL_FP16=1"], "int8_k8": ["-DABL_ROUTE8=1"], "int8_k4": []}
    source = Path(__file__).resolve().with_name("csrc")
    return load_cuda(f"dcqsa_ablation_{arm}", source, ("binding.cpp", "fused.cu", "encoding.cu"),
                     ["-O3", "--use_fast_math", "-lineinfo"], defines=[*flags, *variants[arm]])
