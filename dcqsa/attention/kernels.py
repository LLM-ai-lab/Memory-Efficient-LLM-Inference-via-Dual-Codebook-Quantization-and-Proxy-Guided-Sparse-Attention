from pathlib import Path

from .._build import load_cuda
from functools import lru_cache

SRC = Path(__file__).resolve().with_name("csrc")

@lru_cache
def attention():
    flags = [
        "-DDCOSA_REGISTER_MMA=1", "-DDCOSA_FIXED_ADDRESS=1", "-DDCOSA_EXACT_REDUCE=1",
        "-DDCOSA_TENSOR_PV=1", "-DDCOSA_TENSOR_ATTENTION=1", "-DDCOSA_TC_TILE=32",
        "-DDCOSA_DIRECT_PV=1", "-DDCOSA_PREPACKED_Q=1", "-DDCOSA_COUNT_SORT=1",
        "-DDCOSA_APPEND_VECTOR=1", "-DDCOSA_REUSE_SORT=1", "-DDCOSA_ROUTE_ITER=8",
    ]
    return load_cuda(
        name="dcq_review_attention",
        source_dir=SRC,
        sources=("native_binding.cpp", "decode.cpp", "fused.cu", "append.cu", "initial_route.cu"),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", *flags],
    )

@lru_cache
def prefill():
    return load_cuda(name="dcq_review_prefill", source_dir=SRC, sources=("prefill.cu",),
                extra_cuda_cflags=["-O3", "-lineinfo"])

@lru_cache
def quest():
    return load_cuda(name="dcq_review_quest", source_dir=SRC, sources=("quest.cu",),
                extra_cuda_cflags=["-O3", "-lineinfo"])

if __name__ == "__main__":
    attention()
    prefill()


@lru_cache
def rotary_writer(model_name):
    sources = {"llama3_8b": "route_write.cu", "llama2_13b": "route_append.cu"}
    return load_cuda(f"dcqsa_writer_{model_name}_v1", SRC, (sources[model_name],), ["-O3", "--use_fast_math"])
