from functools import lru_cache
from pathlib import Path

from ..._build import load_cuda


@lru_cache
def extension():
    sources = ("bindings.cpp", "prefill.cu", "fwht.cu", "repack.cu")
    return load_cuda("dcqsa_byte_pair_prefill", Path(__file__).resolve().parent, sources, ["-O3", "-lineinfo"])
