"""Compile the source-only extensions using the caller's CUDA toolkit."""


def load_cuda(name, source_dir, sources, extra_cuda_cflags, defines=()):
    from torch.utils.cpp_extension import load

    return load(
        name=name,
        sources=[str(source_dir / filename) for filename in sources],
        extra_cflags=["-O3", *defines],
        extra_cuda_cflags=[*extra_cuda_cflags, *defines],
        verbose=True,
    )
