"""Build the engine's CUDA C++ sources into one shared library."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

from .cuda_kernels import CUDA_EXTENSION_NAME, cuda_library_path


def main() -> None:
    if torch.version.cuda is None or CUDA_HOME is None:
        raise SystemExit("Building CUDA kernels requires CUDA PyTorch and a CUDA toolkit.")
    if not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        raise SystemExit(f"nvcc was not found under {CUDA_HOME}. Set CUDA_HOME to your CUDA toolkit.")
    if not is_ninja_available():
        raise SystemExit("Building CUDA kernels requires Ninja on PATH.")
    if not torch.cuda.is_available() and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        raise SystemExit("Set TORCH_CUDA_ARCH_LIST when building without a visible CUDA GPU.")

    sources = sorted(Path(__file__).resolve().parent.rglob("*.cu"))
    if not sources:
        raise SystemExit("No CUDA kernel sources found in tinyllm/ops.")
    if len({source.name for source in sources}) != len(sources):
        raise SystemExit("CUDA source filenames must be unique across tinyllm/ops categories.")

    output = cuda_library_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    load(
        name=CUDA_EXTENSION_NAME,
        sources=[str(source) for source in sources],
        extra_cuda_cflags=["-O3"],
        build_directory=str(output.parent),
        is_python_module=False,
        verbose=True,
    )
    if not output.is_file():
        raise SystemExit(f"CUDA kernel build did not produce {output}")
    print(f"Built CUDA kernels: {output}")


if __name__ == "__main__":
    main()
