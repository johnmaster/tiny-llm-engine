"""Build the engine's CUDA C++ sources into one shared library."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

from tinyllm.ops.cuda_kernels import CUDA_EXTENSION_NAME, cuda_library_path


def _find_cuda_sources() -> list[Path]:
    sources = sorted(Path(__file__).resolve().parent.rglob("*.cu"))
    if not sources:
        raise SystemExit("No CUDA kernel sources found in tinyllm/ops.")

    name_counts = Counter(source.name for source in sources)
    duplicates = [name for name, count in name_counts.items() if count > 1]
    if duplicates:
        raise SystemExit(
            f"CUDA source filenames must be unique, found duplicates: {', '.join(duplicates)}"
        )
    return sources


def main() -> None:
    if torch.version.cuda is None or CUDA_HOME is None:
        raise SystemExit("Building CUDA kernels requires CUDA PyTorch and a CUDA toolkit.")
    if not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        raise SystemExit(
            f"nvcc was not found under {CUDA_HOME}. Set CUDA_HOME to your CUDA toolkit."
        )
    if not is_ninja_available():
        raise SystemExit("Building CUDA kernels requires Ninja on PATH.")
    if not torch.cuda.is_available() and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        raise SystemExit("Set TORCH_CUDA_ARCH_LIST when building without a visible CUDA GPU.")

    sources = _find_cuda_sources()
    output = cuda_library_path()
    build_dir = output.parent
    build_dir.mkdir(parents=True, exist_ok=True)
    load(
        name=CUDA_EXTENSION_NAME,
        sources=[str(source) for source in sources],
        extra_cuda_cflags=["-O3"],
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=True,
    )
    if not output.is_file():
        raise SystemExit(f"CUDA kernel build did not produce {output}")
    print(f"Built CUDA kernels: {output}")


if __name__ == "__main__":
    main()
