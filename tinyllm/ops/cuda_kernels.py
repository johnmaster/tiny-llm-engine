"""Load the shared library for the engine's native CUDA kernels."""

from __future__ import annotations

from pathlib import Path

import torch


CUDA_EXTENSION_NAME = "tinyllm_cuda_kernels"
CUDA_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def cuda_library_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    build_dir = repo_root / "build" / "cuda" / f"torch-{torch.__version__}"
    return build_dir / f"{CUDA_EXTENSION_NAME}.so"


def load_cuda_kernels() -> bool:
    """Register the prebuilt CUDA operators with PyTorch when the library exists."""
    library = cuda_library_path()
    library_path = str(library)
    if library_path in torch.ops.loaded_libraries:
        return True
    if not library.is_file():
        return False
    torch.ops.load_library(library_path)
    return True
