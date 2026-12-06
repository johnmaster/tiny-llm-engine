"""Load the shared library for the engine's native CUDA kernels."""
from __future__ import annotations

from pathlib import Path

import torch


CUDA_EXTENSION_NAME = "tinyllm_cuda_kernels"


def cuda_library_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "build" / "cuda" / f"torch-{torch.__version__}" / f"{CUDA_EXTENSION_NAME}.so"


def load_cuda_kernels() -> bool:
    """Register the prebuilt CUDA operators with PyTorch when the library exists."""
    library = cuda_library_path()
    if str(library) in torch.ops.loaded_libraries:
        return True
    if not library.is_file():
        return False
    torch.ops.load_library(str(library))
    return True
