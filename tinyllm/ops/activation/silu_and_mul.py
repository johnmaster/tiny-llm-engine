"""Fused SiLU gating for packed gate/up projections."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tinyllm.ops.cuda_kernels import CUDA_FLOAT_DTYPES


def silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Apply SiLU to the first half of the last axis and multiply by the second."""
    if (
        gate_up.is_cuda
        and gate_up.dtype in CUDA_FLOAT_DTYPES
        and gate_up.ndim > 0
        and gate_up.size(-1) > 0
        and gate_up.size(-1) % 2 == 0
        and gate_up.is_contiguous()
        and not (torch.is_grad_enabled() and gate_up.requires_grad)
    ):
        op = getattr(torch.ops.tinyllm_cuda, "silu_and_mul", None)
        if op is not None:
            return op(gate_up)

    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
