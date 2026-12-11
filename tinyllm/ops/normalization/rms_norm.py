"""Dispatch inference RMSNorm to the native CUDA extension when available."""

from __future__ import annotations

import torch

from ..cuda_kernels import CUDA_FLOAT_DTYPES


def rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize the last dimension, using FP32 statistics and Qwen3's cast order."""
    if (
        hidden_states.is_cuda
        and hidden_states.device == weight.device
        and hidden_states.dtype == weight.dtype
        and hidden_states.dtype in CUDA_FLOAT_DTYPES
        and 1 <= hidden_states.ndim <= 4
        and hidden_states.stride(-1) == 1
        and hidden_states.size(-1) > 0
        and weight.ndim == 1
        and weight.is_contiguous()
        and weight.numel() == hidden_states.size(-1)
        and not (torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad))
    ):
        cuda_rms_norm = getattr(torch.ops.tinyllm_cuda, "rms_norm", None)
        if cuda_rms_norm is not None:
            return cuda_rms_norm(hidden_states, weight, eps)

    states_fp32 = hidden_states.float()
    mean_square = states_fp32.square().mean(dim=-1, keepdim=True)
    states_fp32 = states_fp32 * torch.rsqrt(mean_square + eps)
    return weight * states_fp32.to(hidden_states.dtype)
