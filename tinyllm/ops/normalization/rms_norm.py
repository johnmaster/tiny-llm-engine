"""Dispatch inference RMSNorm and fused residual-add RMSNorm to CUDA when available."""

from __future__ import annotations

import torch

from tinyllm.ops.cuda_kernels import CUDA_FLOAT_DTYPES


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


def fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``residual = residual + hidden_states`` and ``rms_norm(residual)`` in one kernel."""
    if (
        hidden_states.is_cuda
        and hidden_states.device == residual.device == weight.device
        and hidden_states.dtype == residual.dtype == weight.dtype
        and hidden_states.dtype in CUDA_FLOAT_DTYPES
        and hidden_states.is_contiguous()
        and residual.is_contiguous()
        and hidden_states.shape == residual.shape
        and 1 <= hidden_states.ndim <= 4
        and hidden_states.size(-1) > 0
        and weight.ndim == 1
        and weight.is_contiguous()
        and weight.numel() == hidden_states.size(-1)
        and not (
            torch.is_grad_enabled()
            and (hidden_states.requires_grad or residual.requires_grad or weight.requires_grad)
        )
    ):
        cuda_fused = getattr(torch.ops.tinyllm_cuda, "fused_add_rms_norm", None)
        if cuda_fused is not None:
            cuda_fused(hidden_states, residual, weight, eps)
            return hidden_states, residual

    updated_residual = residual + hidden_states
    return rms_norm(updated_residual, weight, eps), updated_residual
