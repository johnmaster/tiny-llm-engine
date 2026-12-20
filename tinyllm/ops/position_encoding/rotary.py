"""Default RoPE coefficients and split-half rotation."""

from __future__ import annotations

import torch

from tinyllm.ops.cuda_kernels import CUDA_FLOAT_DTYPES


def rotary_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build duplicated cosine and sine coefficients from positions and FP32 frequencies."""
    if (
        position_ids.is_cuda
        and position_ids.device == inv_freq.device
        and position_ids.ndim == 2
        and position_ids.dtype == torch.int64
        and inv_freq.ndim == 1
        and inv_freq.dtype == torch.float32
        and dtype in CUDA_FLOAT_DTYPES
        and not (torch.is_grad_enabled() and inv_freq.requires_grad)
    ):
        op = getattr(torch.ops.tinyllm_cuda, "rotary_cos_sin", None)
        if op is not None:
            return op(position_ids, inv_freq, dtype)

    frequencies = position_ids.float().unsqueeze(-1) * inv_freq
    phases = torch.cat((frequencies, frequencies), dim=-1)
    return phases.cos().to(dtype), phases.sin().to(dtype)


def apply_rotary(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q and K in [batch, heads, sequence, features] layout."""
    inputs = (query, key, cos, sin)
    if (
        query.is_cuda
        and query.dtype in CUDA_FLOAT_DTYPES
        and query.ndim == key.ndim == 4
        and cos.ndim == sin.ndim == 3
        and all(
            tensor.device == query.device and tensor.dtype == query.dtype and tensor.stride(-1) == 1
            for tensor in inputs
        )
        and query.size(0) == key.size(0)
        and query.shape[2:] == key.shape[2:] == cos.shape[1:] == sin.shape[1:]
        and cos.size(0) in (1, query.size(0))
        and sin.size(0) in (1, query.size(0))
        and query.size(-1) % 2 == 0
        and not (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in inputs))
    ):
        op = getattr(torch.ops.tinyllm_cuda, "apply_rotary", None)
        if op is not None:
            return op(query, key, cos, sin)

    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    def rotate(states: torch.Tensor) -> torch.Tensor:
        first, second = states.chunk(2, dim=-1)
        scaled = states * cos
        rotated = torch.cat((-second, first), dim=-1) * sin
        return scaled + rotated

    return rotate(query), rotate(key)
