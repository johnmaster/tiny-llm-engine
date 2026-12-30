"""W8A8 FP8 activation quantization and scaled GEMM operators."""

from __future__ import annotations

import torch

from tinyllm.ops.cuda_kernels import CUDA_FLOAT_DTYPES

FP8_SCALE_EPS = 1e-12


def per_token_quant_fp8(
    x: torch.Tensor,
    scale_eps: float = FP8_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D ``[tokens, width]`` tensor to FP8 E4M3 per token.

    Returns ``(x_fp8, x_scale)`` where ``x_fp8`` is ``[tokens, width]`` in
    ``torch.float8_e4m3fn`` and ``x_scale`` is ``[tokens, 1]`` in ``torch.float32``.
    """
    if x.ndim != 2:
        raise ValueError(f"per_token_quant_fp8 expects a 2D tensor; got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        x = x.contiguous()

    if (
        x.is_cuda
        and x.dtype in CUDA_FLOAT_DTYPES
        and x.size(1) > 0
        and not (torch.is_grad_enabled() and x.requires_grad)
    ):
        cuda_op = getattr(torch.ops.tinyllm_cuda, "dynamic_per_token_quant_fp8", None)
        if cuda_op is not None:
            return cuda_op(x, scale_eps)

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    if x.size(0) == 0:
        return (
            torch.empty(x.shape, dtype=fp8_dtype, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )

    x_fp32 = x.to(torch.float32)
    amax = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=scale_eps)
    scale = amax / fp8_max
    inv_scale = 1.0 / scale
    x_fp8 = (x_fp32 * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return x_fp8, scale.contiguous()


def fp8_scaled_mm(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Compute W8A8 FP8 linear projection using dynamic per-token activation quantization.

    ``weight_t`` must be a column-major ``[in_features, out_features]`` tensor in
    ``torch.float8_e4m3fn`` and ``weight_scale`` must be ``float32`` with shape
    ``[1, out_features]`` (per-channel) or ``[1]`` (per-tensor).
    """
    if not x.is_cuda or not weight_t.is_cuda:
        raise RuntimeError(
            "W8A8 FP8 linear (torch._scaled_mm) requires CUDA tensors on an SM89+ GPU"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"W8A8 FP8 linear expects bfloat16 or float16 activations; got {x.dtype}"
        )

    orig_shape = x.shape
    out_features = weight_t.shape[1]
    x_2d = x.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    if x_2d.shape[0] == 0:
        out = torch.empty((0, out_features), dtype=x.dtype, device=x.device)
        return out.reshape(*orig_shape[:-1], out_features)

    x_fp8, x_scale = per_token_quant_fp8(x_2d)

    # Row-wise torch._scaled_mm pairs scale_a [M, 1] with scale_b [1, N].
    scale_b = weight_scale
    if scale_b.numel() == 1:
        scale_b = scale_b.expand(1, out_features).contiguous()

    out = torch._scaled_mm(
        x_fp8,
        weight_t,
        scale_a=x_scale,
        scale_b=scale_b,
        out_dtype=x.dtype,
        use_fast_accum=use_fast_accum,
    )
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], out_features)
