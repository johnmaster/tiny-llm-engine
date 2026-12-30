"""W8A8 FP8 activation quantization, fused norm+quant, capability probing, and scaled GEMM."""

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


def per_tensor_quant_fp8(
    x: torch.Tensor,
    scale_eps: float = FP8_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D ``[tokens, width]`` tensor to FP8 E4M3 per tensor.

    Returns ``(x_fp8, x_scale)`` where ``x_scale`` is ``[1]`` in ``torch.float32``.
    """
    if x.ndim != 2:
        raise ValueError(f"per_tensor_quant_fp8 expects a 2D tensor; got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        x = x.contiguous()

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    if x.size(0) == 0:
        return (
            torch.empty(x.shape, dtype=fp8_dtype, device=x.device),
            torch.ones((1,), dtype=torch.float32, device=x.device),
        )

    x_fp32 = x.to(torch.float32)
    amax = x_fp32.abs().amax().clamp(min=scale_eps)
    scale = (amax / fp8_max).reshape(1)
    inv_scale = 1.0 / scale
    x_fp8 = (x_fp32 * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return x_fp8, scale.contiguous()


def rms_norm_quant_fp8(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_eps: float = FP8_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``RMSNorm(hidden_states)`` + dynamic per-token FP8 quantization.

    Eliminates the intermediate BF16/FP16 normalized tensor write/read before FP8 GEMM.
    """
    if hidden_states.ndim != 2:
        raise ValueError(
            f"rms_norm_quant_fp8 expects a 2D tensor; got shape {tuple(hidden_states.shape)}"
        )
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()

    if (
        hidden_states.is_cuda
        and hidden_states.device == weight.device
        and hidden_states.dtype == weight.dtype
        and hidden_states.dtype in CUDA_FLOAT_DTYPES
        and weight.ndim == 1
        and weight.is_contiguous()
        and weight.numel() == hidden_states.size(1)
        and not (torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad))
    ):
        cuda_op = getattr(torch.ops.tinyllm_cuda, "rms_norm_quant_fp8", None)
        if cuda_op is not None:
            return cuda_op(hidden_states, weight, eps, scale_eps)

    states_fp32 = hidden_states.to(torch.float32)
    inv_rms = torch.rsqrt(states_fp32.square().mean(dim=-1, keepdim=True) + eps)
    normed = states_fp32 * inv_rms * weight.to(torch.float32)
    return per_token_quant_fp8(normed, scale_eps=scale_eps)


def fused_add_rms_norm_quant_fp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_eps: float = FP8_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``residual += hidden_states`` + ``RMSNorm(residual)`` + dynamic per-token FP8 quant.

    Updates ``residual`` in-place on CUDA (matching ``fused_add_rms_norm``) and returns
    ``(x_fp8, x_scale, residual)``.
    """
    if hidden_states.ndim != 2 or residual.shape != hidden_states.shape:
        raise ValueError(
            "fused_add_rms_norm_quant_fp8 expects matching 2D [tokens, width] tensors"
        )
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()

    if (
        hidden_states.is_cuda
        and hidden_states.device == residual.device == weight.device
        and hidden_states.dtype == residual.dtype == weight.dtype
        and hidden_states.dtype in CUDA_FLOAT_DTYPES
        and weight.ndim == 1
        and weight.is_contiguous()
        and weight.numel() == hidden_states.size(1)
        and not (
            torch.is_grad_enabled()
            and (hidden_states.requires_grad or residual.requires_grad or weight.requires_grad)
        )
    ):
        cuda_op = getattr(torch.ops.tinyllm_cuda, "fused_add_rms_norm_quant_fp8", None)
        if cuda_op is not None:
            x_fp8, x_scale = cuda_op(hidden_states, residual, weight, eps, scale_eps)
            return x_fp8, x_scale, residual

    updated_residual = residual + hidden_states
    x_fp8, x_scale = rms_norm_quant_fp8(updated_residual, weight, eps, scale_eps=scale_eps)
    return x_fp8, x_scale, updated_residual


def probe_fp8_scaled_mm_mode(
    device: torch.device,
    out_dtype: torch.dtype,
) -> tuple[str, bool]:
    """Probe the best ``torch._scaled_mm`` W8A8 scaling mode supported on ``device``.

    Tests both decode (``M=1``) and prefill (``M=16``) shapes so the chosen
    ``(weight_quant_scheme, use_fast_accum)`` pair works across all batch sizes on the
    active PyTorch/CUDA build (including SM120 / RTX 5090 builds where row-wise CUTLASS
    may or may not be compiled in).
    """
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"W8A8 FP8 requires bfloat16 or float16 activations; got {out_dtype}")

    w_t = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=device).t()
    candidates = (
        ("per_channel", True),
        ("per_channel", False),
        ("per_tensor", True),
        ("per_tensor", False),
    )
    last_error: Exception | None = None
    with torch.inference_mode():
        for scheme, use_fast_accum in candidates:
            try:
                scale_b = (
                    torch.ones((1, 16), dtype=torch.float32, device=device)
                    if scheme == "per_channel"
                    else torch.ones((1,), dtype=torch.float32, device=device)
                )
                for tokens in (1, 16):
                    a = torch.zeros((tokens, 16), dtype=torch.float8_e4m3fn, device=device)
                    scale_a = (
                        torch.ones((tokens, 1), dtype=torch.float32, device=device)
                        if scheme == "per_channel"
                        else torch.ones((1,), dtype=torch.float32, device=device)
                    )
                    torch._scaled_mm(
                        a,
                        w_t,
                        scale_a=scale_a,
                        scale_b=scale_b,
                        out_dtype=out_dtype,
                        use_fast_accum=use_fast_accum,
                    )
                return scheme, use_fast_accum
            except RuntimeError as exc:
                last_error = exc

    raise RuntimeError(
        f"torch._scaled_mm W8A8 FP8 is unsupported on {device} with out_dtype={out_dtype}: "
        f"{last_error}"
    )


def fp8_scaled_mm_prequant(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weight_t: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    *,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Run ``torch._scaled_mm`` directly on pre-quantized 2D FP8 activations."""
    if not x_fp8.is_cuda or not weight_t.is_cuda:
        raise RuntimeError(
            "W8A8 FP8 linear (torch._scaled_mm) requires CUDA tensors on an SM89+ GPU"
        )
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"W8A8 FP8 linear expects bfloat16 or float16 output dtype; got {out_dtype}"
        )
    if x_fp8.size(0) == 0:
        return torch.empty((0, weight_t.shape[1]), dtype=out_dtype, device=x_fp8.device)

    out = torch._scaled_mm(
        x_fp8,
        weight_t,
        scale_a=x_scale,
        scale_b=weight_scale,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )
    if bias is not None:
        out = out + bias
    return out


def fp8_scaled_mm(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Compute W8A8 FP8 linear projection via ``torch._scaled_mm``.

    - When ``weight_scale`` has shape ``[1, out_features]`` (per-channel), dynamically
      quantizes ``x`` per token (``scale_a: [M, 1]``) and runs row-wise scaled_mm.
    - When ``weight_scale`` has shape ``[1]`` (per-tensor), dynamically quantizes ``x``
      per tensor (``scale_a: [1]``) and runs tensor-wise cuBLASLt scaled_mm.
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

    if weight_scale.numel() == 1:
        x_fp8, x_scale = per_tensor_quant_fp8(x_2d)
    else:
        x_fp8, x_scale = per_token_quant_fp8(x_2d)

    out = fp8_scaled_mm_prequant(
        x_fp8,
        x_scale,
        weight_t,
        weight_scale,
        x.dtype,
        bias,
        use_fast_accum=use_fast_accum,
    )
    return out.reshape(*orig_shape[:-1], out_features)
