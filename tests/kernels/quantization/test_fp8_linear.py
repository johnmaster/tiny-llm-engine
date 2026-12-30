"""Numerical and CUDA Graph tests for W8A8 FP8 quantization and scaled_mm."""

from __future__ import annotations

from unittest import SkipTest, TestCase, skipUnless

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise SkipTest("FP8 kernel tests require PyTorch") from exc

from tinyllm.model_executor.layers.linear import LinearBase
from tinyllm.ops.cuda_kernels import load_cuda_kernels
from tinyllm.ops.quantization.fp8 import (
    FP8_SCALE_EPS,
    fp8_scaled_mm,
    per_tensor_quant_fp8,
    per_token_quant_fp8,
    probe_fp8_scaled_mm_mode,
)
from tinyllm.quantization import Fp8Config


def _has_fp8_tensor_cores() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() >= (8, 9)


def _reference_per_token_quant_fp8(
    x: torch.Tensor, scale_eps: float = FP8_SCALE_EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    x_fp32 = x.to(torch.float32)
    amax = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=scale_eps)
    scale = amax / fp8_max
    inv_scale = 1.0 / scale
    x_fp8 = (x_fp32 * inv_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return x_fp8, scale.contiguous()


def _reference_dequantize_linear(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    w_dequant = (weight_t.to(torch.float32) * weight_scale).to(x.dtype)
    out = x_2d @ w_dequant
    if bias is not None:
        out = out + bias
    return out.reshape(*x.shape[:-1], -1)


class Fp8QuantKernelTest(TestCase):
    def test_cpu_per_token_quant_fp8_handles_zero_and_empty_rows(self):
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        x[2].zero_()
        x_fp8, x_scale = per_token_quant_fp8(x)
        self.assertEqual(x_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(x_fp8.shape, (4, 32))
        self.assertEqual(x_scale.dtype, torch.float32)
        self.assertEqual(x_scale.shape, (4, 1))
        self.assertFalse(torch.isnan(x_fp8.float()).any())

        empty_fp8, empty_scale = per_token_quant_fp8(torch.empty((0, 32), dtype=torch.bfloat16))
        self.assertEqual(empty_fp8.shape, (0, 32))
        self.assertEqual(empty_scale.shape, (0, 1))

        t_fp8, t_scale = per_tensor_quant_fp8(x)
        self.assertEqual(t_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(t_fp8.shape, (4, 32))
        self.assertEqual(t_scale.dtype, torch.float32)
        self.assertEqual(t_scale.shape, (1,))
        self.assertFalse(torch.isnan(t_fp8.float()).any())

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_cuda_dynamic_per_token_quant_fp8_matches_reference(self):
        if not load_cuda_kernels() or not hasattr(
            torch.ops.tinyllm_cuda, "dynamic_per_token_quant_fp8"
        ):
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")

        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)

        for dtype in dtypes:
            # Cover warp vectorized (128), scalar tail (1025), and Qwen3 widths (4096, 12288).
            for width in (128, 1025, 4096, 12288):
                with self.subTest(dtype=dtype, width=width):
                    x = torch.randn(5, width, device="cuda", dtype=dtype)
                    x[2].zero_()
                    ref_q, ref_scale = _reference_per_token_quant_fp8(x)
                    cuda_q, cuda_scale = torch.ops.tinyllm_cuda.dynamic_per_token_quant_fp8(
                        x, FP8_SCALE_EPS
                    )
                    wrap_q, wrap_scale = per_token_quant_fp8(x)

                    torch.testing.assert_close(cuda_scale, ref_scale, rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(cuda_q.float(), ref_q.float(), rtol=0, atol=0)
                    torch.testing.assert_close(wrap_scale, cuda_scale, rtol=0, atol=0)
                    torch.testing.assert_close(wrap_q.float(), cuda_q.float(), rtol=0, atol=0)

        empty = torch.empty((0, 4096), device="cuda", dtype=torch.bfloat16)
        empty_q, empty_scale = torch.ops.tinyllm_cuda.dynamic_per_token_quant_fp8(
            empty, FP8_SCALE_EPS
        )
        self.assertEqual(empty_q.shape, (0, 4096))
        self.assertEqual(empty_scale.shape, (0, 1))

    @skipUnless(_has_fp8_tensor_cores(), "W8A8 FP8 GEMM requires an SM89+ CUDA GPU")
    @torch.inference_mode()
    def test_w8a8_fp8_linear_matches_reference_on_qwen3_shapes(self):
        load_cuda_kernels()
        torch.manual_seed(42)
        scheme, use_fast_accum = probe_fp8_scaled_mm_mode(torch.device("cuda"), torch.bfloat16)

        qwen3_shapes = (
            (4096, 6144),
            (4096, 4096),
            (4096, 24576),
            (12288, 4096),
        )
        for in_features, out_features in qwen3_shapes:
            weight = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
            weight *= 0.02
            layer = LinearBase(
                in_features,
                out_features,
                quant_config=Fp8Config(
                    weight_quant_scheme=scheme,
                    use_fast_accum=use_fast_accum,
                ),
                prefix="model.layers.0.proj",
            )
            layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
            layer.quant_method.process_weights_after_loading(layer)

            for tokens in (1, 4, 8, 15, 64, 128, 512):
                with self.subTest(in_features=in_features, out_features=out_features, M=tokens):
                    x = torch.randn(tokens, in_features, device="cuda", dtype=torch.bfloat16)
                    actual = layer(x)
                    ref_bf16 = F.linear(x, weight)
                    ref_w8a16 = _reference_dequantize_linear(x, layer.weight, layer.weight_scale)

                    self.assertEqual(actual.shape, (tokens, out_features))
                    self.assertEqual(actual.dtype, torch.bfloat16)

                    cos_bf16 = F.cosine_similarity(
                        actual.float().flatten(), ref_bf16.float().flatten(), dim=0
                    )
                    cos_w8a16 = F.cosine_similarity(
                        actual.float().flatten(), ref_w8a16.float().flatten(), dim=0
                    )
                    rel_l2 = torch.linalg.norm(actual.float() - ref_w8a16.float()) / (
                        torch.linalg.norm(ref_w8a16.float()) + 1e-8
                    )
                    self.assertGreater(float(cos_bf16), 0.995)
                    self.assertGreater(float(cos_w8a16), 0.997)
                    self.assertLess(float(rel_l2), 0.05)

    @skipUnless(_has_fp8_tensor_cores(), "W8A8 FP8 GEMM requires an SM89+ CUDA GPU")
    @torch.inference_mode()
    def test_w8a8_fp8_linear_supports_3d_inputs_bias_per_tensor_and_cuda_graph(self):
        load_cuda_kernels()
        torch.manual_seed(123)

        weight = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05
        bias = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.01

        scheme, use_fast_accum = probe_fp8_scaled_mm_mode(torch.device("cuda"), torch.bfloat16)
        schemes_to_test = ("per_channel", "per_tensor") if scheme == "per_channel" else ("per_tensor",)

        for test_scheme in schemes_to_test:
            layer = LinearBase(
                256,
                512,
                bias=True,
                quant_config=Fp8Config(
                    weight_quant_scheme=test_scheme,
                    use_fast_accum=use_fast_accum,
                ),
                prefix="model.layers.0.self_attn.o_proj",
            )
            layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
            layer.bias = nn.Parameter(bias.clone(), requires_grad=False)
            layer.quant_method.process_weights_after_loading(layer)

            x_3d = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
            actual = layer(x_3d)
            expected = F.linear(x_3d, weight, bias)
            self.assertEqual(actual.shape, (2, 8, 512))
            cos = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
            self.assertGreater(float(cos), 0.99)

        # Verify CUDA Graph capture and replay produce identical output to eager.
        layer = LinearBase(
            256,
            512,
            quant_config=Fp8Config(
                weight_quant_scheme=scheme,
                use_fast_accum=use_fast_accum,
            ),
            prefix="model.layers.0.self_attn.o_proj",
        )
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.quant_method.process_weights_after_loading(layer)

        static_x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        # Warmup before capture to initialize cuBLASLt/CUTLASS workspaces.
        _ = fp8_scaled_mm(
            static_x,
            layer.weight,
            layer.weight_scale,
            use_fast_accum=use_fast_accum,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = layer(static_x)

        fresh_x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        static_x.copy_(fresh_x)
        graph.replay()
        torch.cuda.synchronize()

        eager_out = layer(fresh_x)
        torch.testing.assert_close(static_out, eager_out, rtol=0, atol=0)
