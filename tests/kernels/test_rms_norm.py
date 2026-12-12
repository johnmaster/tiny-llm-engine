"""Check the native RMSNorm against the PyTorch formula."""
from unittest import SkipTest, TestCase, skipUnless

try:
    import torch
except ImportError as exc:
    raise SkipTest("RMSNorm tests require PyTorch") from exc

from tinyllm.ops.cuda_kernels import load_cuda_kernels
from tinyllm.ops.normalization.rms_norm import fused_add_rms_norm, rms_norm


def reference(input, weight, eps):
    states = input.float()
    inverse_rms = torch.rsqrt(states.square().mean(dim=-1, keepdim=True) + eps)
    return (states * inverse_rms).to(input.dtype) * weight


class RMSNormTest(TestCase):
    def test_cpu_fallback_preserves_dtype_and_gradients(self):
        input = torch.linspace(-2, 2, 30, dtype=torch.bfloat16).reshape(3, 10).requires_grad_()
        weight = torch.linspace(0.5, 1.5, 10, dtype=input.dtype).requires_grad_()
        output = rms_norm(input, weight, 1e-6)
        torch.testing.assert_close(output, reference(input, weight, 1e-6))
        output.float().sum().backward()
        self.assertIsNotNone(input.grad)
        self.assertIsNotNone(weight.grad)

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_cuda_kernel_matches_reference_for_hidden_states_and_packed_qkv(self):
        if not load_cuda_kernels():
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            options = {"device": "cuda", "dtype": dtype}
            hidden = torch.randn(2, 3, 1025, **options)
            packed = torch.randn(2, 3, 8 * 128, **options)
            heads = packed[..., 4 * 128:6 * 128].view(2, 3, 2, 128)
            self.assertFalse(heads.is_contiguous())
            for input in (hidden, heads):
                with self.subTest(dtype=dtype, shape=input.shape, stride=input.stride()):
                    weight = torch.linspace(0.5, 1.5, input.size(-1), **options)
                    expected = reference(input, weight, 1e-6)
                    actual = torch.ops.tinyllm_cuda.rms_norm(input, weight, 1e-6)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(rms_norm(input, weight, 1e-6), actual)
            # Also exercise the 128-bit vectorized contiguous fast path.
            vec_hidden = torch.randn(4, 1024, **options)
            vec_weight = torch.linspace(0.5, 1.5, 1024, **options)
            torch.testing.assert_close(
                rms_norm(vec_hidden, vec_weight, 1e-6),
                reference(vec_hidden, vec_weight, 1e-6),
            )

    def test_fused_add_rms_norm_cpu_fallback_preserves_dtype_and_gradients(self):
        hidden = torch.linspace(-1, 1, 30, dtype=torch.bfloat16).reshape(3, 10).requires_grad_()
        residual = torch.linspace(0.5, 2.0, 30, dtype=torch.bfloat16).reshape(3, 10).requires_grad_()
        weight = torch.linspace(0.5, 1.5, 10, dtype=hidden.dtype).requires_grad_()
        out, updated = fused_add_rms_norm(hidden, residual, weight, 1e-6)
        expected_residual = residual + hidden
        torch.testing.assert_close(updated, expected_residual)
        torch.testing.assert_close(out, reference(expected_residual, weight, 1e-6))
        (out.float().sum() + updated.float().sum()).backward()
        self.assertIsNotNone(hidden.grad)
        self.assertIsNotNone(residual.grad)
        self.assertIsNotNone(weight.grad)

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_fused_add_rms_norm_cuda_matches_reference_vectorized_and_scalar(self):
        if not load_cuda_kernels():
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            options = {"device": "cuda", "dtype": dtype}
            # Exercise warp vectorized (128), block vectorized (4096), and scalar tail (1025).
            for width in (128, 1025, 4096):
                with self.subTest(dtype=dtype, width=width):
                    hidden = torch.randn(3, width, **options)
                    residual = torch.randn(3, width, **options)
                    weight = torch.linspace(0.5, 1.5, width, **options)
                    expected_residual = residual + hidden
                    expected_out = reference(expected_residual, weight, 1e-6)

                    actual_out, actual_residual = fused_add_rms_norm(
                        hidden.clone(), residual.clone(), weight, 1e-6
                    )
                    torch.testing.assert_close(actual_residual, expected_residual)
                    torch.testing.assert_close(actual_out, expected_out)
