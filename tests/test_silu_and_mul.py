"""Compare fused SiLU gating with separate PyTorch operations."""
from unittest import SkipTest, TestCase, skipUnless

try:
    import torch
    from torch.nn import functional as F
except ImportError as exc:
    raise SkipTest("SiLU tests require PyTorch") from exc

from tinyllm.ops.activation.silu_and_mul import silu_and_mul
from tinyllm.ops.cuda_kernels import load_cuda_kernels


class SiluAndMulTest(TestCase):
    def test_cpu_fallback_preserves_the_packed_layout_and_gradients(self):
        packed = torch.linspace(-3, 3, 60, dtype=torch.bfloat16).view(2, 3, 10).requires_grad_()
        gate, up = packed.chunk(2, dim=-1)
        actual = silu_and_mul(packed)
        torch.testing.assert_close(actual, F.silu(gate) * up)
        actual.float().sum().backward()
        self.assertIsNotNone(packed.grad)

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_cuda_matches_eager_for_multiple_dtypes_and_a_partial_block(self):
        if not load_cuda_kernels():
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                packed = torch.randn(2, 3, 514, device="cuda", dtype=dtype)
                gate, up = packed.chunk(2, dim=-1)
                actual = torch.ops.tinyllm_cuda.silu_and_mul(packed)
                torch.testing.assert_close(actual, F.silu(gate) * up)
                torch.testing.assert_close(silu_and_mul(packed), actual)
