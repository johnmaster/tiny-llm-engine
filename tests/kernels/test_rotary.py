"""Verify split-half RoPE on CPU and through the native CUDA extension."""
from unittest import SkipTest, TestCase, skipUnless

try:
    import torch
except ImportError as exc:
    raise SkipTest("RoPE tests require PyTorch") from exc

from tinyllm.ops.cuda_kernels import load_cuda_kernels
from tinyllm.ops.position_encoding.rotary import apply_rotary, rotary_cos_sin


class RotaryTest(TestCase):
    def test_cpu_rotates_both_head_groups_and_broadcasts_positions(self):
        positions = torch.tensor([[0, 1]])
        cos, sin = rotary_cos_sin(positions, torch.full((2,), torch.pi / 2), torch.float32)
        head = torch.arange(1.0, 5.0).reshape(1, 1, 1, 4).expand(2, 1, 2, 4)
        query, key = apply_rotary(head.expand(2, 3, 2, 4), head, cos, sin)
        expected = torch.tensor([[1, 2, 3, 4], [-3, -4, 1, 2]], dtype=head.dtype)
        torch.testing.assert_close(query, expected.expand_as(query))
        torch.testing.assert_close(key, expected.expand_as(key))

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_cuda_matches_reference_for_strided_inputs_and_broadcast_positions(self):
        if not load_cuda_kernels():
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)

        positions = torch.arange(20, device="cuda").view(2, 10)[:, 1::2]
        inv_freq = torch.linspace(1.0, 0.01, 70, device="cuda")[::2]
        for dtype in dtypes:
            query = torch.randn(2, 5, 4, 70, device="cuda", dtype=dtype).transpose(1, 2)
            key = torch.randn(2, 5, 2, 70, device="cuda", dtype=dtype).transpose(1, 2)
            for ids in (positions, positions[:1]):
                with self.subTest(dtype=dtype, batch=ids.size(0)):
                    frequencies = ids.float().unsqueeze(-1) * inv_freq
                    phases = torch.cat((frequencies, frequencies), dim=-1)
                    reference_cos, reference_sin = phases.cos().to(dtype), phases.sin().to(dtype)
                    cos, sin = torch.ops.tinyllm_cuda.rotary_cos_sin(ids, inv_freq, dtype)
                    torch.testing.assert_close((cos, sin), (reference_cos, reference_sin))
                    torch.testing.assert_close(rotary_cos_sin(ids, inv_freq, dtype), (cos, sin))

                    expected = []
                    for tensor in (query, key):
                        first, last = tensor.chunk(2, dim=-1)
                        expected.append(
                            tensor * cos.unsqueeze(1) + torch.cat((-last, first), dim=-1) * sin.unsqueeze(1)
                        )
                    actual = torch.ops.tinyllm_cuda.apply_rotary(query, key, cos, sin)
                    torch.testing.assert_close(actual, tuple(expected))
                    torch.testing.assert_close(apply_rotary(query, key, cos, sin), actual)
