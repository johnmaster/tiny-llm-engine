"""Verify physical slot mapping and the CUDA paged KV write."""
from unittest import SkipTest, TestCase, skipUnless

try:
    import torch
except ImportError as exc:
    raise SkipTest("KV write tests require PyTorch") from exc

from tinyllm.kv_cache import PagedKVTensorStore
from tinyllm.ops.cuda_kernels import load_cuda_kernels


class ReshapeAndCacheTest(TestCase):
    def test_slots_use_copied_tail_and_pad_shorter_rows(self):
        store = PagedKVTensorStore(
            torch=torch, num_blocks=6, block_size=4, num_layers=1, num_kv_heads=2,
            head_dim=3, dtype=torch.float32, device="cpu",
        )
        original = store.allocate(3)
        prefix = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
        store.write_layer(original, 0, 0, prefix, -prefix)
        fork = store.manager.fork(original)
        second = store.allocate(1)

        with store.manager.reserve_batch([(fork, 3), (second, 1)]) as staged:
            slots = store.device_append_slots(staged, [3, 1], [3, 1])
            pages, _ = store.device_page_table(staged)
            copied_tail, next_page = pages[0].tolist()
            self.assertNotEqual(copied_tail, original.block_ids[0])
            self.assertEqual(
                slots.tolist(),
                [[copied_tail * 4 + 3, next_page * 4, next_page * 4 + 1],
                 [pages[1, 0].item() * 4 + 1, -1, -1]],
            )
            keys, values = store.layer_pages(0, required_blocks=1)
            torch.testing.assert_close(keys[copied_tail, :3], prefix)
            torch.testing.assert_close(values[copied_tail, :3], -prefix)
        for table in (original, fork, second):
            store.release(table)

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    @torch.inference_mode()
    def test_cuda_writes_strided_keys_and_values_across_pages(self):
        if not load_cuda_kernels() or not hasattr(torch.ops.tinyllm_cuda, "reshape_and_cache"):
            self.skipTest("build the extension with python -m tinyllm.ops.build_cuda_kernels")
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        slots = torch.tensor([[11, 12, 13], [1, -1, -1]], device="cuda")
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                key = torch.randn(2, 3, 2, 65, device="cuda", dtype=dtype).transpose(1, 2)
                value = torch.randn(2, 2, 3, 130, device="cuda", dtype=dtype)[..., ::2]
                key_cache = torch.full((4, 4, 2, 65), -10, device="cuda", dtype=dtype)
                value_cache = torch.full_like(key_cache, 10)
                expected_keys, expected_values = key_cache.clone(), value_cache.clone()
                for batch, token, slot in [(0, 0, 11), (0, 1, 12), (0, 2, 13), (1, 0, 1)]:
                    page, offset = divmod(slot, 4)
                    expected_keys[page, offset] = key[batch, :, token]
                    expected_values[page, offset] = value[batch, :, token]

                torch.ops.tinyllm_cuda.reshape_and_cache(key, value, key_cache, value_cache, slots)
                torch.testing.assert_close(key_cache, expected_keys, rtol=0, atol=0)
                torch.testing.assert_close(value_cache, expected_values, rtol=0, atol=0)
