"""Check packed paged attention across request and page boundaries."""
from itertools import accumulate
from unittest import TestCase, skipUnless

import torch

from tinyllm.attention.triton_paged import paged_packed_attention, triton


class PackedAttentionTest(TestCase):
    @skipUnless(torch.cuda.is_available() and triton is not None, "requires CUDA and Triton")
    def test_packed_query_tiles_match_per_request_attention(self):
        self.check_packed_attention("cuda")

    def check_packed_attention(self, device):
        block_size, head_dim, block_m = 16, 32, 16
        scale = head_dim ** -0.5
        old_lengths = [15, 50, 17]
        query_lengths = [2, 19, 1]
        starts = list(accumulate(query_lengths, initial=0))
        page_ids = [[6, 1], [9, 4, 3, 0, 12], [8, 2, 10, 5, 7]]
        generator = torch.Generator(device=device).manual_seed(7)
        query = torch.randn((starts[-1], 4, head_dim), device=device, dtype=torch.float16, generator=generator)
        keys = torch.randn((13, block_size, 2, head_dim), device=device, dtype=torch.float16, generator=generator)
        values = torch.randn(keys.shape, device=device, dtype=keys.dtype, generator=generator)
        page_table = torch.tensor([row + [0] * (5 - len(row)) for row in page_ids],
                                  device=device, dtype=torch.int32)
        tiles = [(row, start) for row, count in enumerate(query_lengths) for start in range(0, count, block_m)]
        actual = paged_packed_attention(
            query, keys, values, page_table,
            torch.tensor(old_lengths, device=device, dtype=torch.int32),
            torch.tensor(starts, device=device, dtype=torch.int32),
            torch.tensor(tiles, device=device, dtype=torch.int32),
            scale, block_m=block_m, block_n=64,
        )

        expected = []
        for row, (start, end) in enumerate(zip(starts, starts[1:])):
            old = old_lengths[row]
            length = old + end - start
            row_keys, row_values = [
                pages[page_ids[row]].flatten(0, 1)[:length].transpose(0, 1).float().repeat_interleave(2, dim=0)
                for pages in (keys, values)
            ]
            positions = torch.arange(length, device=device)
            mask = positions[None, :] <= positions[old:, None]
            output = torch.nn.functional.scaled_dot_product_attention(
                query[start:end].transpose(0, 1).float(), row_keys, row_values, attn_mask=mask, scale=scale,
            )
            expected.append(output.transpose(0, 1))
        torch.testing.assert_close(actual.float(), torch.cat(expected), atol=2e-3, rtol=2e-3)
