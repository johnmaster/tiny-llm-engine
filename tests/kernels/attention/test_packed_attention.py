"""Check packed paged attention across request and page boundaries."""
from itertools import accumulate
from unittest import TestCase, skipUnless

import torch

from tinyllm.attention.triton_paged import (
    paged_decode_attention,
    paged_packed_attention,
    triton,
)


class PackedAttentionTest(TestCase):
    @skipUnless(torch.cuda.is_available() and triton is not None, "requires CUDA and Triton")
    def test_packed_query_tiles_match_per_request_attention(self):
        for query_lengths in ([2, 19, 2], [1, 19, 1], [1, 1, 1]):
            with self.subTest(query_lengths=query_lengths):
                self.check_packed_attention("cuda", query_lengths)

    def check_packed_attention(self, device, query_lengths):
        block_size, head_dim, block_m = 16, 32, 16
        scale = head_dim ** -0.5
        old_lengths = [15, 50, 17]
        starts = list(accumulate(query_lengths, initial=0))
        page_ids = [[6, 1], [9, 4, 3, 0, 12], [8, 2, 10, 5, 7]]
        generator = torch.Generator(device=device).manual_seed(7)
        query = torch.randn((starts[-1], 4, head_dim), device=device, dtype=torch.float16, generator=generator)
        keys = torch.randn((13, block_size, 2, head_dim), device=device, dtype=torch.float16, generator=generator)
        values = torch.randn(keys.shape, device=device, dtype=keys.dtype, generator=generator)
        page_table = torch.tensor([row + [0] * (5 - len(row)) for row in page_ids],
                                  device=device, dtype=torch.int32)
        tiles = [(row, start) for row, count in enumerate(query_lengths) if count > 1
                 for start in range(0, count, block_m)]
        decode_rows = [row for row, count in enumerate(query_lengths) if count == 1]
        lengths = [old + count for old, count in zip(old_lengths, query_lengths)]
        actual = paged_packed_attention(
            query, keys, values, page_table,
            torch.tensor(old_lengths, device=device, dtype=torch.int32),
            torch.tensor(starts, device=device, dtype=torch.int32),
            torch.tensor(tiles, device=device, dtype=torch.int32) if tiles else None,
            scale, block_m=block_m, block_n=64,
            decode_rows=torch.tensor(decode_rows, device=device, dtype=torch.int32) if decode_rows else None,
            lengths=torch.tensor(lengths, device=device, dtype=torch.int32),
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

    @skipUnless(torch.cuda.is_available() and triton is not None, "requires CUDA and Triton")
    def test_split_kv_paged_decode_matches_reference_across_splits_and_zero_padding(self):
        device = "cuda"
        block_size, query_heads, kv_heads, head_dim = 16, 8, 2, 64
        scale = head_dim ** -0.5
        # Mix a long sequence, a very short sequence (< splits), and a zero-length CUDA Graph pad row.
        lengths = [257, 5, 0]
        max_pages = 18
        total_pages = 24
        generator = torch.Generator(device=device).manual_seed(11)
        query = torch.randn((3, query_heads, head_dim), device=device, dtype=torch.float16, generator=generator)
        keys = torch.randn((total_pages, block_size, kv_heads, head_dim), device=device, dtype=torch.float16, generator=generator)
        values = torch.randn(keys.shape, device=device, dtype=keys.dtype, generator=generator)
        page_ids = [
            list(range(17)),
            [17],
            [],
        ]
        page_table = torch.tensor(
            [row + [0] * (max_pages - len(row)) for row in page_ids],
            device=device,
            dtype=torch.int32,
        )
        lengths_tensor = torch.tensor(lengths, device=device, dtype=torch.int32)

        baseline = paged_decode_attention(
            query, keys, values, page_table, lengths_tensor, scale, num_kv_splits=1
        )
        self.assertTrue(torch.equal(baseline[2], torch.zeros_like(baseline[2])))

        for splits in (2, 4, 8, 16):
            with self.subTest(num_kv_splits=splits):
                actual = paged_decode_attention(
                    query, keys, values, page_table, lengths_tensor, scale, num_kv_splits=splits
                )
                self.assertFalse(torch.isnan(actual).any().item())
                self.assertTrue(torch.equal(actual[2], torch.zeros_like(actual[2])))
                torch.testing.assert_close(actual.float(), baseline.float(), atol=2e-3, rtol=2e-3)
