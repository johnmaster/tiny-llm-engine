"""Triton decode and causal prefill attention over a paged KV cache.

The kernels follow each request's block table directly; KV pages are never
gathered into a dense sequence tensor.
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only on non-GPU installs
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _paged_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        table_ptr,
        length_ptr,
        out_ptr,
        request_rows_ptr,
        query_start_loc_ptr,
        q_stride_b,
        q_stride_h,
        k_stride_p,
        k_stride_t,
        k_stride_h,
        v_stride_p,
        v_stride_t,
        v_stride_h,
        table_stride_b,
        table_stride_p,
        out_stride_b,
        out_stride_h,
        query_heads: tl.constexpr,
        kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        page_size: tl.constexpr,
        scale,
        k_scale,
        v_scale,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        request = tl.program_id(0)
        token = request
        if PACKED:
            request = tl.load(request_rows_ptr + request)
            token = tl.load(query_start_loc_ptr + request)
        query_head = tl.program_id(1)
        kv_head = query_head // (query_heads // kv_heads)
        d = tl.arange(0, BLOCK_D)
        q = tl.load(
            q_ptr + token * q_stride_b + query_head * q_stride_h + d, d < head_dim, other=0
        ).to(tl.float32)
        seq_len = tl.load(length_ptr + request)
        running_max = tl.full((), -float("inf"), tl.float32)
        running_sum = tl.full((), 0.0, tl.float32)
        running_out = tl.full((BLOCK_D,), 0.0, tl.float32)
        t = tl.arange(0, BLOCK_T)

        for start in range(0, seq_len, BLOCK_T):
            positions = start + t
            valid = positions < seq_len
            logical_page = positions // page_size
            physical_page = tl.load(
                table_ptr + request * table_stride_b + logical_page * table_stride_p,
                valid,
                other=0,
            )
            page_offset = positions % page_size
            key_offsets = (
                physical_page[:, None] * k_stride_p
                + page_offset[:, None] * k_stride_t
                + kv_head * k_stride_h
                + d[None, :]
            )
            key = tl.load(
                k_ptr + key_offsets, valid[:, None] & (d[None, :] < head_dim), other=0
            ).to(tl.float32)
            scores = tl.sum(key * q[None, :], axis=1) * (scale * k_scale)
            scores = tl.where(valid, scores, -float("inf"))
            block_max = tl.max(scores, axis=0)
            new_max = tl.maximum(running_max, block_max)
            old_scale = tl.exp(running_max - new_max)
            weights = tl.exp(scores - new_max)
            value_offsets = (
                physical_page[:, None] * v_stride_p
                + page_offset[:, None] * v_stride_t
                + kv_head * v_stride_h
                + d[None, :]
            )
            value = tl.load(
                v_ptr + value_offsets, valid[:, None] & (d[None, :] < head_dim), other=0
            ).to(tl.float32)
            running_out = running_out * old_scale + tl.sum(weights[:, None] * value, axis=0)
            running_sum = running_sum * old_scale + tl.sum(weights, axis=0)
            running_max = new_max

        # Unused CUDA Graph rows have no KV tokens and produce a zero vector.
        output = (running_out * v_scale) / tl.where(seq_len > 0, running_sum, 1.0)
        tl.store(
            out_ptr + token * out_stride_b + query_head * out_stride_h + d, output, d < head_dim
        )

    @triton.jit
    def _paged_decode_split_kv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        table_ptr,
        length_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        request_rows_ptr,
        query_start_loc_ptr,
        q_stride_b,
        q_stride_h,
        k_stride_p,
        k_stride_t,
        k_stride_h,
        v_stride_p,
        v_stride_t,
        v_stride_h,
        table_stride_b,
        table_stride_p,
        mid_stride_b,
        mid_stride_h,
        mid_stride_s,
        lse_stride_b,
        lse_stride_h,
        query_heads: tl.constexpr,
        kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        page_size: tl.constexpr,
        scale,
        k_scale,
        v_scale,
        num_splits,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        req_prog = tl.program_id(0)
        query_head = tl.program_id(1)
        split_id = tl.program_id(2)
        request = req_prog
        token = req_prog
        if PACKED:
            request = tl.load(request_rows_ptr + req_prog)
            token = tl.load(query_start_loc_ptr + request)
        kv_head = query_head // (query_heads // kv_heads)
        d = tl.arange(0, BLOCK_D)
        seq_len = tl.load(length_ptr + request)

        num_blocks = tl.cdiv(seq_len, BLOCK_T)
        blocks_per_split = tl.cdiv(num_blocks, num_splits)
        split_start_block = split_id * blocks_per_split
        split_end_block = tl.minimum(split_start_block + blocks_per_split, num_blocks)
        split_start = split_start_block * BLOCK_T
        split_end = tl.minimum(split_end_block * BLOCK_T, seq_len)

        lse_offset = req_prog * lse_stride_b + query_head * lse_stride_h + split_id
        mid_offset = (
            req_prog * mid_stride_b + query_head * mid_stride_h + split_id * mid_stride_s + d
        )
        if split_start >= split_end:
            tl.store(mid_lse_ptr + lse_offset, -float("inf"))
            tl.store(mid_out_ptr + mid_offset, tl.zeros((BLOCK_D,), dtype=tl.float32), d < head_dim)
            return

        q = tl.load(
            q_ptr + token * q_stride_b + query_head * q_stride_h + d, d < head_dim, other=0
        ).to(tl.float32)
        running_max = tl.full((), -float("inf"), tl.float32)
        running_sum = tl.full((), 0.0, tl.float32)
        running_out = tl.full((BLOCK_D,), 0.0, tl.float32)
        t = tl.arange(0, BLOCK_T)

        for start in range(split_start, split_end, BLOCK_T):
            positions = start + t
            valid = positions < split_end
            logical_page = positions // page_size
            physical_page = tl.load(
                table_ptr + request * table_stride_b + logical_page * table_stride_p,
                valid,
                other=0,
            )
            page_offset = positions % page_size
            key_offsets = (
                physical_page[:, None] * k_stride_p
                + page_offset[:, None] * k_stride_t
                + kv_head * k_stride_h
                + d[None, :]
            )
            key = tl.load(
                k_ptr + key_offsets, valid[:, None] & (d[None, :] < head_dim), other=0
            ).to(tl.float32)
            scores = tl.sum(key * q[None, :], axis=1) * (scale * k_scale)
            scores = tl.where(valid, scores, -float("inf"))
            block_max = tl.max(scores, axis=0)
            new_max = tl.maximum(running_max, block_max)
            old_scale = tl.exp(running_max - new_max)
            weights = tl.exp(scores - new_max)
            value_offsets = (
                physical_page[:, None] * v_stride_p
                + page_offset[:, None] * v_stride_t
                + kv_head * v_stride_h
                + d[None, :]
            )
            value = tl.load(
                v_ptr + value_offsets, valid[:, None] & (d[None, :] < head_dim), other=0
            ).to(tl.float32)
            running_out = running_out * old_scale + tl.sum(weights[:, None] * value, axis=0)
            running_sum = running_sum * old_scale + tl.sum(weights, axis=0)
            running_max = new_max

        safe_sum = tl.maximum(running_sum, 1.0e-20)
        tl.store(mid_lse_ptr + lse_offset, running_max + tl.log(safe_sum))
        tl.store(mid_out_ptr + mid_offset, (running_out * v_scale) / safe_sum, d < head_dim)

    @triton.jit
    def _paged_decode_reduce_kernel(
        mid_out_ptr,
        mid_lse_ptr,
        out_ptr,
        request_rows_ptr,
        query_start_loc_ptr,
        mid_stride_b,
        mid_stride_h,
        mid_stride_s,
        lse_stride_b,
        lse_stride_h,
        out_stride_b,
        out_stride_h,
        head_dim: tl.constexpr,
        num_splits,
        BLOCK_D: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        req_prog = tl.program_id(0)
        query_head = tl.program_id(1)
        token = req_prog
        if PACKED:
            request = tl.load(request_rows_ptr + req_prog)
            token = tl.load(query_start_loc_ptr + request)
        d = tl.arange(0, BLOCK_D)
        global_max = tl.full((), -float("inf"), tl.float32)
        global_sum = tl.full((), 0.0, tl.float32)
        acc = tl.full((BLOCK_D,), 0.0, tl.float32)

        for split_id in range(0, num_splits):
            lse = tl.load(
                mid_lse_ptr + req_prog * lse_stride_b + query_head * lse_stride_h + split_id
            )
            is_valid = lse > -1.0e30
            new_max = tl.where(is_valid, tl.maximum(global_max, lse), global_max)
            old_scale = tl.where(global_sum > 0.0, tl.exp(global_max - new_max), 0.0)
            split_weight = tl.where(is_valid, tl.exp(lse - new_max), 0.0)
            part = tl.load(
                mid_out_ptr
                + req_prog * mid_stride_b
                + query_head * mid_stride_h
                + split_id * mid_stride_s
                + d,
                d < head_dim,
                other=0.0,
            )
            acc = acc * old_scale + part * split_weight
            global_sum = global_sum * old_scale + split_weight
            global_max = new_max

        output = tl.where(global_sum > 0.0, acc / tl.maximum(global_sum, 1.0e-20), 0.0)
        tl.store(
            out_ptr + token * out_stride_b + query_head * out_stride_h + d, output, d < head_dim
        )

    @triton.jit
    def _paged_prefill_tiled_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        table_ptr,
        old_length_ptr,
        query_length_ptr,
        tiles_ptr,
        out_ptr,
        q_stride_b,
        q_stride_h,
        q_stride_q,
        k_stride_p,
        k_stride_t,
        k_stride_h,
        v_stride_p,
        v_stride_t,
        v_stride_h,
        table_stride_b,
        table_stride_p,
        out_stride_b,
        out_stride_h,
        out_stride_q,
        query_width,
        query_heads: tl.constexpr,
        kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        page_size: tl.constexpr,
        scale,
        k_scale,
        v_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PACKED: tl.constexpr,
        KV_FP8: tl.constexpr,
    ):
        query_head = tl.program_id(1)
        if PACKED:
            tile = tl.program_id(0)
            request = tl.load(tiles_ptr + 2 * tile)
            query_start = tl.load(tiles_ptr + 2 * tile + 1)
            offset = tl.load(query_length_ptr + request)
            query_length = tl.load(query_length_ptr + request + 1) - offset
            q_base = offset * q_stride_q
            out_base = offset * out_stride_q
            output_width = query_length
        else:
            request = tl.program_id(0)
            query_start = tl.program_id(2) * BLOCK_M
            query_length = tl.load(query_length_ptr + request)
            q_base = request * q_stride_b
            out_base = request * out_stride_b
            output_width = query_width

        query_positions = query_start + tl.arange(0, BLOCK_M)
        d = tl.arange(0, BLOCK_D)
        output_ptr = (
            out_ptr
            + out_base
            + query_head * out_stride_h
            + query_positions[:, None] * out_stride_q
            + d[None, :]
        )

        if query_start >= query_length:
            tl.store(
                output_ptr,
                0.0,
                (query_positions[:, None] < output_width) & (d[None, :] < head_dim),
            )
        else:
            kv_head = query_head // (query_heads // kv_heads)
            old_length = tl.load(old_length_ptr + request)
            query_end = tl.minimum(query_length, query_start + BLOCK_M)
            kv_length = old_length + query_end
            query_valid = query_positions < query_length
            q = tl.load(
                q_ptr
                + q_base
                + query_head * q_stride_h
                + query_positions[:, None] * q_stride_q
                + d[None, :],
                query_valid[:, None] & (d[None, :] < head_dim),
                other=0,
            )

            running_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
            running_sum = tl.full((BLOCK_M,), 0.0, tl.float32)
            running_out = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
            key_positions_in_query = old_length + query_positions
            offsets = tl.arange(0, BLOCK_N)

            for start in range(0, kv_length, BLOCK_N):
                positions = start + offsets
                valid_key = positions < kv_length
                logical_pages = positions // page_size
                physical_pages = tl.load(
                    table_ptr + request * table_stride_b + logical_pages * table_stride_p,
                    valid_key,
                    other=0,
                )
                page_offsets = positions % page_size
                key = tl.load(
                    k_ptr
                    + physical_pages[:, None] * k_stride_p
                    + page_offsets[:, None] * k_stride_t
                    + kv_head * k_stride_h
                    + d[None, :],
                    valid_key[:, None] & (d[None, :] < head_dim),
                    other=0,
                )
                value = tl.load(
                    v_ptr
                    + physical_pages[:, None] * v_stride_p
                    + page_offsets[:, None] * v_stride_t
                    + kv_head * v_stride_h
                    + d[None, :],
                    valid_key[:, None] & (d[None, :] < head_dim),
                    other=0,
                )

                if KV_FP8:
                    key = key.to(q.dtype)
                    value = value.to(q.dtype)

                scores = tl.dot(q, tl.trans(key)).to(tl.float32) * (scale * k_scale)
                causal = (
                    query_valid[:, None]
                    & valid_key[None, :]
                    & (positions[None, :] <= key_positions_in_query[:, None])
                )
                scores = tl.where(causal, scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                new_max = tl.maximum(running_max, tile_max)
                alpha = tl.where(
                    running_max == -float("inf"),
                    0.0,
                    tl.exp(running_max - new_max),
                )
                probabilities = tl.where(causal, tl.exp(scores - new_max[:, None]), 0.0)
                running_out = running_out * alpha[:, None] + tl.dot(
                    probabilities.to(value.dtype), value
                )
                running_sum = running_sum * alpha + tl.sum(probabilities, axis=1)
                running_max = new_max

            result = (running_out * v_scale) / tl.maximum(running_sum[:, None], 1.0e-20)
            result = tl.where(query_valid[:, None], result, 0.0)
            tl.store(
                output_ptr,
                result,
                (query_positions[:, None] < output_width) & (d[None, :] < head_dim),
            )


MAX_DECODE_KV_SPLITS = 4


def choose_decode_num_kv_splits(batch_size: int, query_heads: int) -> int:
    """Choose a bucket-aligned, bounded Split-KV factor for FlashDecoding.

    Bucketing ``batch_size`` to its power-of-2 CUDA Graph bucket ensures eager
    and CUDA Graph decode always select the exact same split count (avoiding
    graph/eager divergence on non-power-of-2 batches), while capping splits at
    ``MAX_DECODE_KV_SPLITS`` prevents over-splitting on small/short decode batches.
    """
    bucket = 1 << (max(1, batch_size) - 1).bit_length()
    parallelism = max(1, bucket * max(1, query_heads))
    if parallelism >= 256:
        return 1
    if parallelism >= 64:
        return 2
    return MAX_DECODE_KV_SPLITS


def paged_decode_attention(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    page_table: Any,
    lengths: Any,
    scale: float,
    *,
    num_kv_splits: int | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Any:
    """Compute batched one-token attention using a device-side block table.

    Args:
        query: ``[batch, query_heads, head_dim]``.
        key_cache/value_cache: ``[pages, page_size, kv_heads, head_dim]``.
        page_table: padded ``[batch, max_pages]`` tensor of physical page IDs.
        lengths: ``[batch]`` tensor of valid KV token counts.
        num_kv_splits: Optional FlashDecoding split factor; chosen statically by
            ``(batch, query_heads)`` when ``None``.
        k_scale/v_scale: Dequantization scales for FP8 KV caches (1.0 for BF16/FP16).
    """
    if triton is None:
        raise RuntimeError(
            "Triton is required for paged decode; install a CUDA PyTorch build "
            "that includes Triton (the RTX 5090 environment uses PyTorch 2.11)."
        )
    if query.device.type != "cuda":
        raise RuntimeError("Triton paged decode requires CUDA tensors")

    _, query_heads, head_dim = query.shape
    _validate_kv_layout(key_cache, value_cache, query_heads, head_dim)
    output = query.new_empty(query.shape)
    _launch_paged_decode(
        query,
        key_cache,
        value_cache,
        page_table,
        lengths,
        scale,
        output,
        num_kv_splits=num_kv_splits,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    return output


def _launch_paged_decode(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    page_table: Any,
    lengths: Any,
    scale: float,
    output: Any,
    *,
    request_rows: Any = None,
    query_start_loc: Any = None,
    num_kv_splits: int | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    packed = request_rows is not None
    batch_size, query_heads, head_dim = query.shape
    _, page_size, kv_heads, _ = key_cache.shape
    if packed:
        batch_size = request_rows.numel()
    if batch_size == 0:
        return

    splits = (
        choose_decode_num_kv_splits(batch_size, query_heads)
        if num_kv_splits is None
        else int(num_kv_splits)
    )
    if splits < 1:
        raise ValueError("num_kv_splits must be at least 1")

    block_d = triton.next_power_of_2(head_dim)
    if splits == 1:
        _paged_decode_kernel[(batch_size, query_heads)](
            query,
            key_cache,
            value_cache,
            page_table,
            lengths,
            output,
            request_rows,
            query_start_loc,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            page_table.stride(0),
            page_table.stride(1),
            output.stride(0),
            output.stride(1),
            query_heads,
            kv_heads,
            head_dim,
            page_size,
            scale,
            k_scale,
            v_scale,
            32,
            block_d,
            packed,
            num_warps=4,
        )
        return

    import torch

    mid_out = torch.empty(
        (batch_size, query_heads, splits, head_dim), dtype=torch.float32, device=query.device
    )
    mid_lse = torch.empty(
        (batch_size, query_heads, splits), dtype=torch.float32, device=query.device
    )
    _paged_decode_split_kv_kernel[(batch_size, query_heads, splits)](
        query,
        key_cache,
        value_cache,
        page_table,
        lengths,
        mid_out,
        mid_lse,
        request_rows,
        query_start_loc,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        page_table.stride(0),
        page_table.stride(1),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        query_heads,
        kv_heads,
        head_dim,
        page_size,
        scale,
        k_scale,
        v_scale,
        splits,
        32,
        block_d,
        packed,
        num_warps=4,
    )
    _paged_decode_reduce_kernel[(batch_size, query_heads)](
        mid_out,
        mid_lse,
        output,
        request_rows,
        query_start_loc,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        output.stride(0),
        output.stride(1),
        head_dim,
        splits,
        block_d,
        packed,
        num_warps=4,
    )


def _validate_kv_layout(key_cache: Any, value_cache: Any, query_heads: int, head_dim: int) -> None:
    _, _, kv_heads, cache_head_dim = key_cache.shape
    if cache_head_dim != head_dim or value_cache.shape != key_cache.shape:
        raise ValueError("query and paged K/V dimensions do not match")
    if query_heads % kv_heads:
        raise ValueError("query_heads must be divisible by kv_heads")


def _validate_paged_prefill_inputs(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    old_lengths: Any,
    query_lengths: Any,
) -> None:
    if triton is None:
        raise RuntimeError("Triton is required for paged prefill attention")
    if query.device.type != "cuda":
        raise RuntimeError("Triton paged prefill requires CUDA tensors")
    if query.ndim != 4:
        raise ValueError("query must have shape [batch, heads, query, head_dim]")
    batch_size, query_heads, _, head_dim = query.shape
    _validate_kv_layout(key_cache, value_cache, query_heads, head_dim)
    if old_lengths.shape != (batch_size,) or query_lengths.shape != (batch_size,):
        raise ValueError("old_lengths and query_lengths must have shape [batch]")


def paged_prefill_attention(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    page_table: Any,
    old_lengths: Any,
    query_lengths: Any,
    scale: float,
    *,
    block_m: int = 16,
    block_n: int = 64,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Any:
    """Tiled causal attention directly over the paged KV cache.

    Each Triton program handles a tile of query positions and reuses its loaded
    K/V tiles across those queries. ``page_table`` is read directly; KV pages
    are never gathered into a dense sequence tensor.
    """
    _validate_paged_prefill_inputs(query, key_cache, value_cache, old_lengths, query_lengths)
    if block_m not in (16, 32) or block_n not in (64, 128):
        raise ValueError(
            "paged prefill tiles must use block_m in {16, 32} and block_n in {64, 128}"
        )

    output = query.new_empty(query.shape)
    _launch_paged_prefill(
        query,
        key_cache,
        value_cache,
        page_table,
        old_lengths,
        query_lengths,
        scale,
        output,
        block_m=block_m,
        block_n=block_n,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    return output


def paged_packed_attention(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    page_table: Any,
    old_lengths: Any,
    query_start_loc: Any,
    tiles: Any,
    scale: float,
    *,
    block_m: int,
    block_n: int,
    decode_rows: Any = None,
    lengths: Any = None,
    num_kv_splits: int | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Any:
    """Write disjoint prefill tiles and single-token rows into one packed output.

    The decode rows index requests in the page table. Their lengths include the
    current query token, and query_start_loc gives their packed output offsets.
    """
    output = query.new_empty(query.shape)
    if decode_rows is not None:
        if lengths is None:
            raise ValueError("packed decode rows require total KV lengths")
        _launch_paged_decode(
            query,
            key_cache,
            value_cache,
            page_table,
            lengths,
            scale,
            output,
            request_rows=decode_rows,
            query_start_loc=query_start_loc,
            num_kv_splits=num_kv_splits,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    if tiles is not None:
        _launch_paged_prefill(
            query,
            key_cache,
            value_cache,
            page_table,
            old_lengths,
            query_start_loc,
            scale,
            output,
            block_m=block_m,
            block_n=block_n,
            tiles=tiles,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    return output


def _launch_paged_prefill(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    page_table: Any,
    old_lengths: Any,
    query_metadata: Any,
    scale: float,
    output: Any,
    *,
    block_m: int,
    block_n: int,
    tiles: Any = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Launch with per-row lengths for padded input or token offsets for packed input."""
    _, page_size, kv_heads, _ = key_cache.shape
    packed = tiles is not None
    kv_fp8 = str(key_cache.dtype) == "torch.float8_e4m3fn"
    if packed:
        _, query_heads, head_dim = query.shape
        query_width = 0
        grid = (tiles.size(0), query_heads)
        query_strides = (0, query.stride(1), query.stride(0))
        output_strides = (0, output.stride(1), output.stride(0))
        block_d = max(16, triton.next_power_of_2(head_dim))
    else:
        batch_size, query_heads, query_width, head_dim = query.shape
        grid = (batch_size, query_heads, triton.cdiv(query_width, block_m))
        query_strides = query.stride()[:3]
        output_strides = output.stride()[:3]
        block_d = triton.next_power_of_2(head_dim)

    _paged_prefill_tiled_kernel[grid](
        query,
        key_cache,
        value_cache,
        page_table,
        old_lengths,
        query_metadata,
        tiles,
        output,
        *query_strides,
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        *page_table.stride()[:2],
        *output_strides,
        query_width,
        query_heads,
        kv_heads,
        head_dim,
        page_size,
        scale,
        k_scale,
        v_scale,
        block_m,
        block_n,
        block_d,
        packed,
        kv_fp8,
        num_warps=4,
        num_stages=2,
    )
