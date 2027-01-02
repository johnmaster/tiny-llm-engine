"""Persistent pinned CPU/GPU input batch buffers modeled after vLLM v1."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from tinyllm.model_executor.interfaces import ScheduledRequestInput


class CpuGpuBuffer:
    """Paired pinned-CPU and device buffer with double-buffered async H2D staging.

    When async scheduling keeps up to 2 batches in flight on CUDA, ping-ponging
    between two pinned host buffers guarantees step ``t + 1`` never overwrites
    host memory while step ``t``'s non-blocking H2D DMA is still reading it.
    """

    def __init__(
        self,
        torch: Any,
        shape: tuple[int, ...],
        *,
        dtype: Any,
        device: Any,
        double_buffer: bool = True,
    ) -> None:
        self.torch = torch
        self.device = device
        self.dtype = dtype
        self.pin_memory = torch.device(device).type == "cuda"
        self._double_buffer = double_buffer and self.pin_memory
        self._slot = 0

        if self._double_buffer:
            self._cpu_buffers = (
                torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=True),
                torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=True),
            )
            self.cpu = self._cpu_buffers[0]
        else:
            self.cpu = torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=self.pin_memory)
            self._cpu_buffers = (self.cpu,)

        self.gpu = torch.zeros(shape, dtype=dtype, device=device)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.gpu.shape)

    def _advance_slot(self) -> None:
        if self._double_buffer:
            self._slot ^= 1
            self.cpu = self._cpu_buffers[self._slot]

    def copy_to_gpu(self, n: int | None = None) -> Any:
        src = self.cpu
        if n is None:
            self.gpu.copy_(src, non_blocking=self.pin_memory)
            self._advance_slot()
            return self.gpu
        if n == 0:
            return self.gpu[:0]
        self.gpu[:n].copy_(src[:n], non_blocking=self.pin_memory)
        self._advance_slot()
        return self.gpu[:n]

    def copy_2d_to_gpu(self, num_rows: int, num_cols: int) -> Any:
        if num_rows == 0 or num_cols == 0:
            return self.gpu[:num_rows, :num_cols]

        src = self.cpu[:num_rows, :num_cols]
        if self._double_buffer:
            # Keep incremental state in buffer 0 while staging async DMA through
            # alternating pinned slices so next-step mutations cannot race DMA.
            stage = self._cpu_buffers[self._slot][:num_rows, :num_cols]
            if self._slot != 0:
                stage.copy_(src)
            self.gpu[:num_rows, :num_cols].copy_(stage, non_blocking=True)
            self._slot ^= 1
            return self.gpu[:num_rows, :num_cols]

        self.gpu[:num_rows, :num_cols].copy_(src, non_blocking=self.pin_memory)
        return self.gpu[:num_rows, :num_cols]


class PersistentBlockTable:
    """Incremental per-request page table and flat slot-mapping buffer (vLLM style)."""

    def __init__(
        self,
        torch: Any,
        *,
        block_size: int,
        max_num_seqs: int,
        max_blocks_per_req: int,
        max_num_batched_tokens: int,
        device: Any,
    ) -> None:
        self.torch = torch
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_blocks_per_req = max(1, max_blocks_per_req)
        self.device = device
        self.block_table = CpuGpuBuffer(
            torch,
            (max_num_seqs, self.max_blocks_per_req),
            dtype=torch.int32,
            device=device,
            double_buffer=False,
        )
        self._block_table_stage = (
            (
                torch.zeros(
                    (max_num_seqs, self.max_blocks_per_req),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
                torch.zeros(
                    (max_num_seqs, self.max_blocks_per_req),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
            )
            if self.block_table.pin_memory
            else None
        )
        self._block_table_stage_slot = 0
        self.slot_mapping = CpuGpuBuffer(
            torch,
            (max(1, max_num_batched_tokens),),
            dtype=torch.int64,
            device=device,
        )
        self.num_blocks_per_row: list[int] = [0] * max_num_seqs
        self.row_blocks: list[list[int]] = [[] for _ in range(max_num_seqs)]

    def _ensure_token_capacity(self, total_tokens: int) -> None:
        if total_tokens <= self.slot_mapping.shape[0]:
            return
        new_cap = max(total_tokens, self.slot_mapping.shape[0] * 2)
        self.slot_mapping = CpuGpuBuffer(
            self.torch, (new_cap,), dtype=self.torch.int64, device=self.device
        )

    def _ensure_page_capacity(self, num_pages: int) -> None:
        if num_pages <= self.max_blocks_per_req:
            return

        new_pages = max(num_pages, self.max_blocks_per_req * 2)
        old_buf = self.block_table
        new_buf = CpuGpuBuffer(
            self.torch,
            (self.max_num_seqs, new_pages),
            dtype=self.torch.int32,
            device=self.device,
            double_buffer=False,
        )
        new_buf.cpu[:, : self.max_blocks_per_req].copy_(old_buf.cpu)
        self.block_table = new_buf

        if self._block_table_stage is not None:
            self._block_table_stage = (
                self.torch.zeros(
                    (self.max_num_seqs, new_pages),
                    dtype=self.torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
                self.torch.zeros(
                    (self.max_num_seqs, new_pages),
                    dtype=self.torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
            )

        self.max_blocks_per_req = new_pages

    def add_row(self, block_ids: Sequence[int], row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0
        self.row_blocks[row_idx] = []
        self.append_row(block_ids, row_idx)

    def append_row(self, new_block_ids: Sequence[int], row_idx: int) -> None:
        if not new_block_ids:
            return
        start = self.num_blocks_per_row[row_idx]
        end = start + len(new_block_ids)
        self._ensure_page_capacity(end)
        self.row_blocks[row_idx].extend(int(b) for b in new_block_ids)
        self.num_blocks_per_row[row_idx] = end
        self.block_table.cpu[row_idx, start:end] = self.torch.tensor(
            new_block_ids, dtype=self.torch.int32
        )

    def clear_row(self, row_idx: int) -> None:
        count = self.num_blocks_per_row[row_idx]
        if count > 0:
            self.block_table.cpu[row_idx, :count].zero_()
        self.num_blocks_per_row[row_idx] = 0
        self.row_blocks[row_idx].clear()

    def move_row(self, src: int, tgt: int) -> None:
        if src == tgt:
            return
        count = self.num_blocks_per_row[src]
        if count > 0:
            self.block_table.cpu[tgt, :count].copy_(self.block_table.cpu[src, :count])
            self.block_table.cpu[src, :count].zero_()
        self.num_blocks_per_row[tgt] = count
        self.num_blocks_per_row[src] = 0
        self.row_blocks[tgt] = self.row_blocks[src]
        self.row_blocks[src] = []

    def swap_row(self, idx_a: int, idx_b: int) -> None:
        if idx_a == idx_b:
            return
        width = max(self.num_blocks_per_row[idx_a], self.num_blocks_per_row[idx_b])
        if width > 0:
            tmp = self.block_table.cpu[idx_a, :width].clone()
            self.block_table.cpu[idx_a, :width].copy_(self.block_table.cpu[idx_b, :width])
            self.block_table.cpu[idx_b, :width].copy_(tmp)
        self.num_blocks_per_row[idx_a], self.num_blocks_per_row[idx_b] = (
            self.num_blocks_per_row[idx_b],
            self.num_blocks_per_row[idx_a],
        )
        self.row_blocks[idx_a], self.row_blocks[idx_b] = (
            self.row_blocks[idx_b],
            self.row_blocks[idx_a],
        )

    def commit_block_table(self, num_reqs: int) -> Any:
        max_pages = max((self.num_blocks_per_row[i] for i in range(num_reqs)), default=1)
        cols = max(1, max_pages)
        if self._block_table_stage is not None and num_reqs > 0:
            stage = self._block_table_stage[self._block_table_stage_slot][:num_reqs, :cols]
            stage.copy_(self.block_table.cpu[:num_reqs, :cols])
            self.block_table.gpu[:num_reqs, :cols].copy_(stage, non_blocking=True)
            self._block_table_stage_slot ^= 1
            return self.block_table.gpu[:num_reqs, :cols]
        return self.block_table.copy_2d_to_gpu(num_reqs, cols)

    def commit_slot_mapping(
        self,
        num_reqs: int,
        old_lengths: Sequence[int],
        query_lengths: Sequence[int],
    ) -> Any:
        total_tokens = sum(query_lengths)
        self._ensure_token_capacity(total_tokens)
        block_size = self.block_size
        slots: list[int] = []

        for row_idx in range(num_reqs):
            blocks = self.row_blocks[row_idx]
            pos = old_lengths[row_idx]
            end = pos + query_lengths[row_idx]
            while pos < end:
                logical_block, offset = divmod(pos, block_size)
                span = min(end - pos, block_size - offset)
                first_slot = blocks[logical_block] * block_size + offset
                slots.extend(range(first_slot, first_slot + span))
                pos += span

        self.slot_mapping.cpu[:total_tokens] = self.torch.tensor(slots, dtype=self.torch.int64)
        return self.slot_mapping.copy_to_gpu(total_tokens)

    def reset(self) -> None:
        self.block_table.cpu.zero_()
        self.num_blocks_per_row = [0] * self.max_num_seqs
        self.row_blocks = [[] for _ in range(self.max_num_seqs)]


class GPUInputBatch:
    """Persistent GPU batch state with incremental updates and pinned H2D staging."""

    def __init__(
        self,
        torch: Any,
        *,
        max_num_seqs: int,
        max_blocks_per_req: int,
        max_num_batched_tokens: int,
        block_size: int,
        device: Any,
        paged_prefill_block_m: int = 16,
    ) -> None:
        self.torch = torch
        self.max_num_seqs = max(1, max_num_seqs)
        self.max_num_batched_tokens = max(1, max_num_batched_tokens)
        self.block_size = block_size
        self.device = device
        self.paged_prefill_block_m = max(1, paged_prefill_block_m)

        self._req_ids: list[str | None] = []
        self.req_id_to_index: dict[str, int] = {}

        self.block_table = PersistentBlockTable(
            torch,
            block_size=block_size,
            max_num_seqs=self.max_num_seqs,
            max_blocks_per_req=max_blocks_per_req,
            max_num_batched_tokens=self.max_num_batched_tokens,
            device=device,
        )
        self.input_ids = CpuGpuBuffer(
            torch, (self.max_num_batched_tokens,), dtype=torch.int64, device=device
        )
        self.position_ids = CpuGpuBuffer(
            torch, (self.max_num_batched_tokens,), dtype=torch.int64, device=device
        )
        self.logits_indices = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int64, device=device
        )
        self.seq_lens = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int32, device=device
        )
        self.old_lengths = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int32, device=device
        )
        self.query_start_loc = CpuGpuBuffer(
            torch, (self.max_num_seqs + 1,), dtype=torch.int32, device=device
        )
        self.decode_rows = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int32, device=device
        )
        # Pre-allocate enough rows for Triton prefill tiles (each tile covers up to
        # `block_m` tokens of a single request):
        # - `(max_num_batched_tokens + block_m - 1) // block_m`: ceil(total_tokens / block_m)
        # - `+ max_num_seqs`: each request can leave at most 1 extra partial tail tile
        #   because tokens from different requests cannot share a tile.
        block_m = self.paged_prefill_block_m
        initial_tiles = max(
            1,
            (self.max_num_batched_tokens + block_m - 1) // block_m + self.max_num_seqs,
        )
        # Each row stores a (row_idx, query_start) pair consumed by the Triton prefill kernel:
        # col 0 = request index in the current batch, col 1 = starting query token offset.
        self.tiles = CpuGpuBuffer(
            torch, (initial_tiles, 2), dtype=torch.int32, device=device
        )
        self.placeholder_dst_indices = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int64, device=device
        )
        self.placeholder_src_indices = CpuGpuBuffer(
            torch, (self.max_num_seqs,), dtype=torch.int64, device=device
        )

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    @property
    def req_ids(self) -> list[str]:
        return [req_id for req_id in self._req_ids if req_id is not None]

    def _ensure_token_capacity(self, total_tokens: int) -> None:
        if total_tokens <= self.input_ids.shape[0]:
            return
        new_cap = max(total_tokens, self.input_ids.shape[0] * 2)
        self.input_ids = CpuGpuBuffer(
            self.torch, (new_cap,), dtype=self.torch.int64, device=self.device
        )
        self.position_ids = CpuGpuBuffer(
            self.torch, (new_cap,), dtype=self.torch.int64, device=self.device
        )
        self.max_num_batched_tokens = new_cap

    def _ensure_tile_capacity(self, num_tiles: int) -> None:
        if num_tiles <= self.tiles.shape[0]:
            return
        new_cap = max(num_tiles, self.tiles.shape[0] * 2)
        self.tiles = CpuGpuBuffer(
            self.torch, (new_cap, 2), dtype=self.torch.int32, device=self.device
        )

    def _ensure_placeholder_capacity(self, num_indices: int) -> None:
        if num_indices <= self.placeholder_dst_indices.shape[0]:
            return
        new_cap = max(num_indices, self.placeholder_dst_indices.shape[0] * 2)
        self.placeholder_dst_indices = CpuGpuBuffer(
            self.torch, (new_cap,), dtype=self.torch.int64, device=self.device
        )
        self.placeholder_src_indices = CpuGpuBuffer(
            self.torch, (new_cap,), dtype=self.torch.int64, device=self.device
        )

    def stage_placeholder_indices(
        self,
        dst_positions: Sequence[int],
        src_indices: Sequence[int],
    ) -> tuple[Any, Any]:
        """Stage placeholder scatter index tensors via pre-allocated pinned buffers."""
        count = len(dst_positions)
        self._ensure_placeholder_capacity(count)
        self.placeholder_dst_indices.cpu[:count] = self.torch.tensor(
            dst_positions, dtype=self.torch.int64
        )
        self.placeholder_src_indices.cpu[:count] = self.torch.tensor(
            src_indices, dtype=self.torch.int64
        )
        return (
            self.placeholder_dst_indices.copy_to_gpu(count),
            self.placeholder_src_indices.copy_to_gpu(count),
        )

    def add_request(self, req_id: str, block_ids: Sequence[int]) -> int:
        # Reuse the smallest empty slot if present, otherwise append.
        idx = next((i for i, existing in enumerate(self._req_ids) if existing is None), None)
        if idx is None:
            if len(self._req_ids) >= self.max_num_seqs:
                raise RuntimeError("persistent GPUInputBatch exceeded max_num_seqs capacity")
            idx = len(self._req_ids)
            self._req_ids.append(req_id)
        else:
            self._req_ids[idx] = req_id
        self.req_id_to_index[req_id] = idx
        self.block_table.add_row(block_ids, idx)
        return idx

    def remove_request(self, req_id: str) -> int | None:
        idx = self.req_id_to_index.pop(req_id, None)
        if idx is None:
            return None
        self._req_ids[idx] = None
        self.block_table.clear_row(idx)
        return idx

    def condense(self) -> None:
        """Pack active requests densely into slots ``0..num_reqs-1``."""
        empty_indices = [i for i, req_id in enumerate(self._req_ids) if req_id is None]
        if not empty_indices:
            return

        empty_ptr = 0
        last_idx = len(self._req_ids) - 1
        while empty_ptr < len(empty_indices):
            tgt = empty_indices[empty_ptr]
            while last_idx > tgt and self._req_ids[last_idx] is None:
                last_idx -= 1
            if last_idx <= tgt:
                break
            req_id = self._req_ids[last_idx]
            assert req_id is not None
            self._req_ids[tgt] = req_id
            self._req_ids[last_idx] = None
            self.req_id_to_index[req_id] = tgt
            self.block_table.move_row(last_idx, tgt)
            empty_ptr += 1
            last_idx -= 1

        while self._req_ids and self._req_ids[-1] is None:
            self._req_ids.pop()

    def swap_states(self, idx_a: int, idx_b: int) -> None:
        if idx_a == idx_b:
            return
        req_a, req_b = self._req_ids[idx_a], self._req_ids[idx_b]
        self._req_ids[idx_a], self._req_ids[idx_b] = req_b, req_a
        if req_a is not None:
            self.req_id_to_index[req_a] = idx_b
        if req_b is not None:
            self.req_id_to_index[req_b] = idx_a
        self.block_table.swap_row(idx_a, idx_b)

    def clear_finished(self, finished_req_ids: Iterable[str]) -> None:
        removed = False
        for req_id in finished_req_ids:
            if self.remove_request(req_id) is not None:
                removed = True
        if removed:
            self.condense()

    def update_states(
        self,
        rows: Sequence[ScheduledRequestInput],
        finished_req_ids: Iterable[str] = (),
    ) -> None:
        """Apply finished removals, incremental block appends, and align rows to ``0..B-1``."""
        self.clear_finished(finished_req_ids)

        for target_idx, row in enumerate(rows):
            req_id = row.request_id
            if not req_id:
                raise ValueError("persistent GPUInputBatch requires non-empty ScheduledRequestInput.request_id")
            if row.block_table is None:
                raise ValueError("persistent GPUInputBatch requires ScheduledRequestInput.block_table")

            if req_id not in self.req_id_to_index:
                cur_idx = self.add_request(req_id, row.block_table.block_ids)
            else:
                cur_idx = self.req_id_to_index[req_id]
                cur_count = self.block_table.num_blocks_per_row[cur_idx]
                if (
                    row.resumed_from_preemption
                    or row.old_token_count == 0
                    or cur_count + len(row.new_block_ids) != row.block_table.num_blocks
                ):
                    self.block_table.add_row(row.block_table.block_ids, cur_idx)
                elif row.new_block_ids:
                    self.block_table.append_row(row.new_block_ids, cur_idx)

            if cur_idx != target_idx:
                self.swap_states(target_idx, cur_idx)

    def _snapshot_state(self) -> tuple[list[str | None], list[list[int]]]:
        active_slots = len(self._req_ids)
        return (
            list(self._req_ids),
            [list(self.block_table.row_blocks[i]) for i in range(active_slots)],
        )

    def _restore_state(self, snapshot: tuple[list[str | None], list[list[int]]]) -> None:
        saved_req_ids, saved_row_blocks = snapshot
        self._req_ids = list(saved_req_ids)
        self.req_id_to_index = {
            req_id: idx for idx, req_id in enumerate(saved_req_ids) if req_id is not None
        }
        self.block_table.reset()
        for idx, blocks in enumerate(saved_row_blocks):
            if blocks:
                self.block_table.add_row(blocks, idx)

    @contextmanager
    def transaction(
        self,
        rows: Sequence[ScheduledRequestInput],
        finished_req_ids: Iterable[str] = (),
    ) -> Iterator[None]:
        """Atomically update persistent batch state, rolling back on any failure."""
        snapshot = self._snapshot_state()
        try:
            self.update_states(rows, finished_req_ids)
            yield
        except BaseException:
            self._restore_state(snapshot)
            raise

    def stage_packed_inputs(
        self,
        *,
        num_reqs: int,
        flat_tokens: Sequence[int],
        positions: Sequence[int],
        old_lengths: Sequence[int],
        query_lengths: Sequence[int],
        query_start_loc: Sequence[int],
        seq_lengths: Sequence[int],
        sampled_positions: Sequence[int],
        decode_rows: Sequence[int] | None,
        tiles: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Stage all packed-batch metadata into pinned CPU buffers and copy non-blocking to GPU."""
        total_tokens = len(flat_tokens)
        self._ensure_token_capacity(total_tokens)
        torch = self.torch

        self.input_ids.cpu[:total_tokens] = torch.tensor(flat_tokens, dtype=torch.int64)
        self.position_ids.cpu[:total_tokens] = torch.tensor(positions, dtype=torch.int64)
        self.seq_lens.cpu[:num_reqs] = torch.tensor(seq_lengths, dtype=torch.int32)
        self.old_lengths.cpu[:num_reqs] = torch.tensor(old_lengths, dtype=torch.int32)
        self.query_start_loc.cpu[: num_reqs + 1] = torch.tensor(
            query_start_loc, dtype=torch.int32
        )
        num_sampled = len(sampled_positions)
        if num_sampled:
            self.logits_indices.cpu[:num_sampled] = torch.tensor(
                sampled_positions, dtype=torch.int64
            )

        decode_rows_gpu = None
        if decode_rows:
            num_dec = len(decode_rows)
            self.decode_rows.cpu[:num_dec] = torch.tensor(decode_rows, dtype=torch.int32)
            decode_rows_gpu = self.decode_rows.copy_to_gpu(num_dec)

        tiles_gpu = None
        if tiles:
            num_tiles = len(tiles)
            self._ensure_tile_capacity(num_tiles)
            self.tiles.cpu[:num_tiles, :2] = torch.tensor(
                [list(pair) for pair in tiles], dtype=torch.int32
            )
            tiles_gpu = self.tiles.copy_to_gpu(num_tiles)

        return {
            "input_ids": self.input_ids.copy_to_gpu(total_tokens),
            "position_ids": self.position_ids.copy_to_gpu(total_tokens),
            "logits_indices": self.logits_indices.copy_to_gpu(num_sampled),
            "page_table": self.block_table.commit_block_table(num_reqs),
            "lengths": self.seq_lens.copy_to_gpu(num_reqs),
            "old_lengths_tensor": self.old_lengths.copy_to_gpu(num_reqs),
            "query_start_loc_tensor": self.query_start_loc.copy_to_gpu(num_reqs + 1),
            "cache_slots": self.block_table.commit_slot_mapping(
                num_reqs, old_lengths, query_lengths
            ),
            "decode_rows": decode_rows_gpu,
            "tiles": tiles_gpu,
        }

    def stage_decode_inputs(
        self,
        *,
        tokens: Sequence[int],
        old_lengths: Sequence[int],
        seq_lengths: Sequence[int],
    ) -> dict[str, Any]:
        """Stage eager paged-decode metadata into pinned buffers and copy non-blocking to GPU."""
        num_reqs = len(tokens)
        self._ensure_token_capacity(num_reqs)
        torch = self.torch

        self.input_ids.cpu[:num_reqs] = torch.tensor(tokens, dtype=torch.int64)
        self.position_ids.cpu[:num_reqs] = torch.tensor(old_lengths, dtype=torch.int64)
        self.seq_lens.cpu[:num_reqs] = torch.tensor(seq_lengths, dtype=torch.int32)

        return {
            "input_ids": self.input_ids.copy_to_gpu(num_reqs),
            "position_ids": self.position_ids.copy_to_gpu(num_reqs),
            "page_table": self.block_table.commit_block_table(num_reqs),
            "lengths": self.seq_lens.copy_to_gpu(num_reqs),
            "cache_slots": self.block_table.commit_slot_mapping(
                num_reqs, old_lengths, [1] * num_reqs
            ),
        }

    def reset(self) -> None:
        self._req_ids.clear()
        self.req_id_to_index.clear()
        self.block_table.reset()
