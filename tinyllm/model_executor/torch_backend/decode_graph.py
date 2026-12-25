"""Capture and replay native Qwen3 paged decode in batch-size buckets."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tinyllm.attention.triton_paged import choose_decode_num_kv_splits
from tinyllm.model_executor.torch_backend.paged_forward import decode_tokens, required_page_count
from tinyllm.model_executor.torch_backend.piecewise_graph import piecewise_bucket_sizes

if TYPE_CHECKING:
    from tinyllm.kv_cache import BlockTable
    from tinyllm.model_executor.torch_backend.backend import TorchCausalLMBackend
    from tinyllm.model_executor.torch_backend.input_batch import GPUInputBatch

logger = logging.getLogger(__name__)


@dataclass
class _CapturedBatch:
    graph: Any
    output: Any
    token_data: Any
    page_data: Any
    token_data_cpu: tuple[Any, Any]
    page_data_cpu: tuple[Any, Any]
    stage_slot: int = 0


class PagedDecodeGraph:
    """Keep graph inputs at stable addresses while batches and their pages change."""

    def __init__(self, backend: TorchCausalLMBackend, max_pages: int, max_batch_size: int) -> None:
        self.backend = backend
        self.max_pages = max_pages
        self.max_batch_size = max_batch_size
        self._captures: dict[int, _CapturedBatch] = {}
        self._disabled_sizes: set[int] = set()
        self._graph_pool: Any = None
        self.replays = 0

    @staticmethod
    def estimate_memory_bytes(
        config: Any,
        bytes_per_element: int,
        max_batch_size: int,
        max_pages: int,
    ) -> int:
        """Estimate GPU memory reserved by decode CUDA Graph buffers, shared pool, and metadata."""
        buckets = piecewise_bucket_sizes(max_batch_size)
        if not buckets:
            return 0

        num_layers = int(getattr(config, "num_hidden_layers", 1))
        hidden_size = int(getattr(config, "hidden_size", 1))
        intermediate_size = int(getattr(config, "intermediate_size", hidden_size * 4))
        num_heads = int(getattr(config, "num_attention_heads", 1))
        num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
        head_dim = int(getattr(config, "head_dim", hidden_size // max(1, num_heads)))
        vocab_size = int(getattr(config, "vocab_size", 0))
        qkv_dim = (num_heads + 2 * num_kv_heads) * head_dim

        io_bytes = sum(buckets) * (32 + (max_pages + 1) * 4)
        max_bucket = buckets[-1]
        num_splits = choose_decode_num_kv_splits(max_bucket, num_heads)
        split_kv_scratch = (
            max_bucket * num_heads * num_splits * (head_dim + 1) * 4 if num_splits > 1 else 0
        )
        pool_bytes = (
            max_bucket
            * bytes_per_element
            * (3 * intermediate_size + 2 * hidden_size + 2 * qkv_dim + vocab_size)
            + split_kv_scratch
        )
        graph_overhead_bytes = len(buckets) * num_layers * 128 * 1024
        return io_bytes + pool_bytes + graph_overhead_bytes

    def reset(self) -> None:
        """Discard captures before releasing the KV storage they refer to."""
        self._captures.clear()
        self._disabled_sizes.clear()
        self._graph_pool = None

    def _pack_inputs(
        self,
        batch_size: int,
        tokens: Sequence[int],
        tables: Sequence[BlockTable],
        positions: Sequence[int],
    ) -> tuple[list[list[int]], list[int]]:
        """Pack writable slots and page tables, masking any unused rows."""
        block_size = self.backend.kv_cache.block_size
        padding = batch_size - len(tokens)
        slots = [-1] * batch_size
        # Lengths occupy the first batch_size entries, followed by the page table.
        page_data = [0] * (batch_size * (self.max_pages + 1))
        for row, (table, position) in enumerate(zip(tables, positions)):
            page, offset = divmod(position, block_size)
            slots[row] = table.block_ids[page] * block_size + offset
            page_data[row] = table.token_count
            start = batch_size + row * self.max_pages
            page_data[start : start + table.num_blocks] = table.block_ids

        token_data = [list(tokens) + [0] * padding, list(positions) + [0] * padding, slots]
        return token_data, page_data

    def _stage_inputs(
        self,
        capture: _CapturedBatch,
        tokens: Sequence[int],
        tables: Sequence[BlockTable],
        positions: Sequence[int],
        *,
        input_batch: GPUInputBatch | None = None,
    ) -> None:
        """Upload this step's metadata into the buffers captured by the graph."""
        torch = self.backend.torch
        slot = capture.stage_slot
        token_cpu = capture.token_data_cpu[slot]
        page_cpu = capture.page_data_cpu[slot]
        batch_size = capture.token_data.size(1)
        active = len(tokens)

        if input_batch is not None:
            block_size = self.backend.kv_cache.block_size
            padding = batch_size - active
            slots = [-1] * batch_size
            for row, (table, position) in enumerate(zip(tables, positions)):
                page, offset = divmod(position, block_size)
                slots[row] = table.block_ids[page] * block_size + offset
            token_data = [list(tokens) + [0] * padding, list(positions) + [0] * padding, slots]
            token_cpu.copy_(torch.tensor(token_data, dtype=torch.int64))

            page_cpu[:batch_size].zero_()
            page_cpu[:active].copy_(
                torch.tensor([table.token_count for table in tables], dtype=torch.int32)
            )
            max_used = max(
                (input_batch.block_table.num_blocks_per_row[r] for r in range(active)), default=0
            )
            if max_used > 0:
                page_view = page_cpu[batch_size:].view(batch_size, self.max_pages)
                page_view[:active, :max_used].copy_(
                    input_batch.block_table.block_table.cpu[:active, :max_used]
                )
        else:
            token_data, page_data = self._pack_inputs(
                batch_size,
                tokens,
                tables,
                positions,
            )
            token_cpu.copy_(torch.tensor(token_data, dtype=torch.int64))
            page_cpu.copy_(torch.tensor(page_data, dtype=torch.int32))

        capture.token_data.copy_(token_cpu, non_blocking=True)
        capture.page_data.copy_(page_cpu, non_blocking=True)
        capture.stage_slot = slot ^ 1

    def _layer_pages(self, tables: Sequence[BlockTable]) -> tuple[tuple[Any, Any], ...]:
        """Commit backing memory for the step before launching any graph work."""
        store = self.backend.kv_cache
        required_blocks = required_page_count(tables)
        return tuple(
            store.layer_pages(layer, required_blocks=required_blocks)
            for layer in range(store.num_layers)
        )

    def _capture(self, batch_size: int, layers: tuple[tuple[Any, Any], ...]) -> _CapturedBatch:
        """Warm up with all rows masked, then capture using the same graph inputs."""
        backend = self.backend
        torch = backend.torch
        cuda = torch.cuda
        token_data = torch.zeros((3, batch_size), dtype=torch.int64, device=backend.device)
        ids, positions, slots = token_data.unbind(0)
        slots.fill_(-1)
        page_data = torch.zeros(
            batch_size * (self.max_pages + 1),
            dtype=torch.int32,
            device=backend.device,
        )

        current_stream = cuda.current_stream(backend.device)
        stream = cuda.Stream(device=backend.device)
        stream.wait_stream(current_stream)
        graph = cuda.CUDAGraph()
        if self._graph_pool is None:
            self._graph_pool = cuda.graph_pool_handle()

        backend._paged_context = {
            "mode": "packed_decode",
            "cache_slots": slots,
            "page_table": page_data[batch_size:].view(batch_size, self.max_pages),
            "lengths": page_data[:batch_size],
            "graph_layer_pages": layers,
        }
        try:
            with cuda.stream(stream):
                decode_tokens(backend, ids, positions)
                with cuda.graph(graph, pool=self._graph_pool, stream=stream):
                    output = decode_tokens(backend, ids, positions)
        finally:
            backend._paged_context = None
            current_stream.wait_stream(stream)

        return _CapturedBatch(
            graph=graph,
            output=output,
            token_data=token_data,
            page_data=page_data,
            token_data_cpu=(
                torch.zeros((3, batch_size), dtype=torch.int64, device="cpu", pin_memory=True),
                torch.zeros((3, batch_size), dtype=torch.int64, device="cpu", pin_memory=True),
            ),
            page_data_cpu=(
                torch.zeros(
                    batch_size * (self.max_pages + 1),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
                torch.zeros(
                    batch_size * (self.max_pages + 1),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                ),
            ),
        )

    def run_tensor(
        self,
        tokens: Sequence[int],
        tables: Sequence[BlockTable],
        positions: Sequence[int],
        *,
        patch_input_ids: Callable[[Any], None] | None = None,
        input_batch: GPUInputBatch | None = None,
    ) -> Any | None:
        """Replay the smallest suitable bucket and return sampled token IDs on GPU."""
        batch_size = len(tokens)
        if not 0 < batch_size <= self.max_batch_size:
            return None
        bucket = min(self.max_batch_size, 1 << (batch_size - 1).bit_length())
        if bucket in self._disabled_sizes or any(
            table.num_blocks > self.max_pages for table in tables
        ):
            return None

        layers = self._layer_pages(tables)
        capture = self._captures.get(bucket)
        if capture is None:
            try:
                capture = self._capture(bucket, layers)
            except self.backend.torch.OutOfMemoryError as exc:
                self._disabled_sizes.add(bucket)
                logger.warning(
                    "CUDA Graph batch size %d ran out of memory during capture: %s", bucket, exc
                )
                return None
            self._captures[bucket] = capture

        self._stage_inputs(capture, tokens, tables, positions, input_batch=input_batch)
        if patch_input_ids is not None:
            patch_input_ids(capture.token_data[0])
        capture.graph.replay()
        self.replays += 1

        # Clone out of the static graph output buffer so the next async replay on
        # the same bucket cannot overwrite sampled IDs before D2H / GPU scatter.
        return capture.output[:batch_size].clone()

    def run(
        self,
        tokens: Sequence[int],
        tables: Sequence[BlockTable],
        positions: Sequence[int],
    ) -> list[int] | None:
        """Replay the smallest suitable bucket against the batch's reserved KV pages."""
        output = self.run_tensor(tokens, tables, positions)
        if output is None:
            return None
        return output.tolist()
