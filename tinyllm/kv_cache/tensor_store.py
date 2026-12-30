"""Per-layer contiguous storage for GPU block-table KV attention."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from typing import Any

from tinyllm.kv_cache.block_manager import PagedKVCacheManager
from tinyllm.kv_cache.cuda_vmm import CudaVirtualBuffer, probe_cuda_vmm
from tinyllm.kv_cache.interfaces import BlockId, BlockTable

logger = logging.getLogger(__name__)


class PagedKVTensorStore:
    """Store each layer's keys and values in fixed-size physical blocks.

    Each layer's page pool is allocated lazily and kept contiguous so the Triton
    decode kernel can follow physical page IDs without gathering KV sequences.
    ``gather_layer`` remains for backends that require a conventional dense cache.
    """

    def __init__(
        self,
        *,
        torch: Any,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: Any,
        device: Any,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ) -> None:
        if k_scale <= 0.0 or v_scale <= 0.0:
            raise ValueError("KV cache scales must be positive")
        self.torch = torch
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.k_scale = float(k_scale)
        self.v_scale = float(v_scale)
        self.is_fp8 = str(dtype) == "torch.float8_e4m3fn"
        self._use_cuda_vmm = False
        if self.torch.device(device).type == "cuda":
            self._use_cuda_vmm, reason = probe_cuda_vmm(self.torch, device, dtype)
            if self._use_cuda_vmm:
                logger.info("KV storage backend: CUDA VMM (startup probe passed)")
            else:
                logger.warning(
                    "CUDA VMM probe failed (%s); falling back to ordinary torch.empty "
                    "KV storage",
                    reason,
                )
        else:
            logger.info("KV storage backend: ordinary torch.empty")

        # One contiguous page pool per layer is required by the GPU paged
        # attention kernel. CUDA VMM reserves stable virtual ranges and commits
        # physical memory only as block IDs are first touched.
        self._storage: list[tuple[Any, Any] | None] = [None] * num_layers
        self._vmm_storage: list[tuple[CudaVirtualBuffer, CudaVirtualBuffer] | None] = [
            None
        ] * num_layers
        self.manager = PagedKVCacheManager(num_blocks, block_size, copy_block=self._copy_block)

    def allocate(self, num_tokens: int) -> BlockTable:
        return self.manager.allocate(num_tokens)

    def append(self, table: BlockTable, num_tokens: int) -> BlockTable:
        return self.manager.append(table, num_tokens)

    def release(self, table: BlockTable) -> None:
        self.manager.release(table)

    def close(self) -> None:
        """Release physical cache storage while keeping the manager reusable."""
        if self.manager.used_blocks:
            raise RuntimeError("cannot close KV storage while block tables are still allocated")
        if self.torch.device(self.device).type == "cuda":
            self.torch.cuda.synchronize(self.device)

        self.manager.clear_cached_blocks()
        for buffer in self._vmm_buffers():
            buffer.close(synchronize=False)
        self._storage = [None] * self.num_layers
        self._vmm_storage = [None] * self.num_layers

    @property
    def materialized_blocks(self) -> int:
        """Number of physical pages currently held by active sequences."""
        return self.manager.used_blocks

    @property
    def committed_blocks(self) -> int:
        """Largest number of blocks backed by physical CUDA memory."""
        if not self._use_cuda_vmm:
            if all(storage is not None for storage in self._storage):
                return self.manager.num_blocks
            return 0
        return max((buffer.committed_blocks for buffer in self._vmm_buffers()), default=0)

    def _vmm_buffers(self) -> Iterator[CudaVirtualBuffer]:
        for pair in self._vmm_storage:
            if pair is not None:
                yield from pair

    @property
    def storage_backend(self) -> str:
        return "cuda_vmm" if self._use_cuda_vmm else "torch"

    def device_page_table(self, tables: list[BlockTable]) -> tuple[Any, Any]:
        """Pack request block tables and lengths into device tensors once per batch."""
        if not tables:
            raise ValueError("at least one block table is required")

        torch = self.torch
        max_pages = max(table.num_blocks for table in tables)
        page_table = torch.zeros((len(tables), max_pages), dtype=torch.int32, device=self.device)
        for row, table in enumerate(tables):
            if table.released:
                raise RuntimeError("cannot use a released KV block table")
            page_table[row, : table.num_blocks] = torch.tensor(
                table.block_ids, dtype=torch.int32, device=self.device
            )

        lengths = torch.tensor(
            [table.token_count for table in tables], dtype=torch.int32, device=self.device
        )
        return page_table, lengths

    def device_append_slots(
        self,
        tables: Sequence[BlockTable],
        old_lengths: Sequence[int],
        query_lengths: Sequence[int],
        *,
        packed: bool = False,
    ) -> Any:
        """Map query tokens to writable slots in packed or padded order."""
        if not tables or len(tables) != len(old_lengths) or len(tables) != len(query_lengths):
            raise ValueError("KV append metadata must match the batch size")

        width = 0 if packed else max(query_lengths)
        rows = []
        for table, start, length in zip(tables, old_lengths, query_lengths):
            if start < 0 or length < 0 or start + length > table.token_count:
                raise ValueError("K/V write is outside the table's valid token range")
            slots = []
            for block_id, offset, count in self._writable_spans(table, start, length):
                first_slot = block_id * self.block_size + offset
                slots.extend(range(first_slot, first_slot + count))
            if packed:
                rows.extend(slots)
            else:
                slots.extend([-1] * (width - length))
                rows.append(slots)

        return self.torch.tensor(rows, dtype=self.torch.int64, device=self.device)

    def write_layer(
        self, table: BlockTable, layer_idx: int, start: int, key: Any, value: Any
    ) -> None:
        """Write [tokens, kv_heads, head_dim] K/V tensors at a logical offset."""
        self._validate_layer(layer_idx)
        if start < 0 or start + key.shape[0] > table.token_count:
            raise ValueError("K/V write is outside the table's valid token range")
        if key.shape != value.shape or key.ndim != 3:
            raise ValueError("key and value must have matching [tokens, heads, head_dim] shapes")
        if key.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ValueError("K/V tensor dimensions do not match this cache's model layout")

        if self.is_fp8 and key.dtype != self.dtype:
            fp8_max = float(self.torch.finfo(self.dtype).max)
            key = (key.float() / self.k_scale).clamp(-fp8_max, fp8_max).to(self.dtype)
            value = (value.float() / self.v_scale).clamp(-fp8_max, fp8_max).to(self.dtype)

        cursor = 0
        for block_id, offset, count in self._writable_spans(table, start, key.shape[0]):
            key_cache, value_cache = self._ensure_layer(layer_idx, block_id + 1)
            source = slice(cursor, cursor + count)
            destination = slice(offset, offset + count)
            key_cache[block_id, destination].copy_(key[source])
            value_cache[block_id, destination].copy_(value[source])
            cursor += count

    def _writable_spans(
        self,
        table: BlockTable,
        start: int,
        length: int,
    ) -> Iterator[tuple[BlockId, int, int]]:
        """Yield the writable physical block, offset, and length of each span."""
        position, end = start, start + length
        while position < end:
            logical_block, offset = divmod(position, self.block_size)
            block_id = self.manager.ensure_writable(table, logical_block)
            count = min(end - position, self.block_size - offset)
            yield block_id, offset, count
            position += count

    def gather_layer(self, table: BlockTable, layer_idx: int) -> tuple[Any, Any]:
        """Gather one table into HF layout [1, heads, tokens, head_dim]."""
        self._validate_layer(layer_idx)
        if table.token_count == 0:
            shape = (1, self.num_kv_heads, 0, self.head_dim)
            empty = self.torch.empty(shape, dtype=self.dtype, device=self.device)
            return empty, empty

        key_parts, value_parts = [], []
        remaining = table.token_count
        for block_id in table.block_ids:
            count = min(remaining, self.block_size)
            if count <= 0:
                break
            key_cache, value_cache = self._ensure_layer(layer_idx, block_id + 1)
            key_block, value_block = key_cache[block_id], value_cache[block_id]
            key_parts.append(key_block[:count])
            value_parts.append(value_block[:count])
            remaining -= count

        if remaining:
            raise RuntimeError("block table is shorter than its valid token count")

        key = self.torch.cat(key_parts, dim=0).permute(1, 0, 2).unsqueeze(0).contiguous()
        value = self.torch.cat(value_parts, dim=0).permute(1, 0, 2).unsqueeze(0).contiguous()
        return key, value

    def layer_pages(self, layer_idx: int, *, required_blocks: int) -> tuple[Any, Any]:
        """Return key and value pages with storage committed through the requested block count."""
        self._validate_layer(layer_idx)
        return self._ensure_layer(layer_idx, required_blocks)

    def _ensure_layer(self, layer_idx: int, required_blocks: int = 0) -> tuple[Any, Any]:
        storage = self._storage[layer_idx]
        if storage is None:
            # Paged forward can allocate storage inside inference mode; dense writes reuse it.
            with self.torch.inference_mode(False):
                shape = (self.manager.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)
                if self._use_cuda_vmm:
                    storage = self._allocate_vmm_layer(layer_idx, shape)
                else:
                    storage = (
                        self.torch.empty(shape, dtype=self.dtype, device=self.device),
                        self.torch.empty(shape, dtype=self.dtype, device=self.device),
                    )
            self._storage[layer_idx] = storage

        if required_blocks:
            vmm_pair = self._vmm_storage[layer_idx]
            if vmm_pair is not None:
                for buffer in vmm_pair:
                    buffer.commit_blocks(required_blocks)

        return storage

    def _allocate_vmm_layer(self, layer_idx: int, shape: tuple[int, ...]) -> tuple[Any, Any]:
        with ExitStack() as cleanup:
            key_buffer = CudaVirtualBuffer(
                torch=self.torch,
                shape=shape,
                dtype=self.dtype,
                device=self.device,
            )
            cleanup.callback(key_buffer.close)
            value_buffer = CudaVirtualBuffer(
                torch=self.torch,
                shape=shape,
                dtype=self.dtype,
                device=self.device,
            )
            cleanup.callback(value_buffer.close)
            storage = (key_buffer.as_torch_tensor(), value_buffer.as_torch_tensor())
            cleanup.pop_all()
        self._vmm_storage[layer_idx] = (key_buffer, value_buffer)
        return storage

    def _copy_block(self, source: BlockId, destination: BlockId, valid_tokens: int) -> None:
        required_blocks = max(source, destination) + 1
        for layer_idx in range(self.num_layers):
            key_cache, value_cache = self._ensure_layer(layer_idx, required_blocks)
            key_cache[destination, :valid_tokens].copy_(key_cache[source, :valid_tokens])
            value_cache[destination, :valid_tokens].copy_(value_cache[source, :valid_tokens])

    def _validate_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise IndexError("layer_idx is outside the model's KV cache")
