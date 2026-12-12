"""Reference-counted fixed-size KV block allocator.

This module owns block IDs and request block tables. The model executor owns
the actual per-layer K/V tensors and supplies a callback when a shared block
must be copied before writing (copy-on-write).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from threading import RLock

from .interfaces import BlockId, BlockTable, CopyBlock


class KVCacheOutOfBlocks(RuntimeError):
    """Raised when the configured physical block pool is exhausted."""


class KVBatchCapacityError(KVCacheOutOfBlocks):
    """A batch could not reserve its pages and left its input tables intact."""

    def __init__(self, message: str, *, required_blocks: int | None = None) -> None:
        super().__init__(message)
        self.required_blocks = required_blocks


@dataclass
class _AppendReservation:
    original: BlockTable | None
    working: BlockTable
    extra_blocks: int
    shared_tail: tuple[BlockId, int] | None


class PagedKVCacheManager:
    """Manage fixed-size physical pages and per-sequence block tables.

    Args:
        num_blocks: Total physical blocks available to this manager.
        block_size: Number of token positions in each physical block.

    ``append(table, n)`` appends ``n`` logical tokens and reserves enough
    physical blocks. Before modifying a shared partial block, it uses the
    configured copy callback to detach that block. The callback receives
    ``(source_block, destination_block, valid_tokens_in_source)`` and must copy
    the K/V data for every model layer.
    """

    def __init__(
        self, num_blocks: int, block_size: int, *, copy_block: CopyBlock | None = None
    ) -> None:
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._copy_block = copy_block
        self._owner = object()
        # Keep never-used pages separate so recently released pages are reused
        # first. This lets the extensible KV backing track peak live demand
        # instead of growing through the entire pool across short requests.
        self._free: deque[BlockId] = deque(range(num_blocks))
        self._recycled: list[BlockId] = []
        self._cached_free: OrderedDict[BlockId, None] = OrderedDict()
        self._block_hashes: dict[BlockId, bytes] = {}
        self._cached_by_hash: dict[bytes, dict[BlockId, None]] = {}
        self._ref_counts = [0] * num_blocks
        self._lock = RLock()

    @property
    def free_blocks(self) -> int:
        with self._lock:
            return len(self._free) + len(self._recycled) + len(self._cached_free)

    @property
    def free_or_cached_blocks(self) -> int:
        """Count allocatable pages and held pages that could serve prefix hits."""
        with self._lock:
            return len(self._free) + len(self._recycled) + len(self._block_hashes)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - self.free_blocks

    def ref_count(self, block_id: BlockId) -> int:
        self._validate_block_id(block_id)
        with self._lock:
            return self._ref_counts[block_id]

    @property
    def cached_blocks(self) -> int:
        with self._lock:
            return len(self._block_hashes)

    def cache_full_blocks(
        self,
        hashes: Iterable[bytes],
        table: BlockTable,
        limit: int,
    ) -> None:
        """Index complete pages without acquiring a request reference."""
        with self._lock:
            self._validate_table(table)
            full_blocks = min(table.token_count // self.block_size, limit)
            entries = list(zip(islice(hashes, full_blocks), table.block_ids))
            # Give newly indexed suffixes lower priority if the metadata cap
            # later has to drop associations for pages still held by requests.
            for digest, block_id in reversed(entries):
                if self._block_hashes.get(block_id) == digest:
                    continue
                if block_id in self._block_hashes:
                    self._forget_cached_block(block_id)
                self._block_hashes[block_id] = digest
                self._cached_by_hash.setdefault(digest, {})[block_id] = None

            while len(self._block_hashes) > limit and self._cached_free:
                self._forget_cached_block(next(iter(self._cached_free)))
            if len(self._block_hashes) > limit:
                current = {block_id for _, block_id in entries}
                excess = len(self._block_hashes) - limit
                older = (block_id for block_id in self._block_hashes if block_id not in current)
                for block_id in list(islice(older, excess)):
                    self._forget_cached_block(block_id)

    def lookup_cached_prefix(self, hashes: Iterable[bytes]) -> list[tuple[bytes, BlockId]]:
        with self._lock:
            entries = []
            for digest in hashes:
                blocks = self._cached_by_hash.get(digest)
                if blocks is None:
                    break
                entries.append((digest, next(iter(blocks))))
            return entries

    def retain_cached_prefix(
        self,
        entries: Iterable[tuple[bytes, BlockId]],
        *,
        required_free_blocks: int,
    ) -> BlockTable | None:
        """Claim a nonempty preview if it is valid and leaves the requested space."""
        with self._lock:
            block_ids = []
            for digest, block_id in entries:
                if self._block_hashes.get(block_id) != digest:
                    return None
                block_ids.append(block_id)
            if not block_ids:
                return None
            if len(set(block_ids)) != len(block_ids):
                raise ValueError("a physical block cannot appear twice in one block table")
            free_hits = sum(self._ref_counts[block_id] == 0 for block_id in block_ids)
            if required_free_blocks + free_hits > self.free_blocks:
                return None
            for block_id in block_ids:
                if self._ref_counts[block_id] == 0:
                    del self._cached_free[block_id]
                self._ref_counts[block_id] += 1
            return BlockTable(block_ids, len(block_ids) * self.block_size, self._owner)

    def clear_cached_blocks(self) -> None:
        """Invalidate every cached page, preserving references held by requests."""
        with self._lock:
            self._recycled.extend(self._cached_free)
            self._cached_free.clear()
            self._block_hashes.clear()
            self._cached_by_hash.clear()

    def _forget_cached_block(self, block_id: BlockId) -> None:
        digest = self._block_hashes.pop(block_id)
        blocks = self._cached_by_hash[digest]
        del blocks[block_id]
        if not blocks:
            del self._cached_by_hash[digest]
        if block_id in self._cached_free:
            del self._cached_free[block_id]
            self._recycled.append(block_id)

    def allocate(self, num_tokens: int) -> BlockTable:
        """Allocate enough blocks for a sequence with ``num_tokens`` tokens."""
        if num_tokens < 0:
            raise ValueError("num_tokens cannot be negative")
        count = self._blocks_for(num_tokens)
        with self._lock:
            ids = self._take_blocks(count)
            return BlockTable(ids, num_tokens, self._owner)

    def append(self, table: BlockTable, num_tokens: int) -> BlockTable:
        """Append a token count to a table and reserve capacity for the result."""
        if num_tokens < 0:
            raise ValueError("num_tokens cannot be negative")
        with self._lock:
            self._validate_table(table)
            if num_tokens == 0:
                return table

            new_count = table.token_count + num_tokens
            extra, shared_tail = self._append_requirements(table, num_tokens)
            reserved = self._take_blocks(extra) if extra else []
            try:
                if shared_tail is not None:
                    _, valid_tokens = shared_tail
                    self._copy_on_write(table, table.num_blocks - 1, valid_tokens)
            except Exception:
                self._return_unpublished(reserved)
                raise
            table.block_ids.extend(reserved)
            table.token_count = new_count
            return table

    def allocate_slots(
        self,
        table: BlockTable | None,
        num_new_tokens: int,
    ) -> tuple[BlockTable, list[BlockId], bool]:
        """Allocate KV blocks for ``num_new_tokens`` directly from the scheduler.

        Returns ``(block_table, appended_block_ids, cow_copied)``. When ``table``
        is ``None``, creates a new ``BlockTable`` and returns all its block IDs as
        ``appended_block_ids``. Mutates an existing ``table`` in place.
        """
        if num_new_tokens <= 0:
            raise ValueError("num_new_tokens must be positive")
        with self._lock:
            if table is not None:
                self._validate_table(table)
            extra, shared_tail = self._append_requirements(table, num_new_tokens)
            need = extra + int(shared_tail is not None)
            reserved = self._take_blocks(need) if need else []
            cow_copied = False
            try:
                available = iter(reserved)
                new_tail: BlockId | None = None
                if shared_tail is not None:
                    source, valid_tokens = shared_tail
                    if self._copy_block is None:
                        raise RuntimeError("copy-on-write needs a copy_block callback")
                    new_tail = next(available)
                    self._copy_block(source, new_tail, valid_tokens)
                    cow_copied = True
                appended = [next(available) for _ in range(extra)]
            except Exception:
                self._return_unpublished(reserved)
                raise

            if table is None:
                return BlockTable(appended, num_new_tokens, self._owner), list(appended), False

            if shared_tail is not None:
                assert new_tail is not None
                table.block_ids[-1] = new_tail
                self._release_block(shared_tail[0])
            table.block_ids.extend(appended)
            table.token_count += num_new_tokens
            return table, appended, cow_copied

    def rollback_slots(
        self,
        table: BlockTable,
        previous_token_count: int,
        appended_blocks: Sequence[BlockId],
        *,
        created_table: bool = False,
    ) -> None:
        """Undo a scheduler ``allocate_slots`` call after an unlaunched batch failure."""
        with self._lock:
            if table.released:
                return
            self._validate_table(table)
            if created_table:
                for block_id in reversed(table.block_ids):
                    self._release_block(block_id)
                table._released = True
                return
            num_added = len(appended_blocks)
            if num_added:
                if table.block_ids[-num_added:] != list(appended_blocks):
                    raise ValueError("rollback block IDs do not match table tail")
                del table.block_ids[-num_added:]
                for block_id in reversed(appended_blocks):
                    self._release_block(block_id)
            table.token_count = previous_token_count

    def _append_requirements(
        self,
        table: BlockTable | None,
        count: int,
    ) -> tuple[int, tuple[BlockId, int] | None]:
        if table is None:
            return self._blocks_for(count), None
        extra = self._blocks_for(table.token_count + count) - table.num_blocks
        tail_tokens = table.token_count % self.block_size
        if tail_tokens and self._ref_counts[table.block_ids[-1]] > 1:
            return extra, (table.block_ids[-1], tail_tokens)
        return extra, None

    def blocks_required_for_append(self, table: BlockTable | None, count: int) -> int:
        """Count new pages, including a copy-on-write page for a shared tail."""
        if count <= 0:
            raise ValueError("token count must be positive")
        with self._lock:
            if table is not None:
                self._validate_table(table)
            extra, shared_tail = self._append_requirements(table, count)
            return extra + int(shared_tail is not None)

    @contextmanager
    def reserve_batch(
        self,
        rows: Iterable[tuple[BlockTable | None, int]],
    ) -> Iterator[list[BlockTable]]:
        """Stage append-only writes, committing the input tables on success.

        The caller owns the input tables exclusively for the operation. Staged
        tables borrow their existing pages and may write only the new suffix.
        """
        rows = tuple(rows)
        with self._lock:
            seen_tables: set[int] = set()
            reservations: list[_AppendReservation] = []
            required_blocks = 0
            for table, count in rows:
                if count <= 0:
                    raise ValueError("batch rows must append at least one token")
                blocks: list[BlockId] = []
                old_count = 0
                if table is not None:
                    self._validate_table(table)
                    if id(table) in seen_tables:
                        raise ValueError("a block table cannot appear twice in a KV batch")
                    seen_tables.add(id(table))
                    blocks = list(table.block_ids)
                    old_count = table.token_count
                extra, shared_tail = self._append_requirements(table, count)
                working = BlockTable(blocks, old_count + count, self._owner)
                reservations.append(_AppendReservation(table, working, extra, shared_tail))
                required_blocks += extra + int(shared_tail is not None)
            try:
                reserved = self._take_blocks(required_blocks)
            except KVCacheOutOfBlocks as exc:
                raise KVBatchCapacityError(str(exc), required_blocks=required_blocks) from exc

        try:
            available = iter(reserved)
            for row in reservations:
                tail = row.shared_tail
                if tail is not None:
                    source, valid_tokens = tail
                    if self._copy_block is None:
                        raise RuntimeError("copy-on-write needs a copy_block callback")
                    destination = next(available)
                    self._copy_block(source, destination, valid_tokens)
                    row.working.block_ids[-1] = destination
                row.working.block_ids.extend(next(available) for _ in range(row.extra_blocks))
            yield [row.working for row in reservations]
        except BaseException:
            with self._lock:
                self._return_unpublished(reserved)
                for row in reservations:
                    row.working._released = True
            raise
        else:
            with self._lock:
                for row in reservations:
                    original = row.original
                    if original is None:
                        continue
                    original.block_ids[:] = row.working.block_ids
                    original.token_count = row.working.token_count
                    row.working._released = True
                    if row.shared_tail is not None:
                        self.release_block(row.shared_tail[0])

    def validate_table(self, table: BlockTable) -> None:
        with self._lock:
            self._validate_table(table)

    def fork(self, table: BlockTable) -> BlockTable:
        """Create another sequence table sharing all existing physical blocks."""
        with self._lock:
            self._validate_table(table)
            for block_id in table.block_ids:
                self._ref_counts[block_id] += 1
            return BlockTable(list(table.block_ids), table.token_count, self._owner)

    def table_from_blocks(self, block_ids: list[BlockId], token_count: int) -> BlockTable:
        """Create an owned table referencing existing blocks."""
        if token_count < 0 or len(block_ids) != self._blocks_for(token_count):
            raise ValueError("block count does not match token_count")
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("a physical block cannot appear twice in one block table")
        with self._lock:
            for block_id in block_ids:
                self._validate_live_block(block_id)
            for block_id in block_ids:
                self._ref_counts[block_id] += 1
            return BlockTable(list(block_ids), token_count, self._owner)

    def retain_block(self, block_id: BlockId) -> None:
        """Add one owner for an allocated physical block."""
        with self._lock:
            self._validate_live_block(block_id)
            self._ref_counts[block_id] += 1

    def release_block(self, block_id: BlockId) -> None:
        """Drop one owner for a physical block without releasing a whole table."""
        with self._lock:
            self._validate_live_block(block_id)
            self._release_block(block_id)

    def _release_block(self, block_id: BlockId) -> None:
        self._ref_counts[block_id] -= 1
        if self._ref_counts[block_id] == 0:
            if block_id in self._block_hashes:
                self._cached_free[block_id] = None
            else:
                self._recycled.append(block_id)

    def ensure_writable(
        self, table: BlockTable, logical_block: int, copy_block: CopyBlock | None = None
    ) -> BlockId:
        """Return an unshared block for writing, copying shared contents as needed."""
        with self._lock:
            self._validate_table(table)
            if logical_block < 0 or logical_block >= len(table.block_ids):
                raise IndexError("logical_block is outside this block table")
            valid_tokens = min(
                self.block_size,
                max(0, table.token_count - logical_block * self.block_size),
            )
            block_id = self._copy_on_write(table, logical_block, valid_tokens, copy_block)
            if block_id in self._block_hashes:
                self._forget_cached_block(block_id)
            return block_id

    def release(self, table: BlockTable) -> None:
        """Release a table and return blocks with no remaining references."""
        with self._lock:
            self._validate_table(table)
            # Deeper cached pages enter the eviction queue before their prefix.
            for block_id in reversed(table.block_ids):
                self._release_block(block_id)
            table._released = True

    def block_for_token(self, table: BlockTable, token_index: int) -> tuple[BlockId, int]:
        """Map a logical token index to ``(physical_block_id, offset_in_block)``."""
        with self._lock:
            self._validate_table(table)
            if token_index < 0 or token_index >= table.token_count:
                raise IndexError("token_index is outside the valid token range")
            logical_block, offset = divmod(token_index, self.block_size)
            return table.block_ids[logical_block], offset

    def snapshot(self) -> dict[str, int]:
        """Return a small allocator status snapshot suitable for scheduler stats."""
        with self._lock:
            free_blocks = self.free_blocks
            return {
                "total_blocks": self.num_blocks,
                "free_blocks": free_blocks,
                "used_blocks": self.num_blocks - free_blocks,
                "block_size": self.block_size,
            }

    def _copy_on_write(
        self,
        table: BlockTable,
        logical_block: int,
        valid_tokens: int,
        copy_block: CopyBlock | None = None,
    ) -> BlockId:
        source = table.block_ids[logical_block]
        if self._ref_counts[source] == 1:
            return source
        copier = copy_block or self._copy_block
        if copier is None:
            raise RuntimeError(
                "copy-on-write needs a copy_block callback to copy K/V data for every layer"
            )
        destination = self._take_blocks(1)[0]
        try:
            copier(source, destination, valid_tokens)
        except Exception:
            self._return_unpublished((destination,))
            raise
        table.block_ids[logical_block] = destination
        self._ref_counts[source] -= 1
        return destination

    def _take_blocks(self, count: int) -> list[BlockId]:
        free_count = self.free_blocks
        if count > free_count:
            raise KVCacheOutOfBlocks(
                f"KV block pool exhausted: requested {count} blocks, "
                f"only {free_count} free ({self.num_blocks} total)"
            )
        ids = []
        for _ in range(count):
            if self._recycled:
                block_id = self._recycled.pop()
            elif self._free:
                block_id = self._free.popleft()
            else:
                block_id, _ = self._cached_free.popitem(last=False)
                self._forget_cached_block(block_id)
            ids.append(block_id)
        for block_id in ids:
            self._ref_counts[block_id] = 1
        return ids

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def _validate_block_id(self, block_id: BlockId) -> None:
        if not isinstance(block_id, int) or block_id < 0 or block_id >= self.num_blocks:
            raise ValueError(f"invalid block id: {block_id!r}")

    def _validate_live_block(self, block_id: BlockId) -> None:
        self._validate_block_id(block_id)
        if self._ref_counts[block_id] <= 0:
            raise ValueError(f"block {block_id} is not allocated")

    def _validate_table(self, table: BlockTable) -> None:
        if not isinstance(table, BlockTable) or table._owner is not self._owner:
            raise ValueError("block table does not belong to this KV cache manager")
        if table.released:
            raise ValueError("block table has already been released")
        expected = self._blocks_for(table.token_count)
        if len(table.block_ids) != expected:
            raise ValueError("block table capacity does not match its token count")
        if len(set(table.block_ids)) != len(table.block_ids):
            raise ValueError("a physical block cannot appear twice in one block table")
        for block_id in table.block_ids:
            self._validate_live_block(block_id)

    def _return_unpublished(self, block_ids: Iterable[BlockId]) -> None:
        for block_id in block_ids:
            self._ref_counts[block_id] = 0
            self._recycled.append(block_id)
