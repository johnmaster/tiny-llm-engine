"""Bounded exact-token prefix cache over immutable, complete KV blocks."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from hashlib import blake2b
from itertools import islice
from struct import pack
from typing import Sequence

from .block_manager import PagedKVCacheManager
from .interfaces import BlockId, BlockTable


@dataclass
class PrefixMatch:
    matched_tokens: int
    block_table: BlockTable | None


@dataclass
class _CachedBlock:
    block_id: BlockId
    parent: bytes | None
    child_count: int = 0


class ExactPrefixCache:
    """Cache full-block KV prefixes, keyed by cumulative token-prefix hashes.

    The cache owns one reference to each cached block. A match creates another
    owned block table for the request. Partial blocks are never cached, so a
    request can only append into private storage.

    Descendants precede their ancestors in LRU order, so capacity eviction
    removes leaves and keeps every remaining prefix reachable.
    """

    def __init__(self, manager: PagedKVCacheManager, max_cached_blocks: int = 256):
        if max_cached_blocks < 1:
            raise ValueError("max_cached_blocks must be at least 1")
        self.manager = manager
        self.block_size = manager.block_size
        self.max_cached_blocks = max_cached_blocks
        self._entries: OrderedDict[bytes, _CachedBlock] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    @property
    def cached_blocks(self) -> int:
        return len(self._entries)

    def block_hashes(self, token_ids: Sequence[int]) -> Iterator[bytes]:
        """Yield cumulative hashes for the full blocks this cache can hold."""
        block_count = min(len(token_ids) // self.block_size, self.max_cached_blocks)
        digest = b"tinyllm-prefix-v1"
        for block_index in range(block_count):
            start = block_index * self.block_size
            digest = _extend_digest(digest, token_ids[start:start + self.block_size])
            yield digest

    def lookup_hashes(self, hashes: Iterable[bytes], *, prompt_length: int) -> list[tuple[bytes, BlockId]]:
        """Preview a prefix match while leaving a prompt token to produce logits."""
        block_count = max(0, (prompt_length - 1) // self.block_size)
        entries: list[tuple[bytes, BlockId]] = []
        for digest in islice(hashes, block_count):
            entry = self._entries.get(digest)
            if entry is None:
                break
            entries.append((digest, entry.block_id))
        return entries

    def lookup_blocks(self, token_ids: Sequence[int]) -> list[BlockId]:
        """Preview a match without retaining pages or recording a cache hit."""
        return [block_id for _, block_id in self.lookup_hashes(
            self.block_hashes(token_ids), prompt_length=len(token_ids),
        )]

    def ensure_free_blocks(self, required: int, *, keep: Collection[BlockId]) -> bool:
        """Evict cache-owned LRU leaves if doing so can meet the budget."""
        shortfall = required - self.manager.free_blocks
        if shortfall <= 0:
            return True
        evictable: list[bytes] = []
        removed_children: dict[bytes, int] = {}
        for digest, entry in self._entries.items():
            # Children are visited first. A parent becomes a candidate only
            # after all its children have been selected for this eviction.
            if entry.child_count != removed_children.get(digest, 0):
                continue
            if entry.block_id in keep or self.manager.ref_count(entry.block_id) != 1:
                continue
            evictable.append(digest)
            if len(evictable) == shortfall:
                break
            if entry.parent is not None:
                removed_children[entry.parent] = removed_children.get(entry.parent, 0) + 1
        if len(evictable) < shortfall:
            return False
        for digest in evictable:
            self._evict_leaf(digest)
        return True

    def match(self, token_ids: Sequence[int]) -> PrefixMatch:
        return self.retain_match(self.lookup_hashes(
            self.block_hashes(token_ids), prompt_length=len(token_ids),
        ))

    def retain_match(self, entries: Sequence[tuple[bytes, BlockId]]) -> PrefixMatch:
        """Retain a preview whose matching entries were kept during eviction."""
        block_ids = [block_id for _, block_id in entries]
        matched_tokens = len(block_ids) * self.block_size
        if block_ids:
            table = self.manager.table_from_blocks(block_ids, matched_tokens)
            for digest, _ in reversed(entries):
                self._entries.move_to_end(digest)
            self.hits += 1
            self.tokens_saved += matched_tokens
            return PrefixMatch(matched_tokens, table)
        self.misses += 1
        return PrefixMatch(0, None)

    def insert(self, token_ids: Sequence[int], block_table: BlockTable) -> None:
        self.insert_hashes(self.block_hashes(token_ids), block_table)

    def insert_hashes(self, hashes: Iterable[bytes], block_table: BlockTable) -> None:
        full_blocks = min(block_table.num_blocks, self.max_cached_blocks)
        entries = list(zip(islice(hashes, full_blocks), block_table.block_ids))
        added: list[bytes] = []
        parent = None
        # Register parents before their children, then set the LRU order.
        try:
            for digest, block_id in entries:
                if digest not in self._entries:
                    self.manager.retain_block(block_id)
                    self._entries[digest] = _CachedBlock(block_id, parent)
                    added.append(digest)
                    if parent is not None:
                        self._entries[parent].child_count += 1
                parent = digest
        except ValueError:
            for digest in reversed(added):
                self._evict_leaf(digest)
            raise

        for digest, _ in reversed(entries):
            self._entries.move_to_end(digest)
        while len(self._entries) > self.max_cached_blocks:
            self._evict_leaf(next(iter(self._entries)))

    def _evict_leaf(self, digest: bytes) -> None:
        entry = self._entries.pop(digest)
        if entry.parent is not None:
            self._entries[entry.parent].child_count -= 1
        self.manager.release_block(entry.block_id)

    def clear(self) -> None:
        while self._entries:
            self._evict_leaf(next(iter(self._entries)))

    def snapshot(self) -> dict[str, int]:
        return {
            "cached_blocks": self.cached_blocks,
            "max_cached_blocks": self.max_cached_blocks,
            "hits": self.hits,
            "misses": self.misses,
            "tokens_saved": self.tokens_saved,
        }


def _extend_digest(parent: bytes, token_ids: Sequence[int]) -> bytes:
    encoded = bytearray()
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id < 0 or token_id >= 2**32:
            raise ValueError(f"token id is outside uint32 range: {token_id}")
        encoded.extend(pack("<I", token_id))
    return blake2b(parent + encoded, digest_size=24).digest()
