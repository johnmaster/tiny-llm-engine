"""Bounded exact-token prefix cache over immutable, complete KV blocks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from itertools import islice
from struct import pack

from tinyllm.kv_cache.block_manager import PagedKVCacheManager
from tinyllm.kv_cache.interfaces import BlockId, BlockTable


_HASH_SEED = b"tinyllm-prefix-v1"


@dataclass
class PrefixMatch:
    """A retained prefix and the table owning its page references, if any."""

    matched_tokens: int
    block_table: BlockTable | None


class ExactPrefixCache:
    """Cache full-block KV prefixes, keyed by cumulative token-prefix hashes.

    A hit claims pages from the allocator for a request. Idle pages remain
    indexed until the allocator reuses them or the index reaches its limit.
    """

    def __init__(self, manager: PagedKVCacheManager, max_cached_blocks: int = 256) -> None:
        if max_cached_blocks < 1:
            raise ValueError("max_cached_blocks must be at least 1")
        self.manager = manager
        self.block_size = manager.block_size
        self.max_cached_blocks = max_cached_blocks
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    @property
    def cached_blocks(self) -> int:
        return self.manager.cached_blocks

    def block_hashes(
        self,
        token_ids: Sequence[int],
        *,
        previous_hashes: Sequence[bytes] = (),
    ) -> Iterator[bytes]:
        """Yield hashes for full blocks, reusing hashes for the leading blocks."""
        block_count = min(len(token_ids) // self.block_size, self.max_cached_blocks)
        yield from islice(previous_hashes, block_count)
        digest = previous_hashes[-1] if previous_hashes else _HASH_SEED
        for block_index in range(len(previous_hashes), block_count):
            start = block_index * self.block_size
            digest = _extend_digest(digest, token_ids[start : start + self.block_size])
            yield digest

    def lookup_hashes(
        self, hashes: Iterable[bytes], *, prompt_length: int
    ) -> list[tuple[bytes, BlockId]]:
        """Preview a prefix match while leaving a prompt token to produce logits."""
        block_count = max(0, (prompt_length - 1) // self.block_size)
        return self.manager.lookup_cached_prefix(islice(hashes, block_count))

    def lookup_blocks(self, token_ids: Sequence[int]) -> list[BlockId]:
        """Preview a match without retaining pages or recording a cache hit."""
        return [block_id for _, block_id in self._preview(token_ids)]

    def match(self, token_ids: Sequence[int]) -> PrefixMatch:
        match = self.retain_match(self._preview(token_ids))
        if match is None:
            self.misses += 1
            return PrefixMatch(0, None)
        return match

    def _preview(self, token_ids: Sequence[int]) -> list[tuple[bytes, BlockId]]:
        return self.lookup_hashes(self.block_hashes(token_ids), prompt_length=len(token_ids))

    def retain_match(
        self,
        entries: Sequence[tuple[bytes, BlockId]],
        *,
        required_free_blocks: int = 0,
    ) -> PrefixMatch | None:
        """Claim a prefix preview while leaving room for pending allocations."""
        if not entries:
            if required_free_blocks > self.manager.free_blocks:
                return None
            self.misses += 1
            return PrefixMatch(0, None)

        table = self.manager.retain_cached_prefix(
            entries,
            required_free_blocks=required_free_blocks,
        )
        if table is None:
            return None
        self.hits += 1
        self.tokens_saved += table.token_count
        return PrefixMatch(table.token_count, table)

    def insert(self, token_ids: Sequence[int], block_table: BlockTable) -> None:
        self.insert_hashes(self.block_hashes(token_ids), block_table)

    def insert_hashes(self, hashes: Iterable[bytes], block_table: BlockTable) -> None:
        self.manager.cache_full_blocks(hashes, block_table, self.max_cached_blocks)

    def clear(self) -> None:
        self.manager.clear_cached_blocks()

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
