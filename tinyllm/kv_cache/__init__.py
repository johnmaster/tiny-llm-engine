"""Paged KV block allocation and prefix-cache interfaces."""

from .block_manager import KVBatchCapacityError, KVCacheOutOfBlocks, PagedKVCacheManager
from .interfaces import BlockId, BlockTable, KVCacheManager, PrefixCache
from .prefix_cache import ExactPrefixCache, PrefixMatch
from .tensor_store import PagedKVTensorStore

__all__ = [
    "BlockId",
    "BlockTable",
    "ExactPrefixCache",
    "KVBatchCapacityError",
    "KVCacheManager",
    "KVCacheOutOfBlocks",
    "PagedKVCacheManager",
    "PagedKVTensorStore",
    "PrefixCache",
    "PrefixMatch",
]
