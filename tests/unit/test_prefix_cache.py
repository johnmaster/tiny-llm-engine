from unittest import TestCase
from unittest.mock import patch

from tinyllm.kv_cache import ExactPrefixCache, KVBatchCapacityError, PagedKVCacheManager


class PrefixCacheTest(TestCase):
    def test_empty_prefix_checks_budget_without_allocating_a_block_table(self):
        manager = PagedKVCacheManager(num_blocks=1, block_size=1)
        cache = ExactPrefixCache(manager)

        with patch("tinyllm.kv_cache.block_manager.BlockTable") as block_table:
            match = cache.retain_match([], required_free_blocks=1)
            self.assertEqual(match.matched_tokens, 0)
            self.assertIsNone(match.block_table)
            self.assertIsNone(cache.retain_match([], required_free_blocks=2))
            self.assertIsNone(manager.retain_cached_prefix(iter(()), required_free_blocks=0))
            block_table.assert_not_called()

        self.assertEqual(cache.misses, 1)

    def test_idle_blocks_are_free_and_reused_from_the_tail_of_the_prefix(self):
        manager = PagedKVCacheManager(num_blocks=4, block_size=1)
        cache = ExactPrefixCache(manager)
        table = manager.allocate(3)
        original = list(table.block_ids)
        cache.insert([1, 2, 3], table)
        manager.release(table)

        self.assertEqual(manager.free_blocks, 4)
        self.assertEqual([manager.ref_count(block_id) for block_id in original], [0, 0, 0])
        self.assertEqual(cache.lookup_blocks([1, 2, 3, 4]), original)

        allocated = manager.allocate(2)
        self.assertEqual(allocated.block_ids[-1], original[-1])
        self.assertEqual(cache.lookup_blocks([1, 2, 3, 4]), original[:2])

    def test_claim_counts_idle_hits_against_capacity_and_protects_them(self):
        manager = PagedKVCacheManager(num_blocks=3, block_size=1)
        cache = ExactPrefixCache(manager)
        table = manager.allocate(3)
        cache.insert([1, 2, 3], table)
        manager.release(table)
        preview = cache.lookup_hashes(cache.block_hashes([1, 2, 4]), prompt_length=3)

        self.assertIsNone(cache.retain_match(preview, required_free_blocks=2))
        self.assertEqual(manager.free_blocks, 3)
        self.assertEqual(cache.cached_blocks, 3)
        match = cache.retain_match(preview, required_free_blocks=1)
        self.assertEqual(match.matched_tokens, 2)
        shared_hit = cache.retain_match(preview, required_free_blocks=1)
        self.assertEqual(shared_hit.matched_tokens, 2)
        manager.release(shared_hit.block_table)

        other = manager.allocate(1)
        self.assertEqual(other.block_ids, [table.block_ids[-1]])
        self.assertEqual(cache.lookup_blocks([1, 2, 3, 4]), match.block_table.block_ids)
        stale_preview = list(zip(cache.block_hashes([1, 2, 3]), table.block_ids))
        self.assertIsNone(cache.retain_match(stale_preview))

    def test_reusing_one_physical_copy_keeps_other_copy_indexed(self):
        manager = PagedKVCacheManager(num_blocks=2, block_size=1)
        cache = ExactPrefixCache(manager)
        first = manager.allocate(1)
        second = manager.allocate(1)
        cache.insert([1], first)
        cache.insert([1], second)
        manager.release(first)

        reused = manager.allocate(1)
        self.assertEqual(reused.block_ids, first.block_ids)
        self.assertEqual(cache.lookup_blocks([1, 2]), second.block_ids)

    def test_failed_batch_capacity_check_preserves_idle_cache_entries(self):
        manager = PagedKVCacheManager(num_blocks=2, block_size=1)
        cache = ExactPrefixCache(manager)
        cached = manager.allocate(1)
        cache.insert([1], cached)
        manager.release(cached)
        active = manager.allocate(1)

        with self.assertRaises(KVBatchCapacityError):
            with manager.reserve_batch([(active, 2)]):
                self.fail("the batch cannot fit in the block pool")

        self.assertEqual(cache.lookup_blocks([1, 2]), cached.block_ids)
        self.assertEqual(manager.free_blocks, 1)

    def test_index_limit_drops_metadata_while_requests_keep_their_pages(self):
        manager = PagedKVCacheManager(num_blocks=4, block_size=1)
        cache = ExactPrefixCache(manager, max_cached_blocks=2)
        first = manager.allocate(2)
        cache.insert([1, 2], first)
        second = manager.allocate(2)
        cache.insert([3, 4], second)

        self.assertEqual(manager.free_blocks, 0)
        self.assertEqual(cache.cached_blocks, 2)
        self.assertEqual(cache.lookup_blocks([1, 2, 5]), [])
        self.assertEqual(cache.lookup_blocks([3, 4, 5]), second.block_ids)

        manager.release(first)
        manager.release(second)
        cache.clear()
        self.assertEqual(cache.cached_blocks, 0)
        self.assertEqual(manager.free_blocks, 4)
