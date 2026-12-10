import unittest

from tinyllm.kv_cache import ExactPrefixCache, PagedKVCacheManager


class PrefixCacheEvictionTest(unittest.TestCase):
    def test_capacity_eviction_preserves_prefix_after_insert_or_match(self):
        for touch in (False, True):
            with self.subTest(touch=touch):
                manager = PagedKVCacheManager(num_blocks=4, block_size=1)
                cache = ExactPrefixCache(manager, max_cached_blocks=3)
                table = manager.allocate(3)
                cache.insert([1, 2, 3], table)
                original = list(table.block_ids)
                manager.release(table)
                if touch:
                    match = cache.match([1, 2, 3, 4])
                    self.assertEqual(match.block_table.block_ids, original)
                    manager.release(match.block_table)

                other = manager.allocate(1)
                cache.insert([9], other)
                manager.release(other)

                self.assertEqual(cache.lookup_blocks([1, 2, 3, 4]), original[:2])
                self.assertEqual(manager.ref_count(original[2]), 0)

    def test_extending_prefix_reuses_existing_blocks_before_capacity_eviction(self):
        manager = PagedKVCacheManager(num_blocks=6, block_size=1)
        cache = ExactPrefixCache(manager, max_cached_blocks=3)
        prefix = manager.allocate(2)
        cache.insert([1, 2], prefix)
        original = list(prefix.block_ids)
        manager.release(prefix)
        other = manager.allocate(1)
        cache.insert([9], other)
        manager.release(other)

        extension = manager.allocate(3)
        cache.insert([1, 2, 3], extension)
        expected = [*original, extension.block_ids[-1]]
        manager.release(extension)

        self.assertEqual(cache.lookup_blocks([1, 2, 3, 4]), expected)
        self.assertEqual(cache.lookup_blocks([9, 4]), [])

    def test_reclaim_preserves_ancestors_of_protected_branches(self):
        manager = PagedKVCacheManager(num_blocks=6, block_size=1)
        cache = ExactPrefixCache(manager)
        root = manager.allocate(1)
        cache.insert([1], root)
        root_id = root.block_ids[0]
        manager.release(root)
        active = manager.allocate(2)
        cache.insert([1, 2], active)
        active_child = active.block_ids[-1]
        sibling = manager.allocate(2)
        cache.insert([1, 3], sibling)
        sibling_id = sibling.block_ids[-1]
        manager.release(sibling)

        free = manager.free_blocks
        self.assertFalse(cache.ensure_free_blocks(free + 2, keep=()))
        self.assertEqual(manager.free_blocks, free)
        self.assertEqual(cache.lookup_blocks([1, 3, 4]), [root_id, sibling_id])
        self.assertTrue(cache.ensure_free_blocks(free + 1, keep=()))
        self.assertEqual(cache.lookup_blocks([1, 3, 4]), [root_id])
        self.assertEqual(cache.lookup_blocks([1, 2, 4]), [root_id, active_child])

        manager.release(active)
        self.assertFalse(cache.ensure_free_blocks(manager.num_blocks, keep={active_child}))
        self.assertTrue(cache.ensure_free_blocks(manager.num_blocks, keep=()))
        self.assertEqual(manager.free_blocks, manager.num_blocks)
        self.assertEqual(cache.cached_blocks, 0)
