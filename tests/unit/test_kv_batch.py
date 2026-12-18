"""Verify scheduler-managed KV slot allocation, CoW, and rollback."""
from unittest import TestCase
from unittest.mock import Mock

from tinyllm.kv_cache import KVCacheOutOfBlocks, PagedKVCacheManager


class KVSlotAllocationTest(TestCase):
    def test_out_of_blocks_leaves_input_table_and_pool_unchanged(self):
        manager = PagedKVCacheManager(3, block_size=4)
        first = manager.allocate(4)
        second = manager.allocate(4)
        # Only 1 free block left; appending 5 tokens needs 2 new blocks.
        original = (second.token_count, second.block_ids.copy())
        snapshot = manager.snapshot()

        with self.assertRaises(KVCacheOutOfBlocks):
            manager.allocate_slots(second, 5)

        self.assertEqual((second.token_count, second.block_ids), original)
        self.assertEqual(manager.snapshot(), snapshot)
        manager.release(first)
        manager.release(second)

    def test_shared_tail_cow_and_new_table_roll_back_cleanly(self):
        copy_block = Mock()
        manager = PagedKVCacheManager(4, block_size=4, copy_block=copy_block)
        original = manager.allocate(3)
        fork = manager.fork(original)
        source = original.block_ids[0]
        self.assertEqual(manager.blocks_required_for_append(original, 2), 2)
        self.assertEqual(manager.blocks_required_for_append(None, 1), 1)
        self.assertEqual(manager.free_blocks, 3)

        # Allocate with CoW on shared partial tail plus a new request table.
        updated, appended, cow_copied = manager.allocate_slots(original, 2)
        self.assertIs(updated, original)
        self.assertTrue(cow_copied)
        self.assertEqual(len(appended), 1)
        copied_tail = original.block_ids[0]
        self.assertNotEqual(copied_tail, source)
        copy_block.assert_called_once_with(source, copied_tail, 3)
        self.assertEqual(manager.ref_count(source), 1)

        new_table, new_appended, new_cow = manager.allocate_slots(None, 1)
        self.assertFalse(new_cow)
        self.assertEqual(len(new_appended), 1)
        self.assertEqual(manager.free_blocks, 0)

        # Roll back both allocations as Scheduler does on batch failure.
        manager.rollback_slots(original, 3, appended, created_table=False)
        manager.rollback_slots(new_table, 0, new_appended, created_table=True)
        self.assertEqual(original.token_count, 3)
        self.assertEqual(original.block_ids, [copied_tail])
        self.assertTrue(new_table.released)
        self.assertEqual(manager.free_blocks, 2)

        # Re-allocate succeeds without another CoW copy since tail is now exclusive.
        _, appended2, cow2 = manager.allocate_slots(original, 2)
        self.assertFalse(cow2)
        self.assertEqual(len(appended2), 1)
        self.assertEqual(original.token_count, 5)
        self.assertEqual(fork.block_ids, [source])
        self.assertEqual(manager.ref_count(source), 1)
        manager.release(original)
        manager.release(fork)
        self.assertEqual(manager.free_blocks, 4)
