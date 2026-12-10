"""Verify atomic KV batch reservation and rollback with a small page pool."""
from unittest import TestCase
from unittest.mock import Mock

from tinyllm.kv_cache import KVBatchCapacityError, PagedKVCacheManager


class KVBatchTest(TestCase):
    def test_last_row_capacity_failure_leaves_all_input_tables_unchanged(self):
        manager = PagedKVCacheManager(3, block_size=4)
        tables = [manager.allocate(4), manager.allocate(4)]
        original = [(table.token_count, table.block_ids.copy()) for table in tables]
        snapshot = manager.snapshot()

        with self.assertRaises(KVBatchCapacityError) as error:
            with manager.reserve_batch([(table, 1) for table in tables]):
                self.fail("the batch should be rejected before execution")

        self.assertEqual(error.exception.required_blocks, 2)
        self.assertEqual([(table.token_count, table.block_ids) for table in tables], original)
        self.assertEqual(manager.snapshot(), snapshot)

    def test_shared_tail_copy_and_new_rows_roll_back_together(self):
        copy_block = Mock()
        manager = PagedKVCacheManager(4, block_size=4, copy_block=copy_block)
        original = manager.allocate(3)
        fork = manager.fork(original)
        source = original.block_ids[0]
        rows = [(original, 2), (None, 1)]
        self.assertEqual(manager.blocks_required_for_append(original, 2), 2)
        self.assertEqual(manager.blocks_required_for_append(None, 1), 1)
        self.assertEqual(manager.free_blocks, 3)

        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            with manager.reserve_batch(rows) as staged:
                copy_block.assert_called_once_with(source, staged[0].block_ids[0], 3)
                self.assertEqual(original.block_ids, [source])
                self.assertEqual(original.token_count, 3)
                self.assertEqual(manager.free_blocks, 0)
                raise RuntimeError("forward failed")

        self.assertEqual(manager.ref_count(source), 2)
        self.assertEqual(manager.free_blocks, 3)
        self.assertTrue(all(table.released for table in staged))
        with manager.reserve_batch(rows) as staged:
            committed = staged[0].block_ids.copy()
        self.assertEqual(original.block_ids, committed)
        self.assertEqual(original.token_count, 5)
        self.assertEqual(fork.block_ids, [source])
        self.assertEqual(manager.ref_count(source), 1)
        for table in (original, fork, staged[1]):
            manager.release(table)
        self.assertEqual(manager.free_blocks, 4)
