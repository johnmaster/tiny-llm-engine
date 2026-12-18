"""Unit tests for Scheduler-managed KV allocation, GPUInputBatch, and memory profiling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from tinyllm.config import EngineConfig
from tinyllm.core import RequestStatus
from tinyllm.engine import LLMEngine
from tinyllm.kv_cache import PagedKVCacheManager
from tests.unit.fake_backend import FakeBackend
from tinyllm.model_executor.interfaces import (
    BackendBatchOutOfMemory,
    ScheduledRequestInput,
    RequestBatchError,
    ScheduledKVState,
    SyncBatchOutput,
    is_eos_token,
)
from tinyllm.model_executor.torch_backend.backend import TorchCausalLMBackend
from tinyllm.model_executor.torch_backend.input_batch import GPUInputBatch


class _SchedulerManagedKVBackend(FakeBackend):
    """Backend where Scheduler owns all KV block allocations (like TorchCausalLMBackend)."""

    supports_async_scheduling: bool = True

    def __init__(self, num_blocks: int, *, block_size: int = 4, eos_token_id=None) -> None:
        super().__init__()
        self.eos_token_id = eos_token_id
        self.kv_cache = SimpleNamespace(
            manager=PagedKVCacheManager(num_blocks, block_size=block_size)
        )
        self.seen_rows: list[list[ScheduledRequestInput]] = []
        self.seen_finished: list[set[str]] = []
        self.cleared_idle_finished: list[set[str]] = []

    def clear_finished_requests(self, finished_req_ids: Iterable[str]) -> None:
        ids = set(finished_req_ids)
        self.cleared_idle_finished.append(ids)
        self.clear_prev_sampled(tuple(ids))

    def execute_batch(self, rows, *, prefill_backend="packed", finished_req_ids=()):
        self.seen_rows.append(list(rows))
        self.seen_finished.append(set(finished_req_ids))
        prev = self._prev_sampled_map()
        outputs = []
        for row in rows:
            assert row.block_table is not None
            self.kv_cache.manager.validate_table(row.block_table)
            assert row.old_token_count + len(row.tokens) == row.block_table.token_count
            if row.placeholder_input:
                tok_in = prev[row.request_id]
            else:
                tok_in = int(row.tokens[-1])
            state = row.state if row.state is not None else ScheduledKVState(row.block_table)
            if row.sample:
                sampled = (tok_in + 1) % 250 + 1
                if row.request_id:
                    prev[row.request_id] = sampled
                done = is_eos_token(sampled, self.eos_token_id)
                outputs.append((sampled, state, done))
            else:
                outputs.append((None, state, False))
        return outputs

    def execute_batch_async(self, rows, *, prefill_backend="packed", finished_req_ids=()):
        return SyncBatchOutput(
            self.execute_batch(
                rows, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
            )
        )


class _FakeTensor:
    """Minimal 1D/2D tensor shim for exercising GPUInputBatch without PyTorch installed."""

    def __init__(self, data, *, dtype="int64", device="cpu", pin_memory=False) -> None:
        self._data = data
        self.dtype = dtype
        self.device = device
        self.pin_memory = pin_memory
        if isinstance(data, list) and data and isinstance(data[0], list):
            self.shape = (len(data), len(data[0]))
        else:
            self.shape = (len(data),)

    def clone(self):
        if len(self.shape) == 2:
            copied = [list(row) for row in self._data]
        else:
            copied = list(self._data)
        return _FakeTensor(copied, dtype=self.dtype, device=self.device, pin_memory=self.pin_memory)

    def zero_(self):
        if len(self.shape) == 2:
            for row in self._data:
                for i in range(len(row)):
                    row[i] = 0
        else:
            for i in range(len(self._data)):
                self._data[i] = 0
        return self

    def tolist(self):
        if len(self.shape) == 2:
            return [list(row) for row in self._data]
        return list(self._data)

    def _slice_view(self, key):
        return _FakeTensorSlice(self, key)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, int) and isinstance(c, slice):
                return _FakeTensorSlice(self, (r, c))
            if isinstance(r, slice) and isinstance(c, slice):
                return _FakeTensorSlice(self, (r, c))
        if isinstance(key, slice):
            return _FakeTensorSlice(self, key)
        return self._data[key]

    def __setitem__(self, key, value):
        vals = value.tolist() if hasattr(value, "tolist") else value
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, int) and isinstance(c, slice):
                self._data[r][c] = vals
                return
            if isinstance(r, slice) and isinstance(c, slice):
                rows = self._data[r]
                for row, src_row in zip(rows, vals):
                    row[c] = src_row
                return
        self._data[key] = vals

    def copy_(self, src, non_blocking=False):
        vals = src.tolist() if hasattr(src, "tolist") else src
        if len(self.shape) == 2:
            for r_idx, row in enumerate(vals):
                self._data[r_idx][:] = row
        else:
            self._data[:] = vals
        return self


class _FakeTensorSlice:
    def __init__(self, parent: _FakeTensor, key) -> None:
        self._parent = parent
        self._key = key
        self.copy_calls: list[bool] = []

    def tolist(self):
        key = self._key
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, int) and isinstance(c, slice):
                return list(self._parent._data[r][c])
            rows = self._parent._data[r]
            return [list(row[c]) for row in rows]
        return list(self._parent._data[key])

    def clone(self):
        return _FakeTensor(self.tolist(), dtype=self._parent.dtype, device=self._parent.device)

    def zero_(self):
        key = self._key
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, int) and isinstance(c, slice):
                span = len(self._parent._data[r][c])
                self._parent._data[r][c] = [0] * span
                return self
        return self

    def copy_(self, src, non_blocking=False):
        self.copy_calls.append(non_blocking)
        self._parent[self._key] = src.tolist() if hasattr(src, "tolist") else src
        return self


class _FakeTorch:
    int32 = "int32"
    int64 = "int64"
    long = "int64"

    @staticmethod
    def device(dev):
        dev_str = str(dev)
        return SimpleNamespace(type="cuda" if dev_str.startswith("cuda") else "cpu")

    @staticmethod
    def zeros(shape, *, dtype="int64", device="cpu", pin_memory=False):
        if len(shape) == 2:
            data = [[0] * shape[1] for _ in range(shape[0])]
        else:
            data = [0] * shape[0]
        return _FakeTensor(data, dtype=dtype, device=device, pin_memory=pin_memory)

    @staticmethod
    def tensor(values, *, dtype="int64", device="cpu", pin_memory=False):
        return _FakeTensor(list(values), dtype=dtype, device=device, pin_memory=pin_memory)


class SchedulerKVAllocationTest(TestCase):
    def test_allocate_slots_and_rollback_preserve_pool_invariants(self):
        copy_block = Mock()
        manager = PagedKVCacheManager(5, block_size=4, copy_block=copy_block)

        table, added, cow = manager.allocate_slots(None, 3)
        self.assertEqual((table.token_count, len(added), cow), (3, 1, False))
        self.assertEqual(manager.free_blocks, 4)

        # Appending 1 token fits in the existing block (no new block allocated).
        table, added2, cow2 = manager.allocate_slots(table, 1)
        self.assertEqual((table.token_count, added2, cow2), (4, [], False))
        self.assertEqual(manager.free_blocks, 4)

        # Crossing block boundary allocates 1 new block; rolling back restores pool.
        table, added3, cow3 = manager.allocate_slots(table, 2)
        self.assertEqual((table.token_count, len(added3), cow3), (6, 1, False))
        self.assertEqual(manager.free_blocks, 3)
        manager.rollback_slots(table, 4, added3, created_table=False)
        self.assertEqual((table.token_count, table.num_blocks, manager.free_blocks), (4, 1, 4))

        # Copy-on-write on a shared partial block.
        partial, _, _ = manager.allocate_slots(None, 2)
        fork = manager.fork(partial)
        orig_block = partial.block_ids[0]
        partial, added_cow, cow_flag = manager.allocate_slots(partial, 3)
        self.assertTrue(cow_flag)
        self.assertEqual(len(added_cow), 1)
        self.assertNotEqual(partial.block_ids[0], orig_block)
        copy_block.assert_called_once_with(orig_block, partial.block_ids[0], 2)

        manager.release(table)
        manager.release(partial)
        manager.release(fork)
        self.assertEqual(manager.free_blocks, 5)

    def test_scheduler_allocates_incremental_blocks_and_tracks_finished_ids(self):
        backend = _SchedulerManagedKVBackend(num_blocks=8, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(async_scheduling=True, max_num_seqs=2, enable_prefix_caching=True),
        )
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abc", max_tokens=3)
        while engine.step():
            pass

        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(len(req.output_tokens), 3)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 8)

        # Step 1 (prefill 3 tokens -> 1 block), Step 2 (decode pos 3 -> fits block 0, 0 new blocks),
        # Step 3 (decode pos 4 -> crosses into block 1, 1 new block).
        self.assertEqual(len(backend.seen_rows), 3)
        self.assertEqual(len(backend.seen_rows[0][0].new_block_ids), 1)
        self.assertEqual(backend.seen_rows[0][0].old_token_count, 0)
        self.assertEqual(backend.seen_rows[1][0].new_block_ids, ())
        self.assertEqual(backend.seen_rows[1][0].old_token_count, 3)
        self.assertEqual(len(backend.seen_rows[2][0].new_block_ids), 1)
        self.assertEqual(backend.seen_rows[2][0].old_token_count, 4)

        # Idle step clears finished req IDs from backend persistent state.
        all_cleared = set().union(*backend.seen_finished, *backend.cleared_idle_finished)
        self.assertIn(req.request_id, all_cleared)

    def test_scheduler_managed_kv_preemption_and_replay_in_async_mode(self):
        backend = _SchedulerManagedKVBackend(num_blocks=2, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(
                async_scheduling=True,
                enable_prefix_caching=False,
                kv_admission_watermark_blocks=0,
                max_num_seqs=2,
            ),
        )
        self.addCleanup(engine.shutdown)

        req1 = engine._scheduler.add_request("abcd", max_tokens=2)
        req2 = engine._scheduler.add_request("efgh", max_tokens=2)
        while engine.step():
            pass

        self.assertEqual((req1.status, req2.status), (RequestStatus.FINISHED, RequestStatus.FINISHED))
        self.assertEqual((len(req1.output_tokens), len(req2.output_tokens)), (2, 2))
        self.assertEqual(engine.stats()["preemption_count"], 1)
        self.assertEqual(engine.stats()["replay_count"], 1)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)

    def test_scheduler_managed_kv_rolls_back_slots_on_oom_and_recovers(self):
        backend = _SchedulerManagedKVBackend(num_blocks=6, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(
                async_scheduling=True,
                prefill_chunk_size=4,
                enable_prefix_caching=True,
            ),
        )
        self.addCleanup(engine.shutdown)

        # Warm prefix cache with "abcd".
        first = engine._scheduler.add_request("abcd!", max_tokens=1)
        while engine.step():
            pass
        self.assertEqual(first.status, RequestStatus.FINISHED)

        # Second request hits cached "abcd", then suffers a transient OOM on suffix "wxyz".
        second = engine._scheduler.add_request("abcdwxyz", max_tokens=2)
        original_async = backend.execute_batch_async
        oom_once = {"done": False}

        def fail_once(rows, **kwargs):
            if not oom_once["done"]:
                oom_once["done"] = True
                raise BackendBatchOutOfMemory("oom on suffix")
            return original_async(rows, **kwargs)

        backend.execute_batch_async = fail_once
        while engine.step():
            pass

        self.assertEqual(second.status, RequestStatus.FINISHED)
        self.assertEqual(second.prefix_cached_tokens, 4)
        self.assertEqual(len(second.output_tokens), 2)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 6)

    def test_scheduler_managed_kv_invalid_row_rolls_back_and_keeps_neighbor(self):
        backend = _SchedulerManagedKVBackend(num_blocks=6, block_size=4)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True, max_num_seqs=2))
        self.addCleanup(engine.shutdown)

        good = engine._scheduler.add_request("a", max_tokens=2)
        bad = engine._scheduler.add_request("b", max_tokens=2)
        original_async = backend.execute_batch_async

        def fail_bad(rows, **kwargs):
            for idx, row in enumerate(rows):
                if list(row.tokens) == [ord("b")]:
                    raise RequestBatchError(idx, "invalid token")
            return original_async(rows, **kwargs)

        backend.execute_batch_async = fail_bad
        while engine.step():
            pass

        self.assertEqual((good.status, bad.status), (RequestStatus.FINISHED, RequestStatus.FAILED))
        self.assertEqual(len(good.output_tokens), 2)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 6)


class GPUInputBatchTest(TestCase):
    def test_incremental_updates_condense_swap_and_slot_mapping(self):
        torch = _FakeTorch()
        batch = GPUInputBatch(
            torch,
            max_num_seqs=4,
            max_blocks_per_req=2,
            max_num_batched_tokens=8,
            block_size=4,
            device="cuda:0",
        )
        manager = PagedKVCacheManager(10, block_size=4)
        t1, b1, _ = manager.allocate_slots(None, 3)
        t2, b2, _ = manager.allocate_slots(None, 5)
        self.addCleanup(manager.release, t1)
        self.addCleanup(manager.release, t2)

        row1 = ScheduledRequestInput(
            [10, 11, 12],
            ScheduledKVState(t1),
            True,
            False,
            request_id="req-1",
            block_table=t1,
            new_block_ids=tuple(b1),
            old_token_count=0,
        )
        row2 = ScheduledRequestInput(
            [20, 21, 22, 23, 24],
            ScheduledKVState(t2),
            True,
            False,
            request_id="req-2",
            block_table=t2,
            new_block_ids=tuple(b2),
            old_token_count=0,
        )
        batch.update_states([row1, row2])
        self.assertEqual(batch.req_ids, ["req-1", "req-2"])
        self.assertEqual(batch.block_table.row_blocks[0], list(t1.block_ids))
        self.assertEqual(batch.block_table.row_blocks[1], list(t2.block_ids))

        staged = batch.stage_packed_inputs(
            num_reqs=2,
            flat_tokens=[10, 11, 12, 20, 21, 22, 23, 24],
            positions=[0, 1, 2, 0, 1, 2, 3, 4],
            old_lengths=[0, 0],
            query_lengths=[3, 5],
            query_start_loc=[0, 3, 8],
            seq_lengths=[3, 5],
            sampled_positions=[2, 7],
            decode_rows=None,
            tiles=[(0, 0), (1, 0)],
        )
        expected_slots = [
            b1[0] * 4 + 0,
            b1[0] * 4 + 1,
            b1[0] * 4 + 2,
            b2[0] * 4 + 0,
            b2[0] * 4 + 1,
            b2[0] * 4 + 2,
            b2[0] * 4 + 3,
            b2[1] * 4 + 0,
        ]
        self.assertEqual(staged["cache_slots"].tolist(), expected_slots)
        self.assertEqual(staged["page_table"].tolist(), [[b1[0], 0], [b2[0], b2[1]]])
        self.assertEqual(staged["tiles"].tolist(), [[0, 0], [1, 0]])
        # Double-buffering ping-pong advances slot on CUDA after each copy.
        self.assertEqual(batch.input_ids._slot, 1)
        self.assertEqual(batch.tiles._slot, 1)
        self.assertEqual(batch.block_table._block_table_stage_slot, 1)

        # Verify pinned placeholder scatter index staging and ping-pong alternation.
        dst_t, src_t = batch.stage_patch_indices([0, 3], [1, 0])
        self.assertEqual(dst_t.tolist(), [0, 3])
        self.assertEqual(src_t.tolist(), [1, 0])
        self.assertEqual(batch.patch_dst_indices._slot, 1)
        self.assertEqual(batch.patch_src_indices._slot, 1)

        # Finish req-1, incrementally append a block to req-2 (now crossing to 3rd block -> auto-grow!).
        t2, b2_more, _ = manager.allocate_slots(t2, 4)
        self.assertEqual(len(b2_more), 1)
        row2_next = ScheduledRequestInput(
            [25, 26, 27, 28],
            ScheduledKVState(t2),
            True,
            False,
            request_id="req-2",
            block_table=t2,
            new_block_ids=tuple(b2_more),
            old_token_count=5,
        )
        batch.update_states([row2_next], finished_req_ids={"req-1"})
        self.assertEqual(batch.req_ids, ["req-2"])
        self.assertEqual(batch.req_id_to_index, {"req-2": 0})
        self.assertEqual(batch.block_table.row_blocks[0], list(t2.block_ids))
        self.assertGreaterEqual(batch.block_table.max_blocks_per_req, 3)

        # Decode staging works cleanly and flips double-buffer slot back to 0.
        t2, _, _ = manager.allocate_slots(t2, 1)
        dec = batch.stage_decode_inputs(tokens=[99], old_lengths=[9], seq_lengths=[10])
        self.assertEqual(dec["input_ids"].tolist(), [99])
        self.assertEqual(dec["position_ids"].tolist(), [9])
        self.assertEqual(dec["lengths"].tolist(), [10])
        self.assertEqual(dec["cache_slots"].tolist(), [t2.block_ids[2] * 4 + 1])
        self.assertEqual(batch.input_ids._slot, 0)

    def test_transaction_rolls_back_persistent_block_table_on_batch_failure(self):
        torch = _FakeTorch()
        batch = GPUInputBatch(
            torch,
            max_num_seqs=3,
            max_blocks_per_req=4,
            max_num_batched_tokens=16,
            block_size=4,
            device="cuda:0",
        )
        manager = PagedKVCacheManager(10, block_size=4)
        t1, b1, _ = manager.allocate_slots(None, 4)
        t2, b2, _ = manager.allocate_slots(None, 4)
        self.addCleanup(manager.release, t1)
        self.addCleanup(manager.release, t2)

        batch.update_states([
            ScheduledRequestInput([1, 2, 3, 4], ScheduledKVState(t1), True, False,
                       request_id="req-1", block_table=t1, new_block_ids=tuple(b1), old_token_count=0),
            ScheduledRequestInput([5, 6, 7, 8], ScheduledKVState(t2), True, False,
                       request_id="req-2", block_table=t2, new_block_ids=tuple(b2), old_token_count=0),
        ])

        # Simulate a failing batch that evicts req-2, appends a new block to req-1, and adds req-3.
        t1, b1_extra, _ = manager.allocate_slots(t1, 1)
        t3, b3, _ = manager.allocate_slots(None, 8)
        failing_rows = [
            ScheduledRequestInput([9], ScheduledKVState(t1), True, True,
                       request_id="req-1", block_table=t1, new_block_ids=tuple(b1_extra), old_token_count=4),
            ScheduledRequestInput([10] * 8, ScheduledKVState(t3), True, False,
                       request_id="req-3", block_table=t3, new_block_ids=tuple(b3), old_token_count=0),
        ]
        with self.assertRaises(BackendBatchOutOfMemory):
            with batch.transaction(failing_rows, finished_req_ids={"req-2"}):
                self.assertEqual(batch.req_ids, ["req-1", "req-3"])
                self.assertEqual(batch.block_table.row_blocks[0], list(t1.block_ids))
                self.assertEqual(batch.block_table.row_blocks[1], list(t3.block_ids))
                raise BackendBatchOutOfMemory("simulated OOM during forward")

        # Persistent GPUInputBatch must be completely restored to its pre-failure state.
        self.assertEqual(batch.req_ids, ["req-1", "req-2"])
        self.assertEqual(batch.req_id_to_index, {"req-1": 0, "req-2": 1})
        self.assertEqual(batch.block_table.row_blocks[0], list(b1))
        self.assertEqual(batch.block_table.row_blocks[1], list(b2))
        self.assertEqual(batch.block_table.num_blocks_per_row[:3], [1, 1, 0])
        self.assertEqual(batch.block_table.block_table.cpu[0, :2].tolist(), [b1[0], 0])
        self.assertEqual(batch.block_table.block_table.cpu[1, :2].tolist(), [b2[0], 0])

        # Roll back KV manager and retry req-3 with halved chunk -> must not contain stale blocks.
        manager.rollback_slots(t1, 4, b1_extra, created_table=False)
        manager.rollback_slots(t3, 0, b3, created_table=True)
        t3_retry, b3_retry, _ = manager.allocate_slots(None, 4)
        self.addCleanup(manager.release, t3_retry)
        retry_row = ScheduledRequestInput(
            [10] * 4, ScheduledKVState(t3_retry), False, False,
            request_id="req-3", block_table=t3_retry, new_block_ids=tuple(b3_retry), old_token_count=0,
        )
        with batch.transaction([retry_row], finished_req_ids={"req-2"}):
            pass
        self.assertEqual(batch.req_id_to_index["req-3"], 0)
        self.assertEqual(batch.block_table.row_blocks[0], list(t3_retry.block_ids))
        self.assertEqual(batch.block_table.num_blocks_per_row[0], 1)

    def test_end_to_end_scheduler_oom_rollback_keeps_persistent_input_batch_exact(self):
        backend = _SchedulerManagedKVBackend(num_blocks=8, block_size=4)
        input_batch = GPUInputBatch(
            _FakeTorch(),
            max_num_seqs=2,
            max_blocks_per_req=4,
            max_num_batched_tokens=16,
            block_size=4,
            device="cuda:0",
        )
        backend.clear_finished_requests = lambda ids: (
            input_batch.clear_finished(ids),
            backend.clear_prev_sampled(tuple(ids)),
        )
        original_exec = backend.execute_batch
        fail_once = {"triggered": False}

        def transactional_exec(rows, *, prefill_backend="packed", finished_req_ids=()):
            with input_batch.transaction(rows, finished_req_ids):
                for idx, row in enumerate(rows):
                    self.assertEqual(
                        input_batch.block_table.row_blocks[idx],
                        list(row.block_table.block_ids),
                    )
                if not fail_once["triggered"] and len(rows) == 2:
                    fail_once["triggered"] = True
                    raise BackendBatchOutOfMemory("mixed batch OOM")
                return original_exec(
                    rows, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
                )

        backend.execute_batch = transactional_exec
        engine = LLMEngine(
            backend,
            EngineConfig(async_scheduling=True, max_num_seqs=2, prefill_chunk_size=4),
        )
        self.addCleanup(engine.shutdown)

        # First request occupies block 0; second request joins as a mixed batch that OOMs once.
        req1 = engine._scheduler.add_request("abcd", max_tokens=3)
        self.assertTrue(engine.step())
        req2 = engine._scheduler.add_request("efghijkl", max_tokens=2)
        while engine.step():
            pass

        self.assertTrue(fail_once["triggered"])
        self.assertEqual((req1.status, req2.status), (RequestStatus.FINISHED, RequestStatus.FINISHED))
        self.assertEqual((len(req1.output_tokens), len(req2.output_tokens)), (3, 2))
        self.assertEqual(input_batch.num_reqs, 0)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 8)


class StartupMemoryProfilingTest(TestCase):
    def test_gpu_memory_utilization_validation(self):
        self.assertEqual(EngineConfig().gpu_memory_utilization, 0.85)
        self.assertEqual(EngineConfig(gpu_memory_utilization=1.0).gpu_memory_utilization, 1.0)
        for bad in (0.0, -0.2, 1.05):
            with self.assertRaisesRegex(ValueError, "gpu_memory_utilization"):
                EngineConfig(gpu_memory_utilization=bad)

    def test_determine_available_kv_memory_uses_profiled_peak_activations(self):
        gib = 1024**3
        total_mem = 24 * gib
        model_weights = 16 * gib
        peak_activation = 1 * gib
        free_after = total_mem - model_weights  # 8 GiB free after weights
        bytes_per_block = 1024 * 1024  # 1 MiB per block

        backend = object.__new__(TorchCausalLMBackend)
        backend.device = SimpleNamespace(type="cuda")
        backend.gpu_memory_utilization = 0.85  # target 20.4 GiB -> 20.4 - (16 + 1) = 3.4 GiB
        backend.max_model_len = 4096
        profiled = []

        cuda_ns = SimpleNamespace(
            empty_cache=lambda: None,
            synchronize=lambda _dev: None,
            reset_peak_memory_stats=lambda _dev: None,
            memory_allocated=lambda _dev: model_weights,
            max_memory_allocated=lambda _dev: model_weights + peak_activation,
            mem_get_info=lambda _dev: (free_after, total_mem),
        )
        backend.torch = SimpleNamespace(cuda=cuda_ns, inference_mode=nullcontext)
        backend._profile_run = lambda tokens: profiled.append(tokens)

        blocks = backend._determine_available_kv_memory(512, bytes_per_block)
        self.assertEqual(profiled, [512])
        expected_bytes = int(total_mem * 0.85) - (model_weights + peak_activation)
        self.assertEqual(blocks, expected_bytes // bytes_per_block)
        self.assertEqual(backend._peak_activation_bytes, peak_activation)
        self.assertEqual(backend._profiled_kv_memory_bytes, expected_bytes)

        # If utilization leaves less than one block, raise an actionable error.
        backend.gpu_memory_utilization = 0.65
        with self.assertRaisesRegex(RuntimeError, "Not enough GPU memory for KV cache"):
            backend._determine_available_kv_memory(512, bytes_per_block)

    def test_startup_profiling_reserves_piecewise_and_decode_cuda_graph_memory(self):
        gib = 1024**3
        total_mem = 24 * gib
        model_weights = 16 * gib
        peak_activation = 1 * gib
        free_after = total_mem - model_weights
        bytes_per_block = 1024 * 1024

        model_config = SimpleNamespace(
            num_hidden_layers=36,
            hidden_size=4096,
            intermediate_size=12288,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        )
        backend = object.__new__(TorchCausalLMBackend)
        backend.device = SimpleNamespace(type="cuda")
        backend.gpu_memory_utilization = 0.85
        backend.max_num_seqs = 8
        backend.max_model_len = 4096
        backend.max_num_batched_tokens = 512
        backend.kv_block_size = 16
        backend._supports_packed_forward = True
        backend._enable_piecewise_cuda_graph = True
        backend._enable_cuda_graph_decode = True
        cuda_ns = SimpleNamespace(
            empty_cache=lambda: None,
            synchronize=lambda _dev: None,
            reset_peak_memory_stats=lambda _dev: None,
            memory_allocated=lambda _dev: model_weights,
            max_memory_allocated=lambda _dev: model_weights + peak_activation,
            mem_get_info=lambda _dev: (free_after, total_mem),
        )
        backend.torch = SimpleNamespace(cuda=cuda_ns, inference_mode=nullcontext)
        backend._profile_run = lambda _tokens: None

        baseline_blocks = backend._determine_available_kv_memory(512, bytes_per_block)
        cg_bytes = backend._estimate_cudagraph_memory_bytes(model_config, 2)
        self.assertGreater(cg_bytes, 0)
        reserved_blocks = backend._determine_available_kv_memory(
            512, bytes_per_block, cudagraph_memory_bytes=cg_bytes
        )
        self.assertEqual(backend._cudagraph_memory_bytes, cg_bytes)
        self.assertLess(reserved_blocks, baseline_blocks)
        expected_bytes = int(total_mem * 0.85) - (model_weights + peak_activation + cg_bytes)
        self.assertEqual(reserved_blocks, expected_bytes // bytes_per_block)

    def test_torch_backend_requires_scheduler_allocated_block_table(self):
        backend = object.__new__(TorchCausalLMBackend)
        backend._vocab_size = 100
        backend._prev_sampled_tokens = {}
        manager = PagedKVCacheManager(num_blocks=4, block_size=4)
        backend.kv_cache = SimpleNamespace(manager=manager)

        self.assertFalse(hasattr(TorchCausalLMBackend, "prefill_chunk"))
        self.assertFalse(hasattr(TorchCausalLMBackend, "decode_step"))
        self.assertFalse(hasattr(TorchCausalLMBackend, "scheduler_managed_kv"))
        self.assertFalse(hasattr(TorchCausalLMBackend, "release_state"))
        self.assertFalse(hasattr(PagedKVCacheManager, "reserve_batch"))

        unmanaged_row = ScheduledRequestInput([1, 2], None, sample=True, decode=False)
        with self.assertRaisesRegex(RequestBatchError, "missing scheduler-allocated KV block table"):
            backend._validate_managed_rows([unmanaged_row])

        table, _, _ = manager.allocate_slots(None, 2)
        mismatched_row = ScheduledRequestInput(
            [1, 2],
            ScheduledKVState(table),
            sample=True,
            decode=False,
            block_table=table,
            old_token_count=1,
        )
        with self.assertRaisesRegex(RequestBatchError, "does not match scheduled range"):
            backend._validate_managed_rows([mismatched_row])
        manager.release(table)

    def test_single_row_retry_capacity_shortage_keeps_running_request_for_next_step(self):
        # 4 blocks total (block_size=4): r1 and r2 each prefill 1 block (free_blocks == 2),
        # then Step 2 schedules a 2-row decode batch [r1, r2] which fails with OOM and splits
        # into single-row retries [r1] and [r2]. If the pool has 0 free blocks when the 1-row
        # retry allocates, Scheduler must keep running requests RUNNING (for next-step
        # preemption/re-budgeting) instead of failing them.
        from unittest.mock import patch
        from tinyllm.scheduler import Scheduler

        backend = _SchedulerManagedKVBackend(num_blocks=4, block_size=4)
        scheduler = Scheduler(
            backend,
            EngineConfig(
                async_scheduling=False,
                max_num_seqs=2,
                prefill_chunk_size=4,
                enable_prefix_caching=False,
                kv_admission_watermark_blocks=0,
            ),
        )
        self.addCleanup(scheduler.finish_shutdown)

        r1 = scheduler.add_request("abcd", max_tokens=2)
        r2 = scheduler.add_request("efgh", max_tokens=2)
        # Step 1: both prefill 4 tokens (1 block each); 2 free blocks remain.
        self.assertTrue(scheduler.step())
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)
        self.assertEqual((r1.status, r2.status), (RequestStatus.RUNNING, RequestStatus.RUNNING))

        orig_execute = backend.execute_batch
        orig_rollback = scheduler._rollback_scheduled_output
        failed_once = {"done": False}
        pinned = []

        def fail_two_row_decode_once(rows, *, prefill_backend="packed", finished_req_ids=()):
            if not failed_once["done"] and len(rows) == 2:
                failed_once["done"] = True
                raise BackendBatchOutOfMemory("transient device OOM")
            return orig_execute(
                rows, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
            )

        def pin_free_blocks_on_rollback(output):
            orig_rollback(output)
            if not pinned and backend.kv_cache.manager.free_blocks > 0:
                pinned.append(
                    backend.kv_cache.manager.allocate(
                        backend.kv_cache.manager.free_blocks * 4
                    )
                )

        with (
            patch.object(backend, "execute_batch", side_effect=fail_two_row_decode_once),
            patch.object(scheduler, "_rollback_scheduled_output", side_effect=pin_free_blocks_on_rollback),
        ):
            self.assertTrue(scheduler.step())

        # Both running rows hit KVCacheOutOfBlocks during 1-row retry and must stay RUNNING.
        self.assertEqual(r1.status, RequestStatus.RUNNING)
        self.assertEqual(r2.status, RequestStatus.RUNNING)
        self.assertIsNone(r1.error)
        self.assertIsNone(r2.error)

        # Release the temporary pin and verify both requests finish cleanly.
        for tbl in pinned:
            backend.kv_cache.manager.release(tbl)
        while scheduler.step():
            pass
        self.assertEqual(r1.status, RequestStatus.FINISHED)
        self.assertEqual(r2.status, RequestStatus.FINISHED)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)
