"""Tests for vLLM-style AsyncScheduler, batch_queue overlap, and placeholder handling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tinyllm.config import EngineConfig
from tinyllm.core import RequestStatus
from tinyllm.engine import LLMEngine
from tinyllm.kv_cache import KVCacheOutOfBlocks, PagedKVCacheManager
from tests.unit.fake_backend import FakeBackend
from tinyllm.model_executor.interfaces import (
    PLACEHOLDER_TOKEN_ID,
    BackendBatchOutOfMemory,
    BackendFatalError,
    ScheduledRequestInput,
    RequestBatchError,
    ScheduledKVState,
    is_eos_token,
)
from tinyllm.scheduler import AsyncScheduler, Scheduler


class _DeferredOutput:
    """Async batch handle that tracks when D2H ``get_output`` is actually awaited."""

    def __init__(
        self,
        outputs: list[tuple[int | None, ScheduledKVState | None, bool]],
        on_resolve=None,
    ) -> None:
        self._outputs = outputs
        self.states: list[ScheduledKVState | None] = [state for _, state, _ in outputs]
        self.resolved = False
        self._on_resolve = on_resolve

    def get_output(self) -> list[tuple[int | None, ScheduledKVState | None, bool]]:
        if not self.resolved:
            self.resolved = True
            if self._on_resolve is not None:
                self._on_resolve()
        return self._outputs


class _AsyncBlockBackend(FakeBackend):
    """Deterministic KV-backed async backend that records launch vs D2H sync order."""

    def __init__(
        self,
        num_blocks: int,
        *,
        block_size: int = 4,
        eos_token_id: int | Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.eos_token_id = eos_token_id
        self.kv_cache = SimpleNamespace(
            manager=PagedKVCacheManager(num_blocks, block_size=block_size)
        )
        self.events: list[tuple[str, int]] = []
        self.launched_rows: list[list[ScheduledRequestInput]] = []
        self._launch_seq = 0
        self._next_token_fn = None

    def _sample_next_token(self, tokens: Sequence[int], table) -> int:
        if self._next_token_fn is not None:
            return self._next_token_fn(tokens, table)
        return (int(tokens[-1]) + 1) % 250 + 1

    def execute_batch(self, rows, *, prefill_backend="packed", finished_req_ids=()):
        self.clear_prev_sampled(tuple(finished_req_ids))
        results = []
        for row in rows:
            table = row.block_table
            assert table is not None
            state = row.state if row.state is not None else ScheduledKVState(table)
            if row.sample:
                token = self._sample_next_token(row.tokens, table)
                done = is_eos_token(token, self.eos_token_id)
            else:
                token, done = None, False
            results.append((token, state, done))
        return results

    def execute_batch_async(self, rows, *, prefill_backend="packed", finished_req_ids=()):
        self._launch_seq += 1
        seq = self._launch_seq
        self.events.append(("launch", seq))
        self.launched_rows.append(list(rows))
        self.clear_prev_sampled(tuple(finished_req_ids))

        prev_tokens = self._prev_sampled_map()
        resolved = []
        for row in rows:
            if row.placeholder_input:
                if row.request_id not in prev_tokens:
                    raise RequestBatchError(0, f"missing placeholder token for {row.request_id}")
                resolved.append(
                    replace(row, tokens=[prev_tokens[row.request_id]], placeholder_input=False)
                )
            else:
                resolved.append(row)
        outputs = self.execute_batch(
            resolved, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
        )
        for row, (token, _, _) in zip(rows, outputs):
            if row.request_id and token is not None:
                prev_tokens[row.request_id] = token
        return _DeferredOutput(outputs, on_resolve=lambda: self.events.append(("sync", seq)))


class _SyncOnlyBackend:
    """Minimal backend without execute_batch_async to verify sync fallback."""

    eos_token_id = None

    def encode(self, prompt: str) -> list[int]:
        return list(prompt.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")

    def execute_batch(self, rows, *, prefill_backend="packed", finished_req_ids=()):
        return [(ord("X") if row.sample else None, None, False) for row in rows]


class AsyncSchedulerTest(TestCase):
    def test_engine_overlaps_next_step_launch_before_syncing_previous_output(self):
        backend = _AsyncBlockBackend(num_blocks=8)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True, max_num_seqs=2))
        self.addCleanup(engine.shutdown)
        self.assertIsInstance(engine._scheduler, AsyncScheduler)
        self.assertEqual(engine._batch_queue_size, 2)

        req = engine._scheduler.add_request("abc", max_tokens=4)
        # Step 1 launches prefill and returns without syncing.
        self.assertTrue(engine.step())
        self.assertEqual(backend.events, [("launch", 1)])
        self.assertEqual(req.output_tokens, [])
        self.assertEqual(req.num_output_placeholders, 1)

        # Step 2 launches decode with placeholder -1 BEFORE syncing Step 1!
        self.assertTrue(engine.step())
        self.assertEqual(backend.events, [("launch", 1), ("launch", 2), ("sync", 1)])
        self.assertTrue(backend.launched_rows[1][0].placeholder_input)
        self.assertEqual(list(backend.launched_rows[1][0].tokens), [PLACEHOLDER_TOKEN_ID])
        self.assertEqual(len(req.output_tokens), 1)
        self.assertEqual(req.num_output_placeholders, 1)

        # Drain remaining steps.
        while engine.step():
            pass

        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(len(req.output_tokens), 4)
        self.assertEqual(req.num_output_placeholders, 0)
        self.assertEqual(req.num_in_flight_tokens, 0)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 8)
        # Exactly 4 model launches for max_tokens=4 (no extra wasted decode step).
        self.assertEqual(len(backend.launched_rows), 4)

    def test_async_and_sync_engines_produce_identical_outputs(self):
        prompts = [
            ("hello world", 5, 0),
            ("hello world again", 4, 0),
            ("short", 1, 0),
            ("chunked prefill test prompt!", 6, 0),
        ]
        results_by_mode = {}
        for async_mode in (False, True):
            backend = _AsyncBlockBackend(num_blocks=32, block_size=4)
            engine = LLMEngine(
                backend,
                EngineConfig(
                    async_scheduling=async_mode,
                    max_num_seqs=3,
                    max_num_batched_tokens=12,
                    prefill_chunk_size=6,
                    enable_prefix_caching=True,
                ),
            )
            try:
                reqs = [
                    engine._scheduler.add_request(p, max_tokens=m, priority=prio)
                    for p, m, prio in prompts
                ]
                while engine.step():
                    pass
                for req in reqs:
                    self.assertEqual(req.status, RequestStatus.FINISHED)
                self.assertEqual(backend.kv_cache.manager.free_blocks, 32)
                results_by_mode[async_mode] = [req.output_tokens for req in reqs]
            finally:
                engine.shutdown()

        self.assertEqual(results_by_mode[True], results_by_mode[False])

    def test_max_tokens_one_does_not_launch_extra_speculative_decode(self):
        backend = _AsyncBlockBackend(num_blocks=4)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True))
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abcd", max_tokens=1)
        while engine.step():
            pass

        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(len(req.output_tokens), 1)
        self.assertEqual(len(backend.launched_rows), 1)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_early_eos_discards_speculative_next_step_and_frees_all_blocks(self):
        backend = _AsyncBlockBackend(num_blocks=4, eos_token_id=99)
        tokens_to_emit = iter([99, 100])
        backend._next_token_fn = lambda _toks, _tbl: next(tokens_to_emit)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True))
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abc", max_tokens=5)
        # Step 1 launches prefill (will sample EOS=99).
        self.assertTrue(engine.step())
        # Step 2 speculatively launches decode before Step 1's EOS arrives, then syncs Step 1.
        self.assertTrue(engine.step())
        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(req.output_tokens, [99])
        # All KV blocks (including Step 2's appended slot) were released on finish.
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

        # Step 3 drains Step 2's discarded speculative output without mutating req.
        self.assertTrue(engine.step())
        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(req.output_tokens, [99])
        self.assertEqual(req.num_in_flight_tokens, 0)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)
        self.assertFalse(engine.step())

    def test_preemption_during_in_flight_step_delivers_stale_output_and_replays(self):
        # 2 blocks of size 4: req1 ("abcd") takes 1 block, req2 ("efgh") takes 1 block.
        # On Step 2 both need a 2nd block, so req2 is preempted while Step 1 is still in flight.
        backend = _AsyncBlockBackend(num_blocks=2, block_size=4)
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

        # Step 1: both prefill in one batch (2 blocks used, 0 free). Not synced yet.
        self.assertTrue(engine.step())
        self.assertEqual((req1.num_in_flight_tokens, req2.num_in_flight_tokens), (4, 4))
        self.assertEqual((req1.num_output_placeholders, req2.num_output_placeholders), (1, 1))

        # Step 2: req1 needs a new block -> preempts req2 while Step 1 is still in flight!
        # Step 2 launches decode for req1, then syncs Step 1 (stale delivery for req2).
        self.assertTrue(engine.step())
        self.assertEqual(req2.status, RequestStatus.PREEMPTED)
        self.assertEqual(req2.num_output_placeholders, 0)
        self.assertEqual(req2.num_stale_output_tokens, 0)
        # Step 1's valid sampled token was still preserved on req2!
        self.assertEqual(len(req2.output_tokens), 1)
        self.assertEqual(engine.stats()["preemption_count"], 1)

        while engine.step():
            pass

        self.assertEqual((req1.status, req2.status), (RequestStatus.FINISHED, RequestStatus.FINISHED))
        self.assertEqual((len(req1.output_tokens), len(req2.output_tokens)), (2, 2))
        self.assertEqual(engine.stats()["replay_count"], 1)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)

    def test_stale_output_reaching_eos_finishes_preempted_request(self):
        backend = _AsyncBlockBackend(num_blocks=2, block_size=4, eos_token_id=77)
        # req1 gets non-EOS 10, req2 gets EOS 77 during Step 1.
        backend._next_token_fn = lambda toks, _tbl: 77 if toks[0] == ord("e") else 10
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
        req2 = engine._scheduler.add_request("efgh", max_tokens=3)

        self.assertTrue(engine.step())
        # Step 2 preempts req2, launches req1 decode, then syncs Step 1 where req2 hit EOS!
        self.assertTrue(engine.step())
        self.assertEqual(req2.status, RequestStatus.FINISHED)
        self.assertEqual(req2.output_tokens, [77])
        self.assertTrue(req2.ready.is_set())
        self.assertEqual(engine.stats()["waiting"], 0)

        while engine.step():
            pass
        self.assertEqual(req1.status, RequestStatus.FINISHED)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)

    def test_prefix_cache_skips_in_flight_and_placeholder_blocks_until_confirmed(self):
        backend = _AsyncBlockBackend(num_blocks=6, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(
                async_scheduling=True,
                prefill_chunk_size=4,
                enable_prefix_caching=True,
            ),
        )
        self.addCleanup(engine.shutdown)

        req1 = engine._scheduler.add_request("abcdefgh", max_tokens=2)
        # Step 1 launches chunk 1 ("abcd"), still in flight -> nothing cached yet.
        self.assertTrue(engine.step())
        self.assertEqual(engine._scheduler.prefix_cache.cached_blocks, 0)

        # Step 2 launches chunk 2 ("efgh"), then syncs chunk 1 -> only block 0 ("abcd") cached!
        self.assertTrue(engine.step())
        self.assertEqual(engine._scheduler.prefix_cache.cached_blocks, 1)

        # Step 3 launches decode (placeholder), then syncs chunk 2 -> block 1 ("efgh") cached!
        self.assertTrue(engine.step())
        self.assertEqual(engine._scheduler.prefix_cache.cached_blocks, 2)

        while engine.step():
            pass
        self.assertEqual(req1.status, RequestStatus.FINISHED)

        # A follow-up request with the same prefix should hit both cached blocks.
        req2 = engine._scheduler.add_request("abcdefgh!", max_tokens=1)
        while engine.step():
            pass
        self.assertEqual(req2.status, RequestStatus.FINISHED)
        self.assertEqual(req2.prefix_cached_tokens, 8)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 6)

    def test_cancel_while_two_batches_in_flight_releases_blocks_cleanly(self):
        backend = _AsyncBlockBackend(num_blocks=4)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True))
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abc", max_tokens=5)
        self.assertTrue(engine.step())  # launches Step 1
        engine.cancel(req)
        self.assertEqual(req.status, RequestStatus.CANCELLED)
        self.assertFalse(req.ready.is_set())

        while engine.step():
            pass
        self.assertTrue(req.ready.is_set())
        self.assertEqual(req.status, RequestStatus.CANCELLED)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_retryable_launch_error_drains_earlier_batch_in_fifo_order(self):
        backend = _AsyncBlockBackend(num_blocks=8, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(
                async_scheduling=True,
                prefill_chunk_size=4,
                max_num_seqs=2,
            ),
        )
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abcdefgh", max_tokens=2)
        # Step 1 launches chunk 1 ("abcd"), stays in batch_queue.
        self.assertTrue(engine.step())
        self.assertEqual(len(engine._batch_queue), 1)

        # Inject a transient OOM on Step 2's async launch of chunk 2 ("efgh").
        original_async = backend.execute_batch_async
        fail_once = {"triggered": False}

        def oom_once(rows, **kwargs):
            if not fail_once["triggered"]:
                fail_once["triggered"] = True
                raise BackendBatchOutOfMemory("simulated OOM on chunk 2")
            return original_async(rows, **kwargs)

        backend.execute_batch_async = oom_once
        # Step 2 must drain Step 1 FIRST, then recover chunk 2 by halving chunk limit to 2.
        self.assertTrue(engine.step())
        self.assertEqual(len(engine._batch_queue), 0)
        self.assertEqual(req.num_computed_tokens, 6)

        while engine.step():
            pass
        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(len(req.output_tokens), 2)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 8)

    def test_invalid_row_error_during_async_launch_fails_only_bad_row(self):
        backend = _AsyncBlockBackend(num_blocks=8)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True, max_num_seqs=2))
        self.addCleanup(engine.shutdown)

        good = engine._scheduler.add_request("a", max_tokens=2)
        bad = engine._scheduler.add_request("b", max_tokens=2)
        original_async = backend.execute_batch_async

        def fail_bad(rows, **kwargs):
            for idx, row in enumerate(rows):
                if list(row.tokens) == [ord("b")]:
                    raise RequestBatchError(idx, "bad row")
            return original_async(rows, **kwargs)

        backend.execute_batch_async = fail_bad
        while engine.step():
            pass

        self.assertEqual(good.status, RequestStatus.FINISHED)
        self.assertEqual(bad.status, RequestStatus.FAILED)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 8)

    def test_oom_during_async_launch_drains_and_defers_unstarted_row(self):
        backend = _AsyncBlockBackend(num_blocks=4, block_size=4)
        engine = LLMEngine(
            backend,
            EngineConfig(
                async_scheduling=True,
                kv_admission_watermark_blocks=0,
                max_num_seqs=2,
            ),
        )
        self.addCleanup(engine.shutdown)

        first = engine._scheduler.add_request("a", max_tokens=2)
        # Step 1 launches prefill for first, stays in batch_queue.
        self.assertTrue(engine.step())
        second = engine._scheduler.add_request("b", max_tokens=1)

        original_execute = backend.execute_batch
        orig_alloc = backend.kv_cache.manager.allocate_slots
        fail_second = {"triggered": False, "deferred": False}

        def fail_once(rows, **kwargs):
            if not fail_second["triggered"] and any(list(r.tokens) == [ord("b")] for r in rows):
                fail_second["triggered"] = True
                raise BackendBatchOutOfMemory("transient device OOM")
            return original_execute(rows, **kwargs)

        def fail_second_retry_alloc(table, count):
            if fail_second["triggered"] and not fail_second["deferred"] and table is None:
                fail_second["deferred"] = True
                raise KVCacheOutOfBlocks("temporarily out of blocks")
            return orig_alloc(table, count)

        backend.execute_batch = fail_once
        backend.kv_cache.manager.allocate_slots = fail_second_retry_alloc
        while engine.step():
            pass

        self.assertTrue(fail_second["deferred"])
        self.assertEqual((first.status, second.status), (RequestStatus.FINISHED, RequestStatus.FINISHED))
        self.assertEqual((len(first.output_tokens), len(second.output_tokens)), (2, 1))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_fatal_error_in_async_get_output_stops_engine(self):
        backend = _AsyncBlockBackend(num_blocks=4)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True))
        self.addCleanup(engine.shutdown)

        req = engine._scheduler.add_request("abc", max_tokens=1)
        original_async = backend.execute_batch_async

        def fatal_on_sync(rows, **kwargs):
            out = original_async(rows, **kwargs)

            def boom():
                raise BackendFatalError("device assert")

            out.get_output = boom
            return out

        backend.execute_batch_async = fatal_on_sync
        while engine.step():
            pass

        self.assertEqual(req.status, RequestStatus.FAILED)
        self.assertTrue(req.ready.is_set())
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)
        with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
            engine._scheduler.add_request("z", max_tokens=1)

    def test_shutdown_drains_in_flight_batch_queue_and_frees_blocks(self):
        backend = _AsyncBlockBackend(num_blocks=4)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True))

        req = engine._scheduler.add_request("abc", max_tokens=4)
        self.assertTrue(engine.step())
        self.assertEqual(len(engine._batch_queue), 1)

        engine.shutdown()
        self.assertEqual(len(engine._batch_queue), 0)
        self.assertEqual(req.status, RequestStatus.CANCELLED)
        self.assertTrue(req.ready.is_set())
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_sync_only_backend_falls_back_to_sync_scheduler(self):
        engine = LLMEngine(_SyncOnlyBackend(), EngineConfig(async_scheduling=True))
        self.addCleanup(engine.shutdown)

        self.assertFalse(engine.async_scheduling)
        self.assertIs(type(engine._scheduler), Scheduler)
        self.assertIsNone(engine._batch_queue)

        req = engine.generate("hi", max_tokens=3)
        self.assertEqual(req.status, RequestStatus.FINISHED)
        self.assertEqual(req.output_tokens, [ord("X")] * 3)

    def test_threaded_engine_generate_with_async_scheduling(self):
        backend = _AsyncBlockBackend(num_blocks=16)
        engine = LLMEngine(backend, EngineConfig(async_scheduling=True, max_num_seqs=4))
        try:
            reqs = [engine.submit(f"prompt-{i}", max_tokens=6) for i in range(4)]
            for req in reqs:
                self.assertTrue(engine.wait(req, timeout=5.0))
                self.assertEqual(req.status, RequestStatus.FINISHED)
                self.assertEqual(len(req.output_tokens), 6)
            self.assertEqual(backend.kv_cache.manager.free_blocks, 16)
        finally:
            engine.shutdown()
