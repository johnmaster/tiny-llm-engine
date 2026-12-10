"""Exercise KV capacity admission using the real block allocator on CPU."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tinyllm.config import EngineConfig
from tinyllm.kv_cache import KVBatchCapacityError, PagedKVCacheManager, PrefixMatch
from tinyllm.kv_cache.prefix_cache import _extend_digest
from tinyllm.model_executor import MockBackend
from tinyllm.model_executor.interfaces import (
    BackendBatchOutOfMemory, BackendFatalError, RequestBatchError,
)
from tinyllm.scheduler import Scheduler


class _BlockBackend(MockBackend):
    def __init__(self, num_blocks):
        self.kv_cache = SimpleNamespace(manager=PagedKVCacheManager(num_blocks, block_size=4))

    def prefill_chunk(self, token_chunks, states, prefix_matches, final_chunks, *, prefill_backend="hf"):
        manager = self.kv_cache.manager
        tables = [
            state.block_table if state is not None else getattr(match, "block_table", None)
            for state, match in zip(states, prefix_matches)
        ]
        with manager.reserve_batch((table, len(chunk)) for table, chunk in zip(tables, token_chunks)) as staged:
            return [
                (1 if final else None, SimpleNamespace(block_table=original if original is not None else table))
                for original, table, final in zip(tables, staged, final_chunks)
            ]

    def decode_step(self, tokens, states):
        with self.kv_cache.manager.reserve_batch((state.block_table, 1) for state in states):
            return [(1, state, False) for state in states]

    def release_state(self, state):
        self.kv_cache.manager.release(state.block_table)


class SchedulerAdmissionTest(TestCase):
    def test_stops_on_configured_eos_during_prefill_or_decode(self):
        cases = ((ord("O"), b"O"), ([ord("O"), 0], b"O"), ([0, ord(",")], b"O,"))
        for eos, expected in cases:
            with self.subTest(eos=eos):
                backend = MockBackend()
                backend.eos_token_id = eos
                scheduler = Scheduler(backend)
                req = scheduler.add_request("a", max_tokens=5)

                for _ in expected:
                    scheduler.step()

                self.assertEqual(req.status, "finished")
                self.assertEqual(bytes(req.output_tokens), expected)

    def test_admits_a_small_request_when_the_queue_head_does_not_fit(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=3))
        first = scheduler.add_request("abc", max_tokens=5)
        second = scheduler.add_request("defgh", max_tokens=5)
        third = scheduler.add_request("i", max_tokens=1)

        scheduler.step()
        self.assertEqual((first.status, second.status, third.status), ("running", "waiting", "finished"))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)
        scheduler.step()
        self.assertEqual(second.status, "waiting")

        for _ in range(3):
            scheduler.step()
        self.assertEqual(first.status, "finished")
        scheduler.step()
        self.assertEqual((second.status, third.status), ("running", "finished"))
        for _ in range(4):
            scheduler.step()
        self.assertEqual(second.status, "finished")
        scheduler.clear_prefix_cache()
        self.assertEqual(backend.kv_cache.manager.free_blocks, 3)

    def test_admission_budgets_prompts_and_leaves_room_at_the_watermark(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=3))
        first, second, third = [
            scheduler.add_request(prompt, max_tokens=11) for prompt in ("a", "b", "c")
        ]
        scheduler.step()
        self.assertEqual((first.status, second.status, third.status), ("running", "running", "waiting"))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 1)

    def test_auto_admission_watermark_scales_with_pool_and_respects_override(self):
        cases = (
            (200, None, 2, "waiting"),
            (200, 1, 2, "finished"),
            (200, 0, 1, "finished"),
            (1000, None, 3, "finished"),
        )
        for pool_blocks, watermark, free_blocks, expected in cases:
            with self.subTest(pool_blocks=pool_blocks, watermark=watermark):
                backend = _BlockBackend(num_blocks=pool_blocks)
                scheduler = Scheduler(backend, EngineConfig(
                    max_num_seqs=2, enable_prefix_caching=False,
                    kv_admission_watermark_blocks=watermark,
                ))
                manager = backend.kv_cache.manager
                held = manager.allocate((pool_blocks - free_blocks - 1) * manager.block_size)
                self.addCleanup(manager.release, held)
                first = scheduler.add_request("a", max_tokens=2)
                scheduler.step()
                self.assertEqual(first.status, "running")
                self.assertEqual(manager.free_blocks, free_blocks)

                second = scheduler.add_request("b", max_tokens=1)
                scheduler.step()
                self.assertEqual(second.status, expected)
                scheduler.step()
                self.assertEqual(second.status, "finished")

    def test_limits_bypasses_across_steps_until_the_queue_head_fits(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=3))
        active = scheduler.add_request("a", max_tokens=5)
        head = scheduler.add_request("defgh", max_tokens=5)

        for prompt in ("g", "h"):
            short = scheduler.add_request(prompt, max_tokens=1)
            scheduler.step()
            self.assertEqual(short.status, "finished")
            self.assertEqual(head.status, "waiting")

        short = scheduler.add_request("i", max_tokens=1)
        scheduler.step()
        self.assertEqual(active.status, "running")
        self.assertEqual((head.status, short.status), ("waiting", "waiting"))
        for _ in range(2):
            scheduler.step()
        self.assertEqual(active.status, "finished")
        scheduler.step()
        self.assertEqual((head.status, short.status), ("running", "waiting"))
        for _ in range(5):
            scheduler.step()
        self.assertEqual((head.status, short.status), ("finished", "finished"))

    def test_admission_filters_by_block_budget_and_does_not_extend_the_scan_window(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=4, admission_scan_limit=2))
        active = scheduler.add_request("abc", max_tokens=5)
        head = scheduler.add_request("defghijkl", max_tokens=4)
        inside = scheduler.add_request("g", max_tokens=1)
        outside = scheduler.add_request("h", max_tokens=1)

        with patch.object(scheduler, "_reserve_request", wraps=scheduler._reserve_request) as reserve:
            scheduler.step()
        self.assertEqual([call.args[0] for call in reserve.call_args_list], [active, inside])
        self.assertEqual((head.status, inside.status, outside.status), ("waiting", "finished", "waiting"))
        scheduler.step()
        self.assertEqual(outside.status, "finished")

    def test_admission_bound_counts_idle_cached_pages_once_and_allows_held_hits(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=1))
        manager = backend.kv_cache.manager
        held = manager.allocate(4)
        self.addCleanup(manager.release, held)
        scheduler.prefix_cache.insert(backend.encode("abcd"), held)
        idle = manager.allocate(4)
        scheduler.prefix_cache.insert(backend.encode("wxyz"), idle)
        manager.release(idle)
        uncached = manager.allocate(8)
        self.addCleanup(manager.release, uncached)
        self.assertEqual(manager.free_blocks, 1)
        self.assertEqual(scheduler.prefix_cache.cached_blocks, 2)

        too_large = scheduler.add_request("111122223", max_tokens=1)
        shares_held = scheduler.add_request("abcd5", max_tokens=1)
        with patch.object(scheduler, "_reserve_request", wraps=scheduler._reserve_request) as reserve:
            scheduler.step()

        self.assertEqual([call.args[0] for call in reserve.call_args_list], [shares_held])
        self.assertEqual(too_large.status, "waiting")
        self.assertEqual(shares_held.status, "finished")
        self.assertEqual(shares_held.prefix_cached_tokens, 4)

    def test_deferred_backfill_does_not_move_ahead_of_the_queue_head(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=3))
        active = scheduler.add_request("abc", max_tokens=5)
        head = scheduler.add_request("defgh", max_tokens=5)
        short = scheduler.add_request("g", max_tokens=1)
        original = backend.prefill_chunk

        def prefill(chunks, *args, **kwargs):
            if [ord("g")] in chunks:
                raise KVBatchCapacityError("temporarily out of blocks")
            return original(chunks, *args, **kwargs)

        with patch.object(backend, "prefill_chunk", side_effect=prefill):
            for _ in range(2):
                scheduler.step()
                self.assertEqual((head.status, short.status), ("waiting", "waiting"))

        scheduler.step()
        self.assertEqual(active.status, "running")
        self.assertEqual((head.status, short.status), ("waiting", "waiting"))

    def test_reuses_matched_pages_and_evicts_only_unneeded_cache_pages(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend)
        with patch("tinyllm.kv_cache.prefix_cache._extend_digest", wraps=_extend_digest) as digest:
            first = scheduler.add_request("abcdwxyz!", max_tokens=1)
            self.assertEqual(digest.call_count, 2)
            scheduler.step()
            self.assertEqual(first.status, "finished")
            self.assertEqual(backend.kv_cache.manager.free_blocks, 3)
            self.assertEqual(scheduler.prefix_cache.cached_blocks, 2)
            self.assertEqual(digest.call_count, 2)

            second = scheduler.add_request("abcd0000z", max_tokens=1)
            self.assertEqual(digest.call_count, 4)
            with patch.object(scheduler.prefix_cache, "lookup_hashes",
                              wraps=scheduler.prefix_cache.lookup_hashes) as lookup:
                scheduler.step()
                self.assertEqual(lookup.call_count, 1)
            self.assertEqual(digest.call_count, 4)
        self.assertEqual(second.status, "finished")
        self.assertEqual(second.prefix_cached_tokens, 4)
        self.assertEqual(scheduler.stats()["prefix_cache"]["hits"], 1)
        scheduler.clear_prefix_cache()
        self.assertEqual(backend.kv_cache.manager.free_blocks, 3)

    def test_rejects_requests_that_can_never_fit_the_pool(self):
        scheduler = Scheduler(_BlockBackend(num_blocks=1))
        with self.assertRaisesRegex(ValueError, "total KV block pool capacity"):
            scheduler.add_request("abcd", max_tokens=2)
        request = scheduler.add_request("abcd", max_tokens=1)
        scheduler.step()
        self.assertEqual(request.status, "finished")

    def test_invalid_prefill_row_does_not_fail_its_neighbours(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend)
        original = backend.prefill_chunk

        def prefill(chunks, *args, **kwargs):
            for row, chunk in enumerate(chunks):
                if chunk == [ord("b")]:
                    raise RequestBatchError(row, "invalid token")
            return original(chunks, *args, **kwargs)

        requests = [scheduler.add_request(prompt, max_tokens=1) for prompt in ("a", "b", "c")]
        with patch.object(backend, "prefill_chunk", side_effect=prefill):
            scheduler.step()
        self.assertEqual([req.status for req in requests], ["finished", "failed", "finished"])
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_prefill_result_error_does_not_discard_other_outputs(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend, EngineConfig(kv_admission_watermark_blocks=0))
        first = scheduler.add_request("a", max_tokens=1)
        second = scheduler.add_request("b", max_tokens=1)
        with patch.object(scheduler.prefix_cache, "insert_hashes", side_effect=[ValueError("bad prefix"), None]):
            scheduler.step()
        self.assertEqual((first.status, second.status), ("failed", "finished"))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 2)

    def test_capacity_error_splits_batch_and_defers_unstarted_request(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend, EngineConfig(kv_admission_watermark_blocks=0))
        first = scheduler.add_request("a", max_tokens=1)
        second = scheduler.add_request("b", max_tokens=1)
        original = backend.prefill_chunk

        def prefill(chunks, *args, **kwargs):
            if chunks != [[ord("a")]]:
                raise KVBatchCapacityError("temporarily out of blocks")
            return original(chunks, *args, **kwargs)

        with patch.object(backend, "prefill_chunk", side_effect=prefill):
            scheduler.step()
        self.assertEqual((first.status, second.status), ("finished", "waiting"))
        scheduler.step()
        self.assertEqual(second.status, "finished")

    def test_decode_preempts_the_newest_even_when_it_can_keep_decoding(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(enable_prefix_caching=False))
        request = scheduler.add_request("abcd", max_tokens=2)
        peer = scheduler.add_request("e", max_tokens=3)
        scheduler.step()
        peer_table = peer.state.block_table
        manager = backend.kv_cache.manager
        held = manager.allocate(manager.block_size)
        self.addCleanup(manager.release, held)

        scheduler.step()
        self.assertEqual(request.status, "finished")
        self.assertEqual(peer.status, "waiting")
        self.assertTrue(peer_table.released)
        self.assertEqual(peer.output_tokens, [1])
        scheduler.step()
        for _ in range(2):
            scheduler.step()
        self.assertEqual(peer.status, "finished")
        self.assertEqual(peer.output_tokens, [1, 1, 1])

    def test_decode_preemption_skips_a_newly_admitted_request_without_blocks(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(
            enable_prefix_caching=False, kv_admission_watermark_blocks=0,
        ))
        first = scheduler.add_request("abcd", max_tokens=2)
        peer = scheduler.add_request("efgh", max_tokens=2)
        scheduler.step()
        peer_table = peer.state.block_table
        newcomer = scheduler.add_request("i", max_tokens=1)

        with patch.object(backend, "decode_step", wraps=backend.decode_step) as decode:
            scheduler.step()

        self.assertEqual([len(call.args[1]) for call in decode.call_args_list], [2, 1])
        self.assertEqual((first.status, peer.status, newcomer.status), ("finished", "waiting", "finished"))
        self.assertTrue(peer_table.released)

    def test_decode_retries_the_remaining_rows_as_one_batch(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(enable_prefix_caching=False, max_num_seqs=3))
        requests = [scheduler.add_request(prompt, max_tokens=2) for prompt in ("abcd", "efgh", "ijkl")]
        scheduler.step()
        original = backend.decode_step
        completed_batches = []

        def decode(tokens, states):
            outputs = original(tokens, states)
            completed_batches.append(len(states))
            return outputs

        with patch.object(backend, "decode_step", side_effect=decode) as run:
            scheduler.step()
        self.assertEqual([len(call.args[1]) for call in run.call_args_list], [3, 2])
        self.assertEqual(completed_batches, [2])
        self.assertEqual([req.status for req in requests], ["finished", "finished", "waiting"])

    def test_decode_splits_batch_when_capacity_error_lacks_required_blocks(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend, EngineConfig(
            enable_prefix_caching=False, kv_admission_watermark_blocks=0,
        ))
        has_room = scheduler.add_request("a", max_tokens=3)
        needs_block = scheduler.add_request("bcde", max_tokens=2)
        scheduler.step()
        self.assertEqual(backend.kv_cache.manager.free_blocks, 0)
        decode_step = backend.decode_step

        def decode(tokens, states):
            try:
                return decode_step(tokens, states)
            except KVBatchCapacityError as exc:
                raise KVBatchCapacityError(str(exc)) from exc

        with patch.object(backend, "decode_step", side_effect=decode) as run:
            scheduler.step()

        self.assertEqual([len(call.args[1]) for call in run.call_args_list], [2, 1, 1])
        self.assertEqual((has_room.status, needs_block.status), ("running", "failed"))
        self.assertEqual(has_room.output_tokens, [1, 1])
        scheduler.step()
        self.assertEqual(has_room.status, "finished")

    def test_capacity_stall_preempts_then_replays_the_newest_request(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(enable_prefix_caching=False, prefill_chunk_size=3))
        first = scheduler.add_request("abc", max_tokens=3)
        second = scheduler.add_request("efg", max_tokens=3)
        scheduler.step()
        manager = backend.kv_cache.manager
        original_decode = backend.decode_step

        def decode(tokens, states):
            outputs = original_decode(tokens, states)
            return [(token + 1, state, done) for token, (_, state, done) in zip(tokens, outputs)]

        with patch.object(backend, "decode_step", side_effect=decode) as decode_step:
            scheduler.step()
            self.assertEqual(second.output_tokens, [1, 2])
            released_table = second.state.block_table
            held = manager.allocate(2 * manager.block_size)
            self.addCleanup(manager.release, held)

            scheduler.step()
            self.assertEqual(first.status, "finished")
            self.assertEqual(second.status, "waiting")
            self.assertIsNone(second.state)
            self.assertTrue(released_table.released)
            self.assertFalse(second.ready.is_set())

            stats = scheduler.stats()
            self.assertEqual(stats["kv_blocked"], 0)
            self.assertEqual(stats["kv_blocked_events"], 0)
            self.assertEqual(stats["preemption_count"], 1)
            self.assertEqual(stats["replay_count"], 0)
            with patch.object(backend, "prefill_chunk", wraps=backend.prefill_chunk) as prefill:
                scheduler.step()
                self.assertEqual(scheduler.stats()["replay_count"], 1)
                scheduler.step()
                self.assertEqual(scheduler.stats()["replay_count"], 1)
            self.assertEqual([call.args[0] for call in prefill.call_args_list], [[list(b"efg")], [[1]]])
            self.assertEqual([call.args[3] for call in prefill.call_args_list], [[False], [False]])
            self.assertEqual(second.output_tokens, [1, 2])
            self.assertEqual(second.state.block_table.token_count, 4)

            scheduler.step()
            self.assertEqual(decode_step.call_args.args[0], [2])
        self.assertEqual(second.status, "finished")
        self.assertEqual(first.output_tokens, second.output_tokens)
        self.assertEqual(second.output_tokens, [1, 2, 3])
        self.assertEqual(manager.free_blocks, 2)

    def test_preempted_partial_prefill_restarts_from_the_prompt(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(
            enable_prefix_caching=False, prefill_chunk_size=4, kv_admission_watermark_blocks=0,
        ))
        first = scheduler.add_request("abcdef", max_tokens=1)
        second = scheduler.add_request("ghijkl", max_tokens=1)
        scheduler.step()
        manager = backend.kv_cache.manager
        held = manager.allocate(2 * manager.block_size)
        self.addCleanup(manager.release, held)

        scheduler.step()
        self.assertEqual(second.status, "waiting")
        self.assertEqual(second.prefill_cursor, 0)
        self.assertEqual(second.output_tokens, [])
        stats = scheduler.stats()
        self.assertEqual(stats["preemption_count"], 1)
        self.assertEqual(stats["kv_blocked"], 1)
        self.assertEqual(stats["kv_blocked_events"], 2)
        scheduler.step()
        self.assertEqual(first.status, "finished")
        scheduler.step()
        self.assertEqual(second.prefill_cursor, 4)
        scheduler.step()
        self.assertEqual(second.status, "finished")
        self.assertEqual(second.output_tokens, [1])
        stats = scheduler.stats()
        self.assertEqual(stats["replay_count"], 0)
        self.assertEqual(stats["kv_blocked"], 0)
        self.assertEqual(stats["kv_blocked_events"], 2)

    def test_decode_reuses_idle_cached_pages_without_preempting(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend)
        request = scheduler.add_request("abcd", max_tokens=2)
        scheduler.step()
        manager = backend.kv_cache.manager
        table = manager.allocate(manager.block_size)
        scheduler.prefix_cache.insert(backend.encode("efgh"), table)
        manager.release(table)

        scheduler.step()
        self.assertEqual(request.status, "finished")
        self.assertEqual(request.output_tokens, [1, 1])
        self.assertEqual(scheduler.stats()["preemption_count"], 0)
        self.assertEqual(scheduler.stats()["prefix_cache"]["cached_blocks"], 1)

    def test_prefill_oom_splits_batch_and_reduces_only_the_affected_chunk_limit(self):
        backend = _BlockBackend(num_blocks=6)
        scheduler = Scheduler(backend, EngineConfig(prefill_chunk_size=4))
        long = scheduler.add_request("aaaaa", max_tokens=1)
        short = scheduler.add_request("b", max_tokens=1)
        too_large = scheduler.add_request("c", max_tokens=1)
        original = backend.prefill_chunk

        def prefill(chunks, *args, **kwargs):
            if len(chunks) > 1 or len(chunks[0]) > 2 or chunks[0] == [ord("c")]:
                raise BackendBatchOutOfMemory("prefill ran out of memory")
            return original(chunks, *args, **kwargs)

        with patch.object(backend, "prefill_chunk", side_effect=prefill):
            scheduler.step()
            self.assertEqual((long.status, short.status, too_large.status), ("running", "finished", "failed"))
            self.assertEqual(long.prefill_cursor, 2)
            self.assertEqual(long.output_tokens, [])
            for _ in range(2):
                scheduler.step()
        self.assertEqual(long.status, "finished")
        self.assertEqual(long.prefill_chunks, 3)
        self.assertEqual(too_large.prefill_cursor, 0)
        subsequent = scheduler.add_request("z", max_tokens=1)
        scheduler.step()
        self.assertEqual(subsequent.status, "finished")

    def test_prefill_chunk_limit_recovers_after_full_size_chunks_succeed(self):
        backend = _BlockBackend(num_blocks=12)
        scheduler = Scheduler(backend, EngineConfig(prefill_chunk_size=8))
        request = scheduler.add_request("a" * 35, max_tokens=1)
        original = backend.prefill_chunk
        memory_limit = 2
        attempted = []

        def prefill(chunks, *args, **kwargs):
            size = len(chunks[0])
            attempted.append(size)
            if size > memory_limit:
                raise BackendBatchOutOfMemory("prefill ran out of memory")
            return original(chunks, *args, **kwargs)

        with patch.object(backend, "prefill_chunk", side_effect=prefill):
            for _ in range(4):
                scheduler.step()
            self.assertEqual(request.prefill_cursor, 8)
            self.assertEqual(attempted, [8, 4, 2, 2, 2, 4, 2])

            memory_limit = 8
            for _ in range(7):
                scheduler.step()
        self.assertEqual(attempted[7:], [2, 2, 4, 4, 4, 8, 3])
        self.assertEqual(request.status, "finished")
        self.assertIsNone(request._prefill_chunk_limit)

    def test_requeued_prefill_uses_the_default_chunk_limit(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend, EngineConfig(prefill_chunk_size=4))
        request = scheduler.add_request("abcd", max_tokens=1)
        request._admission_bypasses = 2
        original = backend.prefill_chunk
        with patch.object(backend, "prefill_chunk", side_effect=[
            BackendBatchOutOfMemory("prefill ran out of memory"),
            KVBatchCapacityError("temporarily out of blocks"),
        ]):
            scheduler.step()
        self.assertEqual(request.status, "waiting")
        self.assertEqual(request._admission_bypasses, 0)
        self.assertIsNone(request._prefill_chunk_limit)
        self.assertEqual(request._prefill_full_chunk_streak, 0)

        with patch.object(backend, "prefill_chunk", wraps=original) as prefill:
            scheduler.step()
        prefill.assert_called_once_with(
            [list(b"abcd")], [None], [PrefixMatch(0, None)], [True], prefill_backend="hf",
        )
        self.assertEqual(request.status, "finished")

    def test_fatal_decode_stops_backend_and_wakes_waiting_requests(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=2))
        first = scheduler.add_request("a", max_tokens=2)
        scheduler.step()
        prefilling = scheduler.add_request("b", max_tokens=1)
        queued = scheduler.add_request("c", max_tokens=1)
        with patch.object(backend, "decode_step", side_effect=BackendFatalError("device failure")), patch.object(
            backend, "prefill_chunk", wraps=backend.prefill_chunk,
        ) as prefill:
            scheduler.step()
            prefill.assert_not_called()
        for req in (first, prefilling, queued):
            self.assertEqual(req.status, "failed")
            self.assertTrue(req.ready.is_set())
        with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
            scheduler.add_request("d", max_tokens=1)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 3)
