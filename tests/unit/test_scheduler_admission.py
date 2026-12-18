"""Exercise KV capacity admission using the real block allocator on CPU."""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tinyllm.config import EngineConfig
from tinyllm.kv_cache import KVCacheOutOfBlocks, PagedKVCacheManager, PrefixMatch
from tinyllm.kv_cache.prefix_cache import _extend_digest
from tests.unit.fake_backend import FakeBackend
from tinyllm.model_executor.interfaces import (
    BackendBatchOutOfMemory, BackendFatalError, RequestBatchError,
)
from tinyllm.scheduler import Scheduler


class _BlockBackend(FakeBackend):
    def __init__(self, num_blocks):
        super().__init__()
        self.kv_cache = SimpleNamespace(manager=PagedKVCacheManager(num_blocks, block_size=4))

    def execute_batch(self, rows, *, prefill_backend="hf", finished_req_ids=()):
        if any(row.decode for row in rows) and not all(row.decode for row in rows):
            results = self.prefill_chunk(
                [row.tokens for row in rows], [row.state for row in rows],
                [row.sample for row in rows],
                prefill_backend=prefill_backend,
            )
            return [(token, state, False) for token, state in results]
        return super().execute_batch(
            rows, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
        )

    def prefill_chunk(self, token_chunks, states, final_chunks, *, prefill_backend="hf"):
        return [
            (1 if final else None, state)
            for state, final in zip(states, final_chunks)
        ]

    def decode_step(self, tokens, states):
        return [(1, state, False) for state in states]


class SchedulerAdmissionTest(TestCase):
    def test_async_scheduler_overlaps_prefill_and_decode_via_placeholders(self):
        backend = _BlockBackend(num_blocks=4)
        from tinyllm.scheduler import AsyncScheduler

        scheduler = AsyncScheduler(backend, EngineConfig(prefill_chunk_size=2))
        self.addCleanup(scheduler.finish_shutdown)
        req = scheduler.add_request("abc", max_tokens=2)

        out1 = scheduler.schedule()
        self.assertEqual([list(row.tokens) for row in out1.rows], [list(b"ab")])
        self.assertEqual((req.num_computed_tokens, req.num_output_placeholders), (2, 0))
        async1 = scheduler.launch_batch_async(out1)
        self.assertIsNotNone(async1)

        # Schedule and launch chunk 2 while chunk 1 is still in flight.
        out2 = scheduler.schedule()
        self.assertEqual([list(row.tokens) for row in out2.rows], [list(b"c")])
        self.assertEqual((req.num_computed_tokens, req.num_output_placeholders), (3, 1))
        async2 = scheduler.launch_batch_async(out2)
        self.assertIsNotNone(async2)

        scheduler.finish_batch_async(out1, async1)
        self.assertEqual(req.output_tokens, [])

        # Schedule and launch decode with placeholder token while chunk 2 is still in flight.
        out3 = scheduler.schedule()
        self.assertEqual(len(out3.rows), 1)
        self.assertTrue(out3.rows[0].placeholder_input)
        self.assertEqual(list(out3.rows[0].tokens), [-1])
        self.assertEqual((req.num_computed_tokens, req.num_output_placeholders), (4, 2))
        async3 = scheduler.launch_batch_async(out3)
        self.assertIsNotNone(async3)

        # max_tokens == 2 is already covered by placeholders, so no extra step is scheduled.
        self.assertTrue(scheduler.schedule().is_empty)

        scheduler.finish_batch_async(out2, async2)
        self.assertEqual((req.status, req.output_tokens, req.num_output_placeholders), ("running", [1], 1))
        scheduler.finish_batch_async(out3, async3)
        self.assertEqual((req.status, req.output_tokens, req.num_output_placeholders), ("finished", [1, 1], 0))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 4)

    def test_async_scheduler_replans_when_eos_releases_token_budget(self):
        backend = _BlockBackend(num_blocks=4)
        backend.eos_token_id = 1
        scheduler = Scheduler(backend, EngineConfig(
            async_scheduling=True, max_num_seqs=2, max_num_batched_tokens=2,
        ))
        self.addCleanup(scheduler.finish_shutdown)
        short = scheduler.add_request("a", max_tokens=2)
        long = scheduler.add_request("bcdef", max_tokens=2)

        scheduler.step()
        self.assertEqual((short.status, long.num_computed_tokens), ("finished", 1))
        scheduler.step()
        self.assertEqual(long.num_computed_tokens, 3)
        scheduler.step()
        self.assertEqual((long.status, long.output_tokens), ("finished", [1]))

    def test_stops_on_configured_eos_during_prefill_or_decode(self):
        cases = ((ord("O"), b"O"), ([ord("O"), 0], b"O"), ([0, ord(",")], b"O,"))
        for eos, expected in cases:
            with self.subTest(eos=eos):
                backend = FakeBackend()
                backend.eos_token_id = eos
                scheduler = Scheduler(backend)
                req = scheduler.add_request("a", max_tokens=5)

                for _ in expected:
                    scheduler.step()

                self.assertEqual(req.status, "finished")
                self.assertEqual(bytes(req.output_tokens), expected)

    def test_schedules_prompt_and_generated_tokens_in_one_batch(self):
        backend = _BlockBackend(num_blocks=8)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=2, max_num_batched_tokens=3, prefill_chunk_size=2,
        ))
        short = scheduler.add_request("a", max_tokens=3)
        scheduler.step()
        long = scheduler.add_request("bcdef", max_tokens=1)

        with patch.object(backend, "execute_batch", wraps=backend.execute_batch) as execute:
            scheduler.step()

        execute.assert_called_once()
        rows = execute.call_args.args[0]
        self.assertEqual([row.tokens for row in rows], [[1], list(b"bc")])
        self.assertEqual([row.sample for row in rows], [True, False])
        self.assertEqual((short.num_computed_tokens, long.num_computed_tokens), (2, 2))
        self.assertEqual(short.output_tokens, [1, 1])
        self.assertEqual(long.output_tokens, [])
        self.assertEqual(short.state.block_table.token_count, 2)
        self.assertEqual(long.state.block_table.token_count, 2)

    def test_running_prefills_leave_token_budget_for_a_later_decode(self):
        for async_scheduling in (False, True):
            with self.subTest(async_scheduling=async_scheduling):
                backend = _BlockBackend(num_blocks=16)
                config = EngineConfig(
                    max_num_seqs=3, max_num_batched_tokens=4, prefill_chunk_size=2,
                    async_scheduling=async_scheduling,
                )
                scheduler = Scheduler(backend, config)
                self.addCleanup(scheduler.finish_shutdown)
                first = scheduler.add_request("abcdefgh", max_tokens=1)
                second = scheduler.add_request("ijklmnop", max_tokens=1)
                decode = scheduler.add_request("z", max_tokens=3)

                # Give the initial batch room to admit all three requests in this order.
                with patch.object(scheduler, "config", replace(config, max_num_batched_tokens=5)):
                    scheduler.step()
                self.assertEqual((first.num_computed_tokens, second.num_computed_tokens, decode.output_tokens),
                                 (2, 2, [1]))

                with patch.object(backend, "execute_batch", wraps=backend.execute_batch) as execute:
                    scheduler.step()
                execute.assert_called_once()
                rows = execute.call_args.args[0]
                self.assertEqual([len(row.tokens) for row in rows], [2, 1, 1])
                self.assertTrue(rows[-1].decode)
                self.assertEqual(decode.output_tokens, [1, 1])

                scheduler.step()
                self.assertEqual((first.num_computed_tokens, second.num_computed_tokens), (6, 4))
                self.assertEqual((decode.status, decode.output_tokens), ("finished", [1, 1, 1]))

    def test_computed_generated_tokens_extend_the_reusable_prefix(self):
        scheduler = Scheduler(_BlockBackend(num_blocks=3))
        first = scheduler.add_request("abc", max_tokens=2)
        scheduler.step()
        self.assertEqual(scheduler.prefix_cache.cached_blocks, 0)
        scheduler.step()
        self.assertEqual(first.status, "finished")
        self.assertEqual(scheduler.prefix_cache.cached_blocks, 1)

        second = scheduler.add_request("abc" + chr(first.output_tokens[0]) + "z", max_tokens=1)
        scheduler.step()
        self.assertEqual(second.status, "finished")
        self.assertEqual(second.prefix_cached_tokens, 4)

    def test_fcfs_keeps_a_smaller_request_behind_a_blocked_head(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend)
        active = scheduler.add_request("abc", max_tokens=5)
        head = scheduler.add_request("defgh", max_tokens=5)
        short = scheduler.add_request("i", max_tokens=1)

        scheduler.step()
        self.assertEqual((active.status, head.status, short.status), ("running", "waiting", "waiting"))
        for _ in range(4):
            scheduler.step()
        self.assertEqual((active.status, head.status, short.status), ("finished", "waiting", "waiting"))
        scheduler.step()
        self.assertEqual((head.status, short.status), ("running", "waiting"))

    def test_admission_budgets_prompts_and_leaves_room_at_the_watermark(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=3))
        first, second, third = [
            scheduler.add_request(prompt, max_tokens=11) for prompt in ("a", "b", "c")
        ]
        scheduler.step()
        self.assertEqual((first.status, second.status, third.status), ("running", "running", "waiting"))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 1)

    def test_admitted_chunked_prompts_only_reserve_their_current_chunks(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=2, prefill_chunk_size=4, kv_admission_watermark_blocks=0,
        ))
        first = scheduler.add_request("abcdefgh", max_tokens=1)
        second = scheduler.add_request("ijklmnop", max_tokens=1)

        scheduler.step()

        self.assertEqual((first.prefill_cursor, second.prefill_cursor), (4, 4))
        self.assertEqual(backend.kv_cache.manager.free_blocks, 1)

    def test_running_prompt_reserves_only_its_scheduled_chunk_at_admission(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=2, prefill_chunk_size=4, kv_admission_watermark_blocks=0,
        ))
        first = scheduler.add_request("abcdefghijkl", max_tokens=1)
        scheduler.step()
        second = scheduler.add_request("mnop", max_tokens=1)

        scheduler.step()

        self.assertEqual(first.prefill_cursor, 8)
        self.assertEqual(second.status, "finished")

    def test_full_input_fit_check_can_be_disabled(self):
        for reserve_full_isl in (False, True):
            with self.subTest(reserve_full_isl=reserve_full_isl):
                backend = _BlockBackend(num_blocks=3)
                manager = backend.kv_cache.manager
                held = manager.allocate(8)
                self.addCleanup(manager.release, held)
                scheduler = Scheduler(backend, EngineConfig(
                    prefill_chunk_size=4, scheduler_reserve_full_isl=reserve_full_isl,
                ))
                request = scheduler.add_request("abcdefgh", max_tokens=1)

                scheduler.step()

                self.assertEqual(request.prefill_cursor, 0 if reserve_full_isl else 4)
                self.assertEqual(request.status, "waiting" if reserve_full_isl else "running")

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

    def test_cache_aware_admission_respects_window_and_usage_threshold(self):
        cases = (
            (0, 0.0, 0, "cold"),
            (1, 0.0, 0, "cold"),
            (2, 0.5, 0, "cold"),
            (2, 0.5, 4, "hit"),
            (2, 0.0, 0, "hit"),
        )
        for window, threshold, held_blocks, expected in cases:
            with self.subTest(window=window, threshold=threshold, held_blocks=held_blocks):
                backend = _BlockBackend(num_blocks=8)
                scheduler = Scheduler(backend, EngineConfig(
                    max_num_seqs=1, cache_aware_admission_window=window,
                    cache_aware_admission_threshold=threshold,
                ))
                scheduler.add_request("abcdefgh", max_tokens=1)
                scheduler.step()
                manager = backend.kv_cache.manager
                if held_blocks:
                    held = manager.allocate(held_blocks * manager.block_size)
                    self.addCleanup(manager.release, held)
                cold = scheduler.add_request("x", max_tokens=1)
                hit = scheduler.add_request("abcd!", max_tokens=1)
                outside = scheduler.add_request("abcdefgh!", max_tokens=1)

                scheduler.step()
                self.assertEqual(cold.status, "finished" if expected == "cold" else "waiting")
                self.assertEqual(hit.status, "finished" if expected == "hit" else "waiting")
                self.assertEqual(outside.status, "waiting")
                self.assertEqual(hit.prefix_cached_tokens, 4 if expected == "hit" else 0)

    def test_cache_aware_admission_preserves_arrival_order_among_hits(self):
        scheduler = Scheduler(_BlockBackend(num_blocks=8), EngineConfig(
            max_num_seqs=1, cache_aware_admission_window=3, cache_aware_admission_threshold=0,
        ))
        scheduler.add_request("abcdefgh", max_tokens=1)
        scheduler.step()
        cold = scheduler.add_request("x", max_tokens=1)
        first_hit = scheduler.add_request("abcd!", max_tokens=1)
        later_hit = scheduler.add_request("abcdefgh!", max_tokens=1)

        scheduler.step()
        self.assertEqual((cold.status, first_hit.status, later_hit.status), ("waiting", "finished", "waiting"))
        scheduler.step()
        self.assertEqual((cold.status, later_hit.status), ("waiting", "finished"))
        scheduler.step()
        self.assertEqual(cold.status, "finished")

    def test_admission_bound_counts_idle_cached_pages_once_and_allows_held_hits(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=1, cache_aware_admission_window=2, cache_aware_admission_threshold=0,
        ))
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

    def test_deferred_cache_hit_keeps_its_fcfs_position(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=1, cache_aware_admission_window=2, cache_aware_admission_threshold=0,
        ))
        scheduler.add_request("abcd", max_tokens=1)
        scheduler.step()
        cold = scheduler.add_request("x", max_tokens=1)
        hit = scheduler.add_request("abcd!!", max_tokens=1)

        orig_alloc = backend.kv_cache.manager.allocate_slots
        calls = {"n": 0}

        def fail_retry_alloc(table, count):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise KVCacheOutOfBlocks("temporarily out of blocks")
            return orig_alloc(table, count)

        with (
            patch.object(backend, "prefill_chunk", side_effect=BackendBatchOutOfMemory("oom")) as prefill,
            patch.object(backend.kv_cache.manager, "allocate_slots", side_effect=fail_retry_alloc),
        ):
            scheduler.step()

        self.assertEqual(prefill.call_args.args[0], [list(b"!!")])
        self.assertEqual(list(scheduler._waiting), [cold, hit])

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
        first = scheduler.add_request("abcd", max_tokens=1)
        second = scheduler.add_request("efgh", max_tokens=1)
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
        orig_alloc = backend.kv_cache.manager.allocate_slots

        def prefill(chunks, *args, **kwargs):
            if len(chunks) > 1:
                raise BackendBatchOutOfMemory("oom on combined batch")
            return original(chunks, *args, **kwargs)

        retry_count = {"n": 0}

        def alloc_slots(table, count):
            retry_count["n"] += 1
            # First 2 calls are initial schedule; 3rd is [first] retry; 4th is [second] retry.
            if retry_count["n"] == 4:
                raise KVCacheOutOfBlocks("temporarily out of blocks")
            return orig_alloc(table, count)

        with (
            patch.object(backend, "prefill_chunk", side_effect=prefill),
            patch.object(backend.kv_cache.manager, "allocate_slots", side_effect=alloc_slots),
        ):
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
        self.assertEqual(peer.status, "preempted")
        self.assertTrue(peer_table.released)
        self.assertEqual(peer.output_tokens, [1])
        scheduler.step()
        for _ in range(2):
            scheduler.step()
        self.assertEqual(peer.status, "finished")
        self.assertEqual(peer.output_tokens, [1, 1, 1])

    def test_waiting_request_does_not_take_blocks_scheduled_for_running_requests(self):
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

        self.assertEqual([len(call.args[1]) for call in decode.call_args_list], [1])
        self.assertEqual((first.status, peer.status, newcomer.status), ("finished", "preempted", "waiting"))
        self.assertTrue(peer_table.released)
        scheduler.step()
        self.assertEqual((peer.status, newcomer.status), ("finished", "finished"))

    def test_decode_dispatch_excludes_preempted_rows(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(
            async_scheduling=True, enable_prefix_caching=False, max_num_seqs=3,
        ))
        self.addCleanup(scheduler.finish_shutdown)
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
        self.assertEqual([len(call.args[1]) for call in run.call_args_list], [2])
        self.assertEqual(completed_batches, [2])
        self.assertEqual([req.status for req in requests], ["finished", "finished", "preempted"])

    def test_preempted_request_moves_to_queue_head_and_blocks_new_admissions_this_step(self):
        backend = _BlockBackend(num_blocks=5)
        manager = backend.kv_cache.manager
        held = manager.allocate(manager.block_size)
        self.addCleanup(manager.release, held)
        scheduler = Scheduler(backend, EngineConfig(
            max_num_seqs=3, kv_admission_watermark_blocks=0,
            cache_aware_admission_window=3, cache_aware_admission_threshold=0,
        ))
        first = scheduler.add_request("bcde", max_tokens=2)
        victim = scheduler.add_request("f" * 9, max_tokens=2)
        scheduler.step()
        self.assertEqual((first.status, victim.status), ("running", "running"))
        older = scheduler.add_request("a" * 17, max_tokens=1)
        newcomer = scheduler.add_request("bcde!", max_tokens=1)

        with patch.object(backend, "execute_batch", wraps=backend.execute_batch) as execute:
            scheduler.step()

        execute.assert_called_once()
        self.assertEqual(len(execute.call_args.args[0]), 1)
        self.assertEqual(first.status, "finished")
        self.assertEqual(victim.status, "preempted")
        self.assertEqual(victim.num_computed_tokens, 0)
        self.assertEqual(victim.output_tokens, [1])
        self.assertEqual(list(scheduler._waiting), [victim, older, newcomer])

        orig_alloc = backend.kv_cache.manager.allocate_slots
        alloc_calls = {"n": 0}

        def fail_second_alloc(table, count):
            alloc_calls["n"] += 1
            if alloc_calls["n"] == 2:
                raise KVCacheOutOfBlocks("temporarily out of blocks")
            return orig_alloc(table, count)

        with (
            patch.object(backend, "execute_batch", side_effect=BackendBatchOutOfMemory("oom")),
            patch.object(backend.kv_cache.manager, "allocate_slots", side_effect=fail_second_alloc),
        ):
            scheduler.step()
        self.assertEqual(victim.status, "preempted")
        self.assertEqual(list(scheduler._waiting), [victim, older, newcomer])
        self.assertEqual(victim.output_tokens, [1])
        self.assertEqual(scheduler.stats()["preemption_count"], 1)
        self.assertEqual(scheduler.stats()["replay_count"], 0)

        scheduler.step()
        self.assertEqual(victim.status, "finished")
        self.assertEqual(victim.output_tokens, [1, 1])
        self.assertEqual(newcomer.status, "waiting")

    def test_decode_oom_splits_batch_and_fails_only_failing_row(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(
            enable_prefix_caching=False, kv_admission_watermark_blocks=0,
        ))
        has_room = scheduler.add_request("a", max_tokens=3)
        needs_block = scheduler.add_request("bcde", max_tokens=2)
        scheduler.step()
        self.assertEqual(backend.kv_cache.manager.free_blocks, 1)
        decode_step = backend.decode_step

        def decode(tokens, states):
            if any(state is needs_block.state for state in states):
                raise BackendBatchOutOfMemory("device OOM during decode")
            return decode_step(tokens, states)

        with patch.object(backend, "decode_step", side_effect=decode) as run:
            scheduler.step()

        self.assertEqual([len(call.args[1]) for call in run.call_args_list], [2, 1, 1])
        self.assertEqual((has_room.status, needs_block.status), ("running", "failed"))
        self.assertEqual(has_room.output_tokens, [1, 1])
        scheduler.step()
        self.assertEqual(has_room.status, "finished")

    def test_cancel_can_remove_preempted_request_during_remaining_forward(self):
        backend = _BlockBackend(num_blocks=2)
        scheduler = Scheduler(backend, EngineConfig(
            enable_prefix_caching=False, kv_admission_watermark_blocks=0,
        ))
        first = scheduler.add_request("abcd", max_tokens=2)
        victim = scheduler.add_request("efgh", max_tokens=2)
        scheduler.step()
        execute = backend.execute_batch

        def cancel_victim(rows, **kwargs):
            self.assertEqual(victim.status, "preempted")
            scheduler.cancel(victim)
            return execute(rows, **kwargs)

        with patch.object(backend, "execute_batch", side_effect=cancel_victim):
            scheduler.step()

        self.assertEqual((first.status, victim.status), ("finished", "cancelled"))
        self.assertTrue(victim.ready.is_set())
        self.assertEqual(scheduler.stats()["waiting"], 0)

    def test_priority_admission_uses_arrival_order_for_equal_priorities(self):
        scheduler = Scheduler(_BlockBackend(num_blocks=4), EngineConfig(
            scheduling_policy="priority", max_num_seqs=1,
        ))
        self.addCleanup(scheduler.finish_shutdown)
        low = scheduler.add_request("a", max_tokens=1, priority=2)
        first = scheduler.add_request("b", max_tokens=1, priority=-1)
        second = scheduler.add_request("c", max_tokens=1, priority=-1)

        for req in (first, second, low):
            self.assertEqual(req.status, "waiting")
            scheduler.step()
            self.assertEqual(req.status, "finished")

    def test_priority_preempts_a_planned_row_and_replays_from_its_cached_prefix(self):
        backend = _BlockBackend(num_blocks=4)
        scheduler = Scheduler(backend, EngineConfig(
            scheduling_policy="priority", max_num_seqs=2, kv_admission_watermark_blocks=0,
        ))
        self.addCleanup(scheduler.finish_shutdown)
        low = scheduler.add_request("abcde", max_tokens=3, priority=2)
        scheduler.step()
        urgent = scheduler.add_request("fghi", max_tokens=2, priority=-1)
        scheduler.step()
        self.assertEqual(low.output_tokens, [1, 1])
        low_table = low.state.block_table
        manager = backend.kv_cache.manager
        held = manager.allocate(manager.block_size)
        self.addCleanup(manager.release, held)
        earlier_priority = scheduler.add_request("j", max_tokens=1, priority=0)

        with patch.object(backend, "execute_batch", wraps=backend.execute_batch) as execute:
            scheduler.step()
            execute.assert_called_once()
            self.assertEqual(len(execute.call_args.args[0]), 1)
        self.assertEqual((urgent.status, low.status), ("finished", "preempted"))
        self.assertTrue(low_table.released)
        self.assertEqual(low.output_tokens, [1, 1])
        self.assertEqual(list(scheduler._waiting), [earlier_priority, low])

        scheduler.step()
        self.assertEqual((earlier_priority.status, low.status), ("finished", "finished"))
        self.assertEqual(low.prefix_cached_tokens, 4)
        self.assertEqual(low.output_tokens, [1, 1, 1])
        stats = scheduler.stats()
        self.assertEqual((stats["preemption_count"], stats["replay_count"]), (1, 1))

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
            self.assertEqual(second.status, "preempted")
            self.assertIsNone(second.state)
            self.assertTrue(released_table.released)
            self.assertFalse(second.ready.is_set())

            stats = scheduler.stats()
            self.assertEqual(stats["preemption_count"], 1)
            self.assertEqual(stats["replay_count"], 0)
            original_prefill = backend.prefill_chunk

            def prefill_with_next_token(chunks, *args, **kwargs):
                results = original_prefill(chunks, *args, **kwargs)
                return [(chunk[-1] + 1 if token is not None else None, state)
                        for chunk, (token, state) in zip(chunks, results)]

            with patch.object(backend, "prefill_chunk", side_effect=prefill_with_next_token) as prefill:
                scheduler.step()
                self.assertEqual(scheduler.stats()["replay_count"], 1)
                scheduler.step()
                self.assertEqual(scheduler.stats()["replay_count"], 1)
            self.assertEqual([call.args[0] for call in prefill.call_args_list], [[list(b"efg")], [[1, 2]]])
            self.assertEqual([call.args[2] for call in prefill.call_args_list], [[False], [True]])
            self.assertEqual(second.num_computed_tokens, 5)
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
        self.assertEqual(second.status, "preempted")
        self.assertEqual(second.prefill_cursor, 0)
        self.assertEqual(second.output_tokens, [])
        stats = scheduler.stats()
        self.assertEqual(stats["preemption_count"], 1)
        self.assertEqual(first.status, "finished")
        scheduler.step()
        self.assertEqual(second.prefill_cursor, 4)
        scheduler.step()
        self.assertEqual(second.status, "finished")
        self.assertEqual(second.output_tokens, [1])
        stats = scheduler.stats()
        self.assertEqual(stats["replay_count"], 0)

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
        original = backend.prefill_chunk
        orig_alloc = backend.kv_cache.manager.allocate_slots
        alloc_calls = {"n": 0}

        def fail_retry_alloc(table, count):
            alloc_calls["n"] += 1
            if alloc_calls["n"] == 2:
                raise KVCacheOutOfBlocks("temporarily out of blocks")
            return orig_alloc(table, count)

        with (
            patch.object(backend, "prefill_chunk", side_effect=BackendBatchOutOfMemory("prefill ran out of memory")),
            patch.object(backend.kv_cache.manager, "allocate_slots", side_effect=fail_retry_alloc),
        ):
            scheduler.step()
        self.assertEqual(request.status, "waiting")
        self.assertIsNone(request._prefill_chunk_limit)
        self.assertEqual(request._prefill_full_chunk_streak, 0)

        with patch.object(backend, "prefill_chunk", wraps=original) as prefill:
            scheduler.step()
        prefill.assert_called_once()
        chunks, states, finals = prefill.call_args.args
        self.assertEqual(chunks, [list(b"abcd")])
        self.assertEqual(finals, [True])
        self.assertEqual(prefill.call_args.kwargs, {"prefill_backend": "packed"})
        self.assertEqual(states[0].block_table.token_count, 4)
        self.assertEqual(request.status, "finished")

    def test_fatal_mixed_batch_stops_backend_and_wakes_waiting_requests(self):
        backend = _BlockBackend(num_blocks=3)
        scheduler = Scheduler(backend, EngineConfig(max_num_seqs=2))
        first = scheduler.add_request("a", max_tokens=2)
        scheduler.step()
        prefilling = scheduler.add_request("b", max_tokens=1)
        queued = scheduler.add_request("c", max_tokens=1)
        with patch.object(backend, "execute_batch", side_effect=BackendFatalError("device failure")) as execute:
            scheduler.step()
        self.assertEqual([row.decode for row in execute.call_args.args[0]], [True, False])
        for req in (first, prefilling, queued):
            self.assertEqual(req.status, "failed")
            self.assertTrue(req.ready.is_set())
        with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
            scheduler.add_request("d", max_tokens=1)
        self.assertEqual(backend.kv_cache.manager.free_blocks, 3)
