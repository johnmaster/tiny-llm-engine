"""Continuous batching over request token ranges with KV-aware admission."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count, islice
from threading import Lock, RLock
from typing import Any

from ..config import EngineConfig
from ..core import Request, RequestStatus
from ..kv_cache import ExactPrefixCache, KVBatchCapacityError
from ..model_executor.interfaces import (
    BackendBatchOutOfMemory,
    BackendFatalError,
    BatchInput,
    ModelBackend,
    RequestBatchError,
    is_eos_token,
)


_PREFILL_SUCCESSES_BEFORE_GROWTH = 3
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PlannedRow:
    computed_tokens: int
    total_tokens: int
    chunk_limit: int
    token_budget: int
    count: int


class Scheduler:
    def __init__(self, backend: ModelBackend, config: EngineConfig | None = None) -> None:
        """Initialize the request queues, scheduling locks, and optional prefix cache."""
        self.backend = backend
        self.config = config or EngineConfig()
        self.max_num_seqs = self.config.max_num_seqs
        self._next_arrival_order = count()
        self._waiting: deque[Request] = deque()
        self._running: list[Request] = []
        self._preemption_count = 0
        self._replay_count = 0
        self._lock = RLock()
        # Serialize the full scheduler step, including calls into the backend.
        # _lock only protects scheduler state and is deliberately released
        # around model execution.
        self._step_lock = Lock()
        self._planner = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="tinyllm-planner")
            if self.config.async_scheduling
            else None
        )
        self._next_running_plan: dict[str, _PlannedRow] = {}
        self._closed = False
        self._backend_error: str | None = None
        manager = getattr(getattr(backend, "kv_cache", None), "manager", None)
        self._kv_manager = manager
        watermark = self.config.kv_admission_watermark_blocks
        if watermark is None:
            pool_blocks = manager.num_blocks if manager is not None else 0
            # Leave up to one block per sequence for the next decode step.
            watermark = min(self.max_num_seqs, (pool_blocks + 99) // 100)
        self._kv_admission_watermark_blocks = watermark
        self.prefix_cache = (
            ExactPrefixCache(manager, self.config.max_prefix_cache_blocks)
            if self.config.enable_prefix_caching and manager is not None
            else None
        )

    def add_request(self, prompt: str, max_tokens: int = 32, *, priority: int = 0) -> Request:
        """Validate and tokenize a prompt, then enqueue it under the scheduling policy.

        Tokenization and prefix hashing happen outside the state lock. The
        scheduler checks again for shutdown before publishing the new request.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        if priority != 0 and self.config.scheduling_policy != "priority":
            raise ValueError("nonzero priority requires the priority scheduling policy")
        with self._lock:
            self._check_open()
        prompt_tokens = tuple(self.backend.encode(prompt))
        if not prompt_tokens:
            raise ValueError("prompt must tokenize to at least one token")
        if len(prompt_tokens) + max_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        req = Request(prompt, max_tokens, prompt_tokens=prompt_tokens, priority=priority)
        if (
            self._kv_manager is not None
            and self._max_request_blocks(req) > self._kv_manager.num_blocks
        ):
            raise ValueError("request exceeds the total KV block pool capacity")
        if self.prefix_cache is not None:
            req._prefix_hashes = tuple(self.prefix_cache.block_hashes(prompt_tokens))
        with self._lock:
            self._check_open()
            req._arrival_order = next(self._next_arrival_order)
            self._enqueue_waiting(req)
        return req

    @staticmethod
    def _priority_key(req: Request) -> tuple[int, int]:
        return req.priority, req._arrival_order

    def _enqueue_waiting(self, req: Request) -> None:
        """Insert a new, deferred, or preempted request under the state lock."""
        waiting = self._waiting
        if self.config.scheduling_policy == "priority":
            key = self._priority_key(req)
            index = next(
                (i for i, queued in enumerate(waiting) if self._priority_key(queued) > key),
                len(waiting),
            )
            waiting.insert(index, req)
        elif req.status == RequestStatus.PREEMPTED:
            waiting.appendleft(req)
        elif not waiting or waiting[-1]._arrival_order < req._arrival_order:
            waiting.append(req)
        else:
            index = next(
                (
                    i
                    for i, queued in enumerate(waiting)
                    if queued.status == RequestStatus.WAITING
                    and queued._arrival_order > req._arrival_order
                ),
                len(waiting),
            )
            waiting.insert(index, req)

    def _check_open(self) -> None:
        """Raise the reason submissions are closed. Call with the state lock held."""
        if self._backend_error is not None:
            raise RuntimeError(f"backend unavailable: {self._backend_error}")
        if self._closed:
            raise RuntimeError("cannot submit a request after scheduler shutdown")

    def begin_shutdown(self) -> None:
        """Reject new work, cancel queued work, and mark active work for cleanup.

        Active requests are not released here because a backend call may still be
        using their KV pages. ``finish_shutdown`` must run after the worker exits.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            waiting = list(self._waiting)
            self._waiting.clear()
            running = list(self._running)
            for req in waiting:
                self._cancel_request(req, "engine shutdown")
            for req in running:
                if req.status == RequestStatus.RUNNING:
                    req.status = RequestStatus.CANCELLED
                    req.error = req.error or "engine shutdown"

    def finish_shutdown(self) -> None:
        """Release all request-owned state after scheduler execution has stopped."""
        # Engine shutdown joins its worker first; this also waits for any
        # externally-invoked scheduler.step() before releasing active KV pages.
        with self._step_lock:
            if self._planner is not None:
                self._planner.shutdown()
                self._planner = None
            self._next_running_plan.clear()
            with self._lock:
                pending = list(self._waiting) + list(self._running)
                self._waiting.clear()
                self._running.clear()
                for req in pending:
                    self._cancel_request(req, "engine shutdown")

    def step(self) -> None:
        """Run one scheduling iteration under the lock that serializes backend work."""
        with self._step_lock:
            self._step_once()

    def _step_once(self) -> None:
        """Plan a token batch, execute it, then reconcile the request queues."""
        with self._lock:
            if self._closed and not self._running:
                return
            self._prune_running()

            scheduled, remaining_tokens, reserved, preempted = self._schedule_running()
            resuming: set[str] = set()
            if (
                remaining_tokens
                and not preempted
                and not self._closed
                and len(self._running) < self.max_num_seqs
            ):
                resuming = self._admit_waiting(scheduled, remaining_tokens, reserved)
            requests = [req for req in self._running if req.request_id in scheduled]

        deferred = self._run_batch(requests, scheduled)

        with self._lock:
            self._requeue_deferred(deferred, resuming)
            self._prune_running()

    def _requeue_deferred(self, deferred: list[Request], resuming: set[str]) -> None:
        """Return requests that could not start this batch to their waiting positions."""
        deferred_resumes: list[Request] = []
        for req in deferred:
            if self._closed or req.status != RequestStatus.RUNNING:
                continue
            status = (
                RequestStatus.PREEMPTED if req.request_id in resuming else RequestStatus.WAITING
            )
            if self._reset_for_requeue(req, status):
                if status == RequestStatus.PREEMPTED:
                    deferred_resumes.append(req)
                else:
                    self._enqueue_waiting(req)
        # FCFS prepends resumed requests. Insert in reverse to preserve their order.
        for req in reversed(deferred_resumes):
            self._enqueue_waiting(req)

    def _prune_running(self) -> None:
        """Finish pending cancellation and remove requests that left RUNNING."""
        for req in self._running:
            if req.status == RequestStatus.CANCELLED and not req.ready.is_set():
                self._cancel_request(req, req.error)
        self._running = [req for req in self._running if req.status == RequestStatus.RUNNING]

    def _schedule_running(self) -> tuple[dict[str, int], int, int, bool]:
        """Plan ready decodes before other running work and budget the KV pages."""
        manager = self._kv_manager
        next_plan = self._next_running_plan
        self._next_running_plan = {}
        scheduled: dict[str, int] = {}
        token_budget = self.config.max_num_batched_tokens
        reserved = 0
        preempted = False
        pending = deque(
            sorted(
                self._running,
                key=lambda req: not self._ready_to_decode(
                    req,
                    req.num_computed_tokens,
                    req.num_tokens,
                ),
            )
        )
        while pending and token_budget:
            req = pending[0]
            if req.status != RequestStatus.RUNNING:
                pending.popleft()
                continue
            row = next_plan.get(req.request_id)
            if (
                row is not None
                and row.computed_tokens == req.num_computed_tokens
                and row.total_tokens == req.num_tokens
                and row.chunk_limit == self._chunk_limit(req)
                and row.token_budget == token_budget
            ):
                count = row.count
            else:
                count = self._num_tokens_to_schedule(req, req.num_computed_tokens, token_budget)
            if not count:
                pending.popleft()
                continue
            try:
                blocks = self._append_blocks(req, count)
            except ValueError as exc:
                self._running.remove(req)
                self._fail_requests([req], exc)
                pending.popleft()
                continue
            if manager is not None and reserved + blocks > manager.free_blocks:
                victim = self._preempt_running()
                # A victim may already have a decode in this round's plan.
                token_budget += scheduled.pop(victim.request_id, 0)
                preempted = True
                if victim is req:
                    break
                # A victim may have been an owner of a shared partial tail.
                reserved = sum(
                    self._append_blocks(row, scheduled[row.request_id])
                    for row in self._running
                    if row.request_id in scheduled
                )
                continue
            scheduled[req.request_id] = count
            token_budget -= count
            reserved += blocks
            pending.popleft()
        return scheduled, token_budget, reserved, preempted

    def _preempt_running(self) -> Request:
        """Evict the lowest-priority or most recently admitted running request."""
        victim_index = len(self._running) - 1
        if self.config.scheduling_policy == "priority":
            victim_index = max(
                range(len(self._running)), key=lambda i: self._priority_key(self._running[i])
            )
        victim = self._running.pop(victim_index)
        self._preemption_count += 1
        if self._reset_for_requeue(victim, RequestStatus.PREEMPTED):
            self._enqueue_waiting(victim)
        return victim

    def _plan_next_running(self, scheduled: dict[str, int]) -> dict[str, _PlannedRow]:
        """Project next-round token quotas while the current batch is executing."""
        plan: dict[str, _PlannedRow] = {}
        budget = self.config.max_num_batched_tokens
        with self._lock:
            ranges: list[tuple[Request, int, int]] = []
            for req in self._running:
                if req.status != RequestStatus.RUNNING:
                    continue
                total = req.num_tokens
                current_count = scheduled.get(req.request_id, 0)
                computed = req.num_computed_tokens + current_count
                if current_count and computed == total:
                    if len(req.output_tokens) + 1 >= req.max_tokens:
                        continue
                    # The sampled ID arrives after execution. Its slot is known now.
                    total += 1
                ranges.append((req, computed, total))

            ranges.sort(key=lambda row: not self._ready_to_decode(*row))
            for req, computed, total in ranges:
                if not budget:
                    break
                limit = self._chunk_limit(req)
                count = min(total - computed, limit, budget)
                plan[req.request_id] = _PlannedRow(computed, total, limit, budget, count)
                budget -= count
        return plan

    @staticmethod
    def _ready_to_decode(req: Request, computed: int, total: int) -> bool:
        """Identify a request that has finished its prompt and can advance one token."""
        return computed >= len(req.prompt_tokens) and total - computed == 1

    def _append_blocks(self, req: Request, count: int) -> int:
        manager = self._kv_manager
        if manager is None:
            return 0
        table = getattr(req.state, "block_table", None)
        if table is None and req.prefix_match is not None:
            table = req.prefix_match.block_table
        return manager.blocks_required_for_append(table, count)

    def _reset_for_requeue(self, req: Request, status: RequestStatus) -> bool:
        """Release KV and reset admission and prefill progress for a waiting request.

        Keep emitted tokens so a preempted decode can rebuild its context.
        Return false if cleanup fails and the request is marked failed.
        """
        try:
            self._release_request_state(req)
        except Exception as exc:
            self._fail_requests([req], exc)
            return False
        req.num_computed_tokens = 0
        req.prefix_cached_tokens = 0
        req._prefill_chunk_limit = None
        req._prefill_full_chunk_streak = 0
        req.status = status
        return True

    def _run_batch(
        self,
        requests: list[Request],
        scheduled: dict[str, int],
    ) -> list[Request]:
        """Execute the plan, retry smaller batches, and return deferred requests."""
        deferred: list[Request] = []
        pending = [requests]
        planner = self._planner
        while pending:
            batch = [req for req in pending.pop() if req.status == RequestStatus.RUNNING]
            if not batch:
                continue
            inputs = [self._batch_input(req, scheduled[req.request_id]) for req in batch]
            try:
                future = None
                plan = None
                if planner is not None:
                    future = planner.submit(self._plan_next_running, scheduled)
                    planner = None
                try:
                    outputs = self.backend.execute_batch(
                        inputs, prefill_backend=self.config.prefill_backend
                    )
                finally:
                    # Wait before applying results or revising the schedule the planner reads.
                    if future is not None:
                        try:
                            plan = future.result()
                        except Exception:
                            logger.exception("Could not plan next-round tokens")
                            plan = {}
                if plan is not None:
                    self._next_running_plan = plan
            except RequestBatchError as exc:
                if not 0 <= exc.row < len(batch):
                    self._stop_backend(BackendFatalError("backend reported an invalid batch row"))
                    break
                self._fail_requests([batch[exc.row]], exc)
                pending.append(batch[: exc.row] + batch[exc.row + 1 :])
                continue
            except (KVBatchCapacityError, BackendBatchOutOfMemory) as exc:
                # Both errors guarantee that this attempt left input KV state reusable.
                if len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend((batch[mid:], batch[:mid]))
                    continue

                req = batch[0]
                count = len(inputs[0].tokens)
                if isinstance(exc, KVBatchCapacityError):
                    self._handle_capacity_error(req, count, exc, deferred)
                elif count > 1:
                    limit = count // 2
                    req._prefill_chunk_limit = limit
                    req._prefill_full_chunk_streak = 0
                    scheduled[req.request_id] = limit
                    pending.append(batch)
                else:
                    self._fail_requests(batch, exc)
                continue
            except BackendFatalError as exc:
                self._stop_backend(exc)
                break
            except Exception as exc:
                self._fail_requests(batch, exc)
                continue

            if not isinstance(outputs, Sequence) or len(outputs) != len(batch):
                self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
                break
            for req, row, output in zip(batch, inputs, outputs):
                with self._lock:
                    try:
                        self._apply_output(req, row, output)
                    except Exception as exc:
                        self._fail_requests([req], exc)
        return deferred

    def _handle_capacity_error(
        self,
        req: Request,
        count: int,
        error: KVBatchCapacityError,
        deferred: list[Request],
    ) -> None:
        if req.state is None:
            deferred.append(req)
            return
        if req.status != RequestStatus.RUNNING:
            return
        # A matching page cost lets the next step budget this row against the new pool state.
        if (
            error.required_blocks is None
            or self._kv_manager is None
            or error.required_blocks != self._append_blocks(req, count)
        ):
            self._fail_requests([req], error)

    @staticmethod
    def _batch_input(req: Request, count: int) -> BatchInput:
        start = req.num_computed_tokens
        end = start + count
        sample = end == req.num_tokens
        decode = sample and count == 1 and bool(req.output_tokens) and req.state is not None
        return BatchInput(req.token_slice(start, end), req.state, req.prefix_match, sample, decode)

    def _apply_output(
        self,
        req: Request,
        row: BatchInput,
        output: tuple[int | None, object, bool],
    ) -> None:
        """Commit the computed range and append any sampled token."""
        token, state, backend_done = output
        previous = req.num_computed_tokens
        count = len(row.tokens)
        if req.state is None and req.output_tokens:
            self._replay_count += 1
        req.state = state
        req.num_computed_tokens += count
        req.prefill_chunks += int(not row.decode)
        req.prefix_match = None
        if req.status == RequestStatus.CANCELLED:
            self._release_request_state(req)
            req.ready.set()
            return
        if (token is not None) != row.sample:
            raise ValueError("backend sampling result does not match the scheduled token range")

        self._cache_computed_blocks(req, previous)
        if token is not None:
            req.output_tokens.append(token)
            if backend_done or self._done(req):
                self._finish(req)
        else:
            self._recover_prefill_chunk_limit(req, count)

    def _cache_computed_blocks(self, req: Request, previous: int) -> None:
        cache = self.prefix_cache
        if cache is None:
            return
        full_blocks = min(req.num_computed_tokens // cache.block_size, cache.max_cached_blocks)
        if full_blocks <= previous // cache.block_size:
            return
        if full_blocks > len(req._prefix_hashes):
            tokens = req.token_slice(0, full_blocks * cache.block_size)
            req._prefix_hashes = tuple(
                cache.block_hashes(tokens, previous_hashes=req._prefix_hashes)
            )
        cache.insert_hashes(req._prefix_hashes, req.state.block_table)

    def _recover_prefill_chunk_limit(self, req: Request, chunk_size: int) -> None:
        """Raise an OOM-reduced chunk limit after consecutive full-size successes."""
        limit = req._prefill_chunk_limit
        if limit is None:
            return
        if chunk_size < limit:
            # A chunk clipped by the batch token budget did not test this limit.
            req._prefill_full_chunk_streak = 0
            return
        req._prefill_full_chunk_streak += 1
        if req._prefill_full_chunk_streak == _PREFILL_SUCCESSES_BEFORE_GROWTH:
            grown = limit * 2
            req._prefill_chunk_limit = grown if grown < self.config.prefill_chunk_size else None
            req._prefill_full_chunk_streak = 0

    def _stop_backend(self, error: BackendFatalError) -> None:
        """Close admission after a fatal backend error and fail running and queued work."""
        with self._lock:
            self._backend_error = str(error)
            self._closed = True
            self._fail_requests(self._running, error)
            for req in self._waiting:
                req.status = RequestStatus.FAILED
                req.error = self._backend_error
                req.ready.set()
            self._waiting.clear()

    def _max_request_blocks(self, req: Request) -> int:
        """Compute peak KV demand for checking whether one request can fit the pool."""
        # Prefill produces the first output token, and the last output never enters KV.
        return self._blocks_for_tokens(len(req.prompt_tokens) + req.max_tokens - 1)

    def _blocks_for_tokens(self, tokens: int) -> int:
        """Round a token count up to whole blocks using the saved KV manager."""
        block_size = self._kv_manager.block_size
        return (tokens + block_size - 1) // block_size

    def _admit_waiting(
        self, scheduled: dict[str, int], token_budget: int, reserved: int
    ) -> set[str]:
        """Admit requests in policy order and return the IDs admitted for replay."""
        # Keep the underlying arrival order for requests left waiting after this step.
        admission_order = iter(self._cache_aware_waiting_order())
        resuming: set[str] = set()
        while token_budget and self._waiting and len(self._running) < self.max_num_seqs:
            req = next(admission_order, self._waiting[0])
            watermark = self._kv_admission_watermark_blocks if self._running else 0
            try:
                allocation = self._reserve_request(req, reserved + watermark, token_budget)
            except Exception as exc:
                req.status = RequestStatus.FAILED
                req.error = str(exc)
                req.ready.set()
                self._waiting.remove(req)
                continue
            if allocation is None:
                break
            self._waiting.remove(req)
            count, blocks = allocation
            if req.status == RequestStatus.PREEMPTED:
                resuming.add(req.request_id)
            req.status = RequestStatus.RUNNING
            self._running.append(req)
            reserved += blocks
            scheduled[req.request_id] = count
            token_budget -= count
        return resuming

    def _cache_aware_waiting_order(self) -> list[Request]:
        """Prefer prefix hits in the waiting window for this scheduling step."""
        window = self.config.cache_aware_admission_window
        cache = self.prefix_cache
        if (
            self.config.scheduling_policy != "fcfs"
            or window < 2
            or len(self._waiting) < 2
            or cache is None
        ):
            return []
        manager = cache.manager
        if manager.used_blocks / manager.num_blocks < self.config.cache_aware_admission_threshold:
            return []

        hits: list[Request] = []
        misses: list[Request] = []
        for req in islice(self._waiting, window):
            if req.status != RequestStatus.WAITING or req.num_computed_tokens:
                break
            if cache.lookup_hashes(req._prefix_hashes, prompt_length=req.num_tokens):
                hits.append(req)
            else:
                misses.append(req)
        return hits + misses

    def _reserve_request(
        self, req: Request, reserved: int, token_budget: int
    ) -> tuple[int, int] | None:
        """Check capacity, claim prefix hits, and budget new blocks for this step."""
        manager = self._kv_manager
        if manager is None:
            return self._num_tokens_to_schedule(req, 0, token_budget), 0

        cache = self.prefix_cache
        full_input_blocks = None
        if self.config.scheduler_reserve_full_isl:
            capacity = manager.free_or_cached_blocks if cache is not None else manager.free_blocks
            full_input_blocks = self._blocks_for_tokens(req.num_tokens)
            if reserved + full_input_blocks > capacity:
                return None
        matched = (
            []
            if cache is None
            else cache.lookup_hashes(req._prefix_hashes, prompt_length=req.num_tokens)
        )
        matched_tokens = len(matched) * manager.block_size
        count = self._num_tokens_to_schedule(req, matched_tokens, token_budget)
        blocks = self._blocks_for_tokens(count)
        # Check full-input capacity here and return only the current chunk's reservation.
        required = reserved + (
            blocks if full_input_blocks is None else full_input_blocks - len(matched)
        )
        if cache is None:
            return (count, blocks) if required <= manager.free_blocks else None

        match = cache.retain_match(matched, required_free_blocks=required)
        if match is None:
            return None
        # A match owns its pages until the first prefill chunk consumes it.
        req.prefix_match = match
        req.prefix_cached_tokens = match.matched_tokens
        req.num_computed_tokens = match.matched_tokens
        return count, blocks

    def _num_tokens_to_schedule(self, req: Request, computed_tokens: int, token_budget: int) -> int:
        return min(req.num_tokens - computed_tokens, self._chunk_limit(req), token_budget)

    def _chunk_limit(self, req: Request) -> int:
        return req._prefill_chunk_limit or self.config.prefill_chunk_size

    def _done(self, req: Request) -> bool:
        """Check whether the request reached its output limit or emitted EOS."""
        eos = getattr(self.backend, "eos_token_id", None)
        return len(req.output_tokens) >= req.max_tokens or (
            bool(req.output_tokens) and is_eos_token(req.output_tokens[-1], eos)
        )

    def _finish(self, req: Request) -> None:
        """Mark success, release request-owned KV, and signal completion."""
        req.status = RequestStatus.FINISHED
        try:
            self._release_request_state(req)
        except Exception as exc:
            req.error = f"KV cache cleanup failed: {exc}"
        finally:
            req.ready.set()

    def _release_request_state(self, req: Request) -> None:
        """Release the request state and any separate prefix match.

        A prefix table shared with the current state is released through that
        state. If backend cleanup fails, try the saved manager and report errors.
        """
        state_table = getattr(req.state, "block_table", None)
        match_table = getattr(req.prefix_match, "block_table", None)
        req.prefix_match = None
        manager = self._kv_manager
        errors: list[Exception] = []
        if manager is not None and match_table is not None and match_table is not state_table:
            try:
                if not match_table.released:
                    manager.release(match_table)
            except Exception as exc:
                errors.append(exc)

        state = req.state
        req.state = None
        if state is not None:
            if state_table is not None:
                req.released_block_ids = list(state_table.block_ids)
            release_state = getattr(self.backend, "release_state", None)
            if release_state is not None:
                try:
                    release_state(state)
                except Exception as exc:
                    errors.append(exc)
                    if manager is not None and state_table is not None and not state_table.released:
                        try:
                            manager.release(state_table)
                        except Exception as fallback_exc:
                            errors.append(fallback_exc)
        if errors:
            raise RuntimeError("; ".join(str(error) for error in errors))

    def _cancel_request(self, req: Request, reason: str | None) -> None:
        """Clean up a cancelled request once its pages are safe to release.

        Keep completed or failed statuses and signal the waiter even if cleanup raises.
        """
        if req.status not in (RequestStatus.FINISHED, RequestStatus.FAILED):
            req.status = RequestStatus.CANCELLED
        if reason and req.status == RequestStatus.CANCELLED:
            req.error = req.error or reason
        try:
            self._release_request_state(req)
        except Exception as exc:
            cleanup_error = f"KV cache cleanup failed: {exc}"
            req.error = f"{req.error}; {cleanup_error}" if req.error else cleanup_error
        finally:
            req.ready.set()

    def _fail_requests(self, requests: list[Request], error: Exception) -> None:
        """Release affected requests, record the error, and signal their waiters.

        Running requests become failed. An already-cancelled request keeps
        that status while its cleanup is completed.
        """
        with self._lock:
            for req in requests:
                if req.status not in (RequestStatus.RUNNING, RequestStatus.CANCELLED):
                    continue
                try:
                    self._release_request_state(req)
                except Exception as cleanup_exc:
                    req.error = f"{error}; KV cache cleanup failed: {cleanup_exc}"
                else:
                    req.error = str(error)
                if req.status == RequestStatus.RUNNING:
                    req.status = RequestStatus.FAILED
                req.ready.set()

    def cancel(self, req: Request) -> None:
        """Cancel queued work immediately or mark active work for deferred cleanup."""
        with self._lock:
            if req.status in (
                RequestStatus.FINISHED,
                RequestStatus.FAILED,
                RequestStatus.CANCELLED,
            ):
                return
            if req.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                try:
                    self._waiting.remove(req)
                except ValueError:
                    pass
                self._cancel_request(req, "request cancelled")
                return
            req.status = RequestStatus.CANCELLED

    def clear_prefix_cache(self) -> None:
        """Wait for the current step and clear the prefix cache index."""
        with self._step_lock:
            if self.prefix_cache is not None:
                self.prefix_cache.clear()

    def stats(self) -> dict[str, Any]:
        """Return current queue sizes and cumulative scheduler and cache counters."""
        with self._lock:
            stats = {
                "waiting": len(self._waiting),
                "running": len(self._running),
                "preemption_count": self._preemption_count,
                "replay_count": self._replay_count,
                "max_num_seqs": self.max_num_seqs,
                "max_model_len": self.config.max_model_len,
                "max_num_batched_tokens": self.config.max_num_batched_tokens,
                "prefill_chunk_size": self.config.prefill_chunk_size,
                "prefill_backend": self.config.prefill_backend,
            }
            if self.prefix_cache is not None:
                stats["prefix_cache"] = self.prefix_cache.snapshot()
            return stats
