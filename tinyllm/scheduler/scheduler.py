"""Continuous batching over request token ranges with KV-aware admission."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from itertools import count, islice
from threading import RLock
from typing import Any

from ..config import EngineConfig
from ..core import Request, RequestStatus
from ..kv_cache import ExactPrefixCache, KVBatchCapacityError, KVCacheOutOfBlocks, PrefixMatch
from ..model_executor.interfaces import (
    PLACEHOLDER_TOKEN_ID,
    AsyncBatchOutput,
    BackendBatchOutOfMemory,
    BackendFatalError,
    ScheduledRequestInput,
    ModelBackend,
    RequestBatchError,
    ScheduledKVState,
    is_eos_token,
)
from .output import SchedulerOutput, SlotAllocationRecord


_PREFILL_SUCCESSES_BEFORE_GROWTH = 3


class Scheduler:
    is_async_scheduler: bool = False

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
        self._sched_step_seq = 0
        self._processed_step_seq = 0
        self._finished_req_ids: set[str] = set()
        self._lock = RLock()
        # Serialize scheduler steps and backend calls. _lock only protects
        # scheduler state and is deliberately released around model execution.
        self._step_lock = RLock()
        self._closed = False
        self._backend_error: str | None = None
        manager = getattr(getattr(backend, "kv_cache", None), "manager", None)
        self._kv_manager = manager
        self._scheduler_allocates_kv = bool(
            manager is not None and getattr(backend, "scheduler_managed_kv", False)
        )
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

    def has_requests(self) -> bool:
        """Return whether there are waiting, running, or un-flushed finished requests."""
        with self._lock:
            return bool(self._waiting or self._running or self._finished_req_ids)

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

    def _flush_finished_req_ids(self) -> None:
        if not self._finished_req_ids:
            return
        finished = set(self._finished_req_ids)
        self._finished_req_ids.clear()
        clear_finished = getattr(self.backend, "clear_finished_requests", None)
        if clear_finished is not None:
            clear_finished(finished)

    def finish_shutdown(self) -> None:
        """Release all request-owned state after scheduler execution has stopped."""
        # Engine shutdown joins its worker first; this also waits for any
        # externally-invoked scheduler.step() before releasing active KV pages.
        with self._step_lock:
            with self._lock:
                pending = list(self._waiting) + list(self._running)
                self._waiting.clear()
                self._running.clear()
                for req in pending:
                    self._cancel_request(req, "engine shutdown")
                self._flush_finished_req_ids()

    def schedule(self) -> SchedulerOutput:
        """Plan one batch of tokens and optimistically advance scheduled progress."""
        with self._lock:
            if self._closed and not self._running:
                self._flush_finished_req_ids()
                return SchedulerOutput(sched_step_seq=self._sched_step_seq)
            self._prune_running()

            allocations: dict[str, SlotAllocationRecord] = {}
            new_block_ids: dict[str, tuple[int, ...]] = {}
            replaced_rows: set[str] = set()
            scheduled, remaining_tokens, reserved, preempted = self._schedule_running(
                allocations=allocations,
                new_block_ids=new_block_ids,
                replaced_rows=replaced_rows,
            )
            resuming: set[str] = set()
            if (
                remaining_tokens
                and not preempted
                and not self._closed
                and len(self._running) < self.max_num_seqs
            ):
                resuming = self._admit_waiting(
                    scheduled,
                    remaining_tokens,
                    reserved,
                    allocations=allocations,
                    new_block_ids=new_block_ids,
                    replaced_rows=replaced_rows,
                )

            requests = [req for req in self._running if req.request_id in scheduled]
            if not requests:
                self._flush_finished_req_ids()
                return SchedulerOutput(sched_step_seq=self._sched_step_seq)

            rows = [
                self._batch_input(
                    req,
                    scheduled[req.request_id],
                    allocation=allocations.get(req.request_id),
                    new_blocks=new_block_ids.get(req.request_id, ()),
                    resumed_from_preemption=(
                        req.request_id in resuming or req.request_id in replaced_rows
                    ),
                )
                for req in requests
            ]
            total_tokens = sum(scheduled[req.request_id] for req in requests)
            finished_req_ids = set(self._finished_req_ids)
            self._finished_req_ids.clear()
            self._sched_step_seq += 1
            scheduler_output = SchedulerOutput(
                sched_step_seq=self._sched_step_seq,
                requests=requests,
                scheduled_tokens=scheduled,
                rows=rows,
                resuming=resuming,
                total_num_scheduled_tokens=total_tokens,
                new_block_ids=new_block_ids,
                finished_req_ids=finished_req_ids,
                allocations=allocations,
            )
            self._update_after_schedule(scheduler_output)
            return scheduler_output

    def _allocate_slots_for_request(
        self,
        req: Request,
        count: int,
        *,
        is_new: bool,
        allocations: dict[str, SlotAllocationRecord],
        new_block_ids: dict[str, tuple[int, ...]],
        replaced_rows: set[str],
    ) -> None:
        """Allocate physical KV blocks directly in the scheduler (vLLM style)."""
        manager = self._kv_manager
        assert manager is not None
        had_prefix_match = req.state is None and req.prefix_match is not None
        existing_table = getattr(req.state, "block_table", None)
        if existing_table is None and req.prefix_match is not None:
            existing_table = req.prefix_match.block_table
        previous_token_count = existing_table.token_count if existing_table is not None else 0
        created_table = existing_table is None
        table, appended, cow_copied = manager.allocate_slots(existing_table, count)
        req.state = ScheduledKVState(table)
        req.prefix_match = None
        allocations[req.request_id] = SlotAllocationRecord(
            table=table,
            previous_token_count=previous_token_count,
            appended_block_ids=tuple(appended),
            created_table=created_table,
            had_prefix_match=had_prefix_match,
            cow_copied=cow_copied,
        )
        if is_new or cow_copied or req._sync_block_table:
            new_block_ids[req.request_id] = tuple(table.block_ids)
            if cow_copied or req._sync_block_table:
                replaced_rows.add(req.request_id)
                req._sync_block_table = False
        else:
            new_block_ids[req.request_id] = tuple(appended)

    def _rollback_allocation(self, req: Request, record: SlotAllocationRecord | None) -> None:
        if record is None or self._kv_manager is None:
            return
        self._kv_manager.rollback_slots(
            record.table,
            record.previous_token_count,
            record.appended_block_ids,
            created_table=record.created_table,
        )
        if record.created_table:
            req.state = None
        elif record.had_prefix_match:
            req.state = None
            req.prefix_match = PrefixMatch(record.previous_token_count, record.table)
        elif record.cow_copied:
            req._sync_block_table = True

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Advance request token progress right after scheduling (vLLM style)."""
        for req, row in zip(scheduler_output.requests, scheduler_output.rows):
            count = len(row.tokens)
            req.num_computed_tokens += count
            req.num_in_flight_tokens += count
            req._last_sched_seq = scheduler_output.sched_step_seq

    def _rollback_scheduled_row(self, req: Request, row: ScheduledRequestInput) -> None:
        """Undo ``_update_after_schedule`` for a row that did not launch."""
        count = len(row.tokens)
        req.num_computed_tokens = max(0, req.num_computed_tokens - count)
        req.num_in_flight_tokens = max(0, req.num_in_flight_tokens - count)

    def _rollback_scheduled_output(self, scheduler_output: SchedulerOutput) -> None:
        if scheduler_output.finished_req_ids:
            self._finished_req_ids.update(scheduler_output.finished_req_ids)
        for req, row in zip(scheduler_output.requests, scheduler_output.rows):
            self._rollback_scheduled_row(req, row)
            self._rollback_allocation(req, scheduler_output.allocations.get(req.request_id))

    def _on_batch_launched(
        self,
        requests: Sequence[Request],
        rows: Sequence[ScheduledRequestInput],
        states: Sequence[object],
        *,
        resuming: set[str] | None = None,
    ) -> None:
        """Commit KV state ownership immediately after backend launch succeeds."""
        resuming_ids = resuming or set()
        for req, row, state in zip(requests, rows, states):
            if req.status not in (RequestStatus.RUNNING, RequestStatus.CANCELLED):
                continue
            if req.status == RequestStatus.RUNNING:
                is_first_replay = (
                    (req.request_id in resuming_ids)
                    if self._scheduler_allocates_kv
                    else (req.state is None)
                )
                if is_first_replay and req.output_tokens:
                    self._replay_count += 1
                req.prefill_chunks += int(not row.decode)
            req.state = state
            req.prefix_match = None

    def _call_backend_async(self, scheduler_output: SchedulerOutput) -> AsyncBatchOutput:
        if self._scheduler_allocates_kv:
            return self.backend.execute_batch_async(
                scheduler_output.rows,
                prefill_backend=self.config.prefill_backend,
                finished_req_ids=scheduler_output.finished_req_ids,
            )
        return self.backend.execute_batch_async(
            scheduler_output.rows,
            prefill_backend=self.config.prefill_backend,
        )

    def _call_backend_sync(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        finished_req_ids: set[str] | None = None,
    ) -> list[tuple[int | None, object, bool]]:
        if self._scheduler_allocates_kv:
            return self.backend.execute_batch(
                rows,
                prefill_backend=self.config.prefill_backend,
                finished_req_ids=finished_req_ids or set(),
            )
        return self.backend.execute_batch(rows, prefill_backend=self.config.prefill_backend)

    def launch_batch_async(
        self,
        scheduler_output: SchedulerOutput,
        *,
        drain_in_flight: Callable[[], None] | None = None,
    ) -> AsyncBatchOutput | None:
        """Launch a scheduled batch asynchronously without waiting for D2H sync.

        Returns an ``AsyncBatchOutput`` handle on the fast path. On retryable
        errors (OOM, capacity error, invalid row), drains any earlier in-flight
        batches first to preserve FIFO ordering, runs synchronous recovery, and
        returns ``None``.
        """
        if scheduler_output.is_empty:
            return None
        with self._step_lock:
            try:
                async_output = self._call_backend_async(scheduler_output)
            except BackendFatalError as exc:
                with self._lock:
                    self._rollback_scheduled_output(scheduler_output)
                self._stop_backend(exc)
                return None
            except Exception as exc:
                with self._lock:
                    self._rollback_scheduled_output(scheduler_output)
                if drain_in_flight is not None:
                    drain_in_flight()
                    with self._lock:
                        if self._backend_error is not None:
                            return None
                self._recover_failed_batch(scheduler_output, exc)
                return None

            states = async_output.states
            if not isinstance(states, Sequence) or len(states) != len(scheduler_output.requests):
                with self._lock:
                    self._rollback_scheduled_output(scheduler_output)
                self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
                return None

            with self._lock:
                self._on_batch_launched(
                    scheduler_output.requests,
                    scheduler_output.rows,
                    states,
                    resuming=scheduler_output.resuming,
                )
            return async_output

    def finish_batch_async(
        self,
        scheduler_output: SchedulerOutput,
        async_output: AsyncBatchOutput,
    ) -> None:
        """Wait for an in-flight batch's D2H transfer and reconcile scheduler state."""
        with self._step_lock:
            try:
                outputs = async_output.get_output()
            except BackendFatalError as exc:
                self._drain_failed_in_flight(scheduler_output)
                self._stop_backend(exc)
                return
            except Exception as exc:
                with self._lock:
                    self._drain_failed_in_flight(scheduler_output)
                    self._fail_requests(scheduler_output.requests, exc)
                    self._prune_running()
                return

            if not isinstance(outputs, Sequence) or len(outputs) != len(scheduler_output.requests):
                self._drain_failed_in_flight(scheduler_output)
                self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
                return

            self.update_from_output(scheduler_output, outputs)

    def _drain_failed_in_flight(self, scheduler_output: SchedulerOutput) -> None:
        """Clear in-flight accounting for a batch whose async output raised."""
        with self._lock:
            for req, row in zip(scheduler_output.requests, scheduler_output.rows):
                count = len(row.tokens)
                req.num_in_flight_tokens = max(0, req.num_in_flight_tokens - count)
                if req.num_stale_output_tokens > 0:
                    req.num_stale_output_tokens = max(0, req.num_stale_output_tokens - count)
                elif row.sample and req.num_output_placeholders > 0:
                    req.num_output_placeholders = max(0, req.num_output_placeholders - 1)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        outputs: Sequence[tuple[int | None, object, bool]],
    ) -> None:
        """Apply model outputs to scheduled requests and prune finished work."""
        with self._lock:
            if not scheduler_output.is_empty:
                self._processed_step_seq = scheduler_output.sched_step_seq

            stopped_preempted: list[Request] = []
            for req, row, output in zip(
                scheduler_output.requests, scheduler_output.rows, outputs
            ):
                count = len(row.tokens)
                req.num_in_flight_tokens = max(0, req.num_in_flight_tokens - count)
                output_is_stale = False
                if req.num_stale_output_tokens > 0:
                    output_is_stale = True
                    req.num_stale_output_tokens -= count
                    assert req.num_stale_output_tokens >= 0

                if req.status in (RequestStatus.FINISHED, RequestStatus.FAILED):
                    continue
                if req.status == RequestStatus.CANCELLED:
                    if req.num_in_flight_tokens == 0 and not req.ready.is_set():
                        self._cancel_request(req, req.error)
                    continue

                status_before = req.status
                try:
                    stopped = self._apply_output(
                        req, row, output, is_stale=output_is_stale
                    )
                except Exception as exc:
                    if status_before == RequestStatus.PREEMPTED:
                        try:
                            self._waiting.remove(req)
                        except ValueError:
                            pass
                        req.status = RequestStatus.FAILED
                        req.error = str(exc)
                        req.ready.set()
                    else:
                        self._fail_requests([req], exc)
                    continue

                if stopped:
                    if status_before == RequestStatus.PREEMPTED:
                        stopped_preempted.append(req)
                    self._finish(req)

            for req in stopped_preempted:
                try:
                    self._waiting.remove(req)
                except ValueError:
                    pass
            self._prune_running()

    def step(self) -> bool:
        """Run one synchronous scheduling iteration under the execution lock."""
        with self._step_lock:
            return self._step_once()

    def _step_once(self) -> bool:
        """Plan a token batch, execute it synchronously, then reconcile queues."""
        scheduler_output = self.schedule()
        if scheduler_output.is_empty:
            return False
        self._execute_sync_output(scheduler_output)
        return True

    def _execute_sync_output(self, scheduler_output: SchedulerOutput) -> None:
        """Execute a scheduled batch synchronously with split/retry recovery."""
        try:
            outputs = self._call_backend_sync(
                scheduler_output.rows, finished_req_ids=scheduler_output.finished_req_ids
            )
        except BackendFatalError as exc:
            with self._lock:
                self._rollback_scheduled_output(scheduler_output)
            self._stop_backend(exc)
            return
        except Exception as exc:
            with self._lock:
                self._rollback_scheduled_output(scheduler_output)
            self._recover_failed_batch(scheduler_output, exc)
            return

        if not isinstance(outputs, Sequence) or len(outputs) != len(scheduler_output.requests):
            with self._lock:
                self._rollback_scheduled_output(scheduler_output)
            self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
            return

        with self._lock:
            states = [state for _, state, _ in outputs]
            self._on_batch_launched(
                scheduler_output.requests,
                scheduler_output.rows,
                states,
                resuming=scheduler_output.resuming,
            )
        self.update_from_output(scheduler_output, outputs)

    def _recover_failed_batch(
        self,
        scheduler_output: SchedulerOutput,
        initial_error: Exception,
    ) -> None:
        """Handle retryable errors from a rolled-back batch synchronously."""
        deferred: list[Request] = []
        scheduled = dict(scheduler_output.scheduled_tokens)
        batch = list(scheduler_output.requests)
        pending: list[list[Request]] = []

        if isinstance(initial_error, RequestBatchError):
            if not 0 <= initial_error.row < len(batch):
                self._stop_backend(BackendFatalError("backend reported an invalid batch row"))
                return
            self._fail_requests([batch[initial_error.row]], initial_error)
            remaining = [
                req
                for i, req in enumerate(batch)
                if i != initial_error.row and req.status == RequestStatus.RUNNING
            ]
            if remaining:
                pending.append(remaining)
        elif isinstance(initial_error, (KVBatchCapacityError, BackendBatchOutOfMemory)):
            active = [req for req in batch if req.status == RequestStatus.RUNNING]
            if len(active) > 1:
                mid = len(active) // 2
                pending.extend((active[mid:], active[:mid]))
            elif active:
                self._handle_single_retry_error(
                    active[0], scheduled, initial_error, deferred, pending
                )
        else:
            self._fail_requests(
                [req for req in batch if req.status == RequestStatus.RUNNING], initial_error
            )

        while pending:
            sub_batch = [req for req in pending.pop() if req.status == RequestStatus.RUNNING]
            if not sub_batch:
                continue
            sub_allocs: dict[str, SlotAllocationRecord] = {}
            sub_new_blocks: dict[str, tuple[int, ...]] = {}
            sub_replaced: set[str] = set()
            with self._lock:
                if self._scheduler_allocates_kv:
                    alloc_failed: Exception | None = None
                    allocated_reqs: list[Request] = []
                    for req in sub_batch:
                        try:
                            self._allocate_slots_for_request(
                                req,
                                scheduled[req.request_id],
                                is_new=(req.state is None),
                                allocations=sub_allocs,
                                new_block_ids=sub_new_blocks,
                                replaced_rows=sub_replaced,
                            )
                            allocated_reqs.append(req)
                        except KVCacheOutOfBlocks as exc:
                            alloc_failed = KVBatchCapacityError(str(exc))
                            break
                    if alloc_failed is not None:
                        for done_req in allocated_reqs:
                            self._rollback_allocation(done_req, sub_allocs.get(done_req.request_id))
                        if len(sub_batch) > 1:
                            mid = len(sub_batch) // 2
                            pending.extend((sub_batch[mid:], sub_batch[:mid]))
                        else:
                            self._handle_single_retry_error(
                                sub_batch[0], scheduled, alloc_failed, deferred, pending
                            )
                        continue
                sub_rows = [
                    self._batch_input(
                        req,
                        scheduled[req.request_id],
                        allocation=sub_allocs.get(req.request_id),
                        new_blocks=sub_new_blocks.get(req.request_id, ()),
                        resumed_from_preemption=(
                            req.request_id in scheduler_output.resuming
                            or req.request_id in sub_replaced
                        ),
                    )
                    for req in sub_batch
                ]
                sub_finished = set(self._finished_req_ids)
                self._finished_req_ids.clear()
                sub_output = SchedulerOutput(
                    sched_step_seq=self._sched_step_seq,
                    requests=sub_batch,
                    scheduled_tokens={req.request_id: scheduled[req.request_id] for req in sub_batch},
                    rows=sub_rows,
                    resuming=scheduler_output.resuming,
                    total_num_scheduled_tokens=sum(len(row.tokens) for row in sub_rows),
                    new_block_ids=sub_new_blocks,
                    finished_req_ids=sub_finished,
                    allocations=sub_allocs,
                )
                self._update_after_schedule(sub_output)
            try:
                outputs = self._call_backend_sync(sub_rows, finished_req_ids=sub_finished)
            except RequestBatchError as exc:
                with self._lock:
                    self._rollback_scheduled_output(sub_output)
                if not 0 <= exc.row < len(sub_batch):
                    self._stop_backend(BackendFatalError("backend reported an invalid batch row"))
                    break
                self._fail_requests([sub_batch[exc.row]], exc)
                pending.append(sub_batch[: exc.row] + sub_batch[exc.row + 1 :])
                continue
            except (KVBatchCapacityError, BackendBatchOutOfMemory) as exc:
                with self._lock:
                    self._rollback_scheduled_output(sub_output)
                if len(sub_batch) > 1:
                    mid = len(sub_batch) // 2
                    pending.extend((sub_batch[mid:], sub_batch[:mid]))
                    continue
                self._handle_single_retry_error(sub_batch[0], scheduled, exc, deferred, pending)
                continue
            except BackendFatalError as exc:
                with self._lock:
                    self._rollback_scheduled_output(sub_output)
                self._stop_backend(exc)
                break
            except Exception as exc:
                with self._lock:
                    self._rollback_scheduled_output(sub_output)
                self._fail_requests(sub_batch, exc)
                continue

            if not isinstance(outputs, Sequence) or len(outputs) != len(sub_batch):
                with self._lock:
                    self._rollback_scheduled_output(sub_output)
                self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
                break
            with self._lock:
                states = [state for _, state, _ in outputs]
                self._on_batch_launched(
                    sub_batch, sub_rows, states, resuming=scheduler_output.resuming
                )
            self.update_from_output(sub_output, outputs)

        with self._lock:
            self._requeue_deferred(deferred, scheduler_output.resuming)
            self._prune_running()

    def _handle_single_retry_error(
        self,
        req: Request,
        scheduled: dict[str, int],
        exc: Exception,
        deferred: list[Request],
        pending: list[list[Request]],
    ) -> None:
        count = scheduled[req.request_id]
        if isinstance(exc, KVBatchCapacityError):
            self._handle_capacity_error(req, count, exc, deferred)
        elif count > 1:
            limit = count // 2
            req._prefill_chunk_limit = limit
            req._prefill_full_chunk_streak = 0
            scheduled[req.request_id] = limit
            pending.append([req])
        else:
            self._fail_requests([req], exc)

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
            if (
                req.status == RequestStatus.CANCELLED
                and req.num_in_flight_tokens == 0
                and not req.ready.is_set()
            ):
                self._cancel_request(req, req.error)
        self._running = [req for req in self._running if req.status == RequestStatus.RUNNING]

    def _schedule_running(
        self,
        *,
        allocations: dict[str, SlotAllocationRecord],
        new_block_ids: dict[str, tuple[int, ...]],
        replaced_rows: set[str],
    ) -> tuple[dict[str, int], int, int, bool]:
        """Plan ready decodes before other running work and allocate/budget KV pages."""
        manager = self._kv_manager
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
                    req.num_tokens_with_placeholders,
                ),
            )
        )
        while pending and token_budget:
            req = pending[0]
            if req.status != RequestStatus.RUNNING:
                pending.popleft()
                continue
            # Async scheduling: avoid scheduling an extra step once in-flight
            # placeholders already reach max_tokens.
            if (
                req.num_output_placeholders > 0
                and len(req.output_tokens) + req.num_output_placeholders >= req.max_tokens
            ):
                pending.popleft()
                continue
            count = self._num_tokens_to_schedule(req, req.num_computed_tokens, token_budget)
            if count <= 0:
                pending.popleft()
                continue
            if self._scheduler_allocates_kv:
                try:
                    self._allocate_slots_for_request(
                        req,
                        count,
                        is_new=(req.state is None),
                        allocations=allocations,
                        new_block_ids=new_block_ids,
                        replaced_rows=replaced_rows,
                    )
                except KVCacheOutOfBlocks:
                    victim = self._preempt_running()
                    token_budget += scheduled.pop(victim.request_id, 0)
                    allocations.pop(victim.request_id, None)
                    new_block_ids.pop(victim.request_id, None)
                    replaced_rows.discard(victim.request_id)
                    preempted = True
                    if victim is req:
                        break
                    continue
                except ValueError as exc:
                    self._running.remove(req)
                    self._fail_requests([req], exc)
                    pending.popleft()
                    continue
                scheduled[req.request_id] = count
                token_budget -= count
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
        Mark any in-flight tokens as stale and zero output placeholders.
        Return false if cleanup fails and the request is marked failed.
        """
        try:
            self._release_request_state(req)
        except Exception as exc:
            self._fail_requests([req], exc)
            return False
        req.num_computed_tokens = 0
        req.prefix_cached_tokens = 0
        req._cached_prefix_blocks = 0
        req._prefill_chunk_limit = None
        req._prefill_full_chunk_streak = 0
        req._sync_block_table = False
        req.num_stale_output_tokens = req.num_in_flight_tokens
        req.num_output_placeholders = 0
        req.status = status
        return True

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
    def _batch_input(
        req: Request,
        count: int,
        *,
        allocation: SlotAllocationRecord | None = None,
        new_blocks: tuple[int, ...] = (),
        resumed_from_preemption: bool = False,
    ) -> ScheduledRequestInput:
        start = req.num_computed_tokens
        end = start + count
        total = req.num_tokens_with_placeholders
        sample = end == total
        placeholder_input = (
            req.num_output_placeholders > 0
            and count == 1
            and start >= req.num_tokens
            and end == total
        )
        if placeholder_input:
            tokens: Sequence[int] = (PLACEHOLDER_TOKEN_ID,)
            decode = True
        else:
            tokens = req.token_slice(start, end)
            has_existing_state = (
                (not allocation.created_table and not allocation.had_prefix_match)
                if allocation is not None
                else (req.state is not None)
            )
            decode = sample and count == 1 and bool(req.output_tokens) and has_existing_state
        return ScheduledRequestInput(
            tokens,
            req.state,
            req.prefix_match,
            sample,
            decode,
            request_id=req.request_id,
            placeholder_input=placeholder_input,
            block_table=allocation.table if allocation is not None else None,
            new_block_ids=new_blocks,
            old_token_count=allocation.previous_token_count if allocation is not None else start,
            resumed_from_preemption=resumed_from_preemption,
        )

    def _apply_output(
        self,
        req: Request,
        row: ScheduledRequestInput,
        output: tuple[int | None, object, bool],
        *,
        is_stale: bool = False,
    ) -> bool:
        """Validate and commit sampled output for one scheduled row."""
        token, _, backend_done = output
        if (token is not None) != row.sample:
            raise ValueError("backend sampling result does not match the scheduled token range")
        return self._update_request_with_output(
            req, row, token, backend_done, is_stale=is_stale
        )

    def _apply_sampled_token(
        self,
        req: Request,
        row: ScheduledRequestInput,
        token: int | None,
        backend_done: bool,
    ) -> bool:
        if token is not None:
            req.output_tokens.append(token)
            return backend_done or self._done(req)
        if req.status == RequestStatus.RUNNING:
            self._recover_prefill_chunk_limit(req, len(row.tokens))
        return False

    def _update_request_with_output(
        self,
        req: Request,
        row: ScheduledRequestInput,
        token: int | None,
        backend_done: bool,
        *,
        is_stale: bool = False,
    ) -> bool:
        """Update request tokens, prefix cache, and stop status for one output."""
        if req.status == RequestStatus.RUNNING and req.state is not None:
            self._cache_computed_blocks(req, req.num_computed_tokens)
        return self._apply_sampled_token(req, row, token, backend_done)

    def _cache_computed_blocks(self, req: Request, confirmed_tokens: int) -> None:
        cache = self.prefix_cache
        if cache is None or req.state is None:
            return
        full_blocks = min(confirmed_tokens // cache.block_size, cache.max_cached_blocks)
        if full_blocks <= req._cached_prefix_blocks:
            return
        if full_blocks > len(req._prefix_hashes):
            tokens = req.token_slice(0, full_blocks * cache.block_size)
            req._prefix_hashes = tuple(
                cache.block_hashes(tokens, previous_hashes=req._prefix_hashes)
            )
        cache.insert_hashes(islice(req._prefix_hashes, full_blocks), req.state.block_table)
        req._cached_prefix_blocks = full_blocks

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
        self,
        scheduled: dict[str, int],
        token_budget: int,
        reserved: int,
        *,
        allocations: dict[str, SlotAllocationRecord],
        new_block_ids: dict[str, tuple[int, ...]],
        replaced_rows: set[str],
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
            count, blocks = allocation
            if self._scheduler_allocates_kv:
                try:
                    self._allocate_slots_for_request(
                        req,
                        count,
                        is_new=True,
                        allocations=allocations,
                        new_block_ids=new_block_ids,
                        replaced_rows=replaced_rows,
                    )
                except KVCacheOutOfBlocks:
                    self._release_request_state(req)
                    req.num_computed_tokens = 0
                    req.prefix_cached_tokens = 0
                    req._cached_prefix_blocks = 0
                    break
            else:
                reserved += blocks
            self._waiting.remove(req)
            if req.status == RequestStatus.PREEMPTED:
                resuming.add(req.request_id)
            req.status = RequestStatus.RUNNING
            self._running.append(req)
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
        req._cached_prefix_blocks = match.matched_tokens // manager.block_size
        return count, blocks

    def _num_tokens_to_schedule(self, req: Request, computed_tokens: int, token_budget: int) -> int:
        return min(
            req.num_tokens_with_placeholders - computed_tokens,
            self._chunk_limit(req),
            token_budget,
        )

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
        req.num_output_placeholders = 0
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
        clear_prev = getattr(self.backend, "clear_prev_sampled", None)
        if clear_prev is not None:
            clear_prev((req.request_id,))
        self._finished_req_ids.add(req.request_id)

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
            if isinstance(state, ScheduledKVState):
                if manager is not None and not state.block_table.released:
                    try:
                        manager.release(state.block_table)
                    except Exception as exc:
                        errors.append(exc)
            else:
                release_state = getattr(self.backend, "release_state", None)
                if release_state is not None:
                    try:
                        release_state(state)
                    except Exception as exc:
                        errors.append(exc)
                        if (
                            manager is not None
                            and state_table is not None
                            and not state_table.released
                        ):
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
        req.num_output_placeholders = 0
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
                req.num_output_placeholders = 0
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
                "async_scheduling": self.is_async_scheduler,
            }
            if self.prefix_cache is not None:
                stats["prefix_cache"] = self.prefix_cache.snapshot()
            return stats
