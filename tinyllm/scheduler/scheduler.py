"""Continuous batching with KV-aware admission and token-budgeted prefill."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from itertools import count, islice
from threading import Lock, RLock
from typing import Any

from ..config import EngineConfig
from ..core import Request, RequestStatus
from ..kv_cache import ExactPrefixCache, KVBatchCapacityError
from ..model_executor.interfaces import (
    BackendBatchOutOfMemory, BackendFatalError, ModelBackend, RequestBatchError, is_eos_token,
)


_PREFILL_SUCCESSES_BEFORE_GROWTH = 3
_MAX_WAITING_HEAD_BYPASSES = 2


class Scheduler:
    def __init__(self, backend: ModelBackend, config: EngineConfig | None = None):
        """Initialize the request queues, scheduling locks, and optional prefix cache."""
        self.backend = backend
        self.config = config or EngineConfig()
        self.max_num_seqs = self.config.max_num_seqs
        self._next_arrival_order = count()
        self._waiting: deque[Request] = deque()
        self._running: list[Request] = []
        self._kv_blocked: dict[str, tuple[int, str]] = {}
        self._preemption_count = 0
        self._replay_count = 0
        self._kv_blocked_events = 0
        self._lock = RLock()
        # Serialize the full scheduler step, including calls into the backend.
        # _lock only protects scheduler state and is deliberately released
        # around model execution.
        self._step_lock = Lock()
        self._closed = False
        self._backend_error: str | None = None
        self._prefill_rotation = 0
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
            if self.config.enable_prefix_caching and manager is not None else None
        )

    def add_request(self, prompt: str, max_tokens: int = 32) -> Request:
        """Validate and tokenize a prompt, then enqueue its request in submission order.

        Tokenization and prefix hashing happen outside the state lock. The
        scheduler checks again for shutdown before publishing the new request.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        with self._lock:
            self._check_open()
        prompt_tokens = tuple(self.backend.encode(prompt))
        if not prompt_tokens:
            raise ValueError("prompt must tokenize to at least one token")
        if len(prompt_tokens) + max_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        req = Request(prompt, max_tokens, prompt_tokens=prompt_tokens)
        if self._kv_manager is not None and self._max_request_blocks(req) > self._kv_manager.num_blocks:
            raise ValueError("request exceeds the total KV block pool capacity")
        if self.prefix_cache is not None:
            req._prefix_hashes = tuple(self.prefix_cache.block_hashes(prompt_tokens))
        with self._lock:
            self._check_open()
            req._arrival_order = next(self._next_arrival_order)
            self._waiting.append(req)
        return req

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
            with self._lock:
                pending = list(self._waiting) + list(self._running)
                self._waiting.clear()
                self._running.clear()
                self._kv_blocked.clear()
                for req in pending:
                    self._cancel_request(req, "engine shutdown")

    def step(self) -> None:
        """Run one scheduling iteration under the lock that serializes backend work."""
        with self._step_lock:
            self._step_once()

    def _step_once(self) -> None:
        """Admit work, run decode before prefill, then reconcile the request queues.

        Hold the state lock while choosing work and applying queue changes.
        Release it around backend calls so submissions and cancellations can
        continue. The step lock remains held for the entire iteration.
        """
        with self._lock:
            if self._closed and not self._running:
                return
            cancelled = [r for r in self._running if r.status == RequestStatus.CANCELLED]
            for req in cancelled:
                self._cancel_request(req, req.error)
            self._running = [r for r in self._running if r.status == RequestStatus.RUNNING]
            self._update_kv_blocked()
            if not self._closed and not self._kv_blocked:
                self._admit_waiting()
            decoding = [
                r for r in self._running
                if r.status == RequestStatus.RUNNING
                and r.request_id not in self._kv_blocked
                and r.state is not None
                and r.prefill_cursor >= len(r._prefill_tokens)
                and r.output_tokens
            ]
            prefilling = [
                r for r in self._running
                if r.status == RequestStatus.RUNNING
                and r.request_id not in self._kv_blocked
                and r.prefill_cursor < len(r._prefill_tokens)
            ]

        deferred: list[Request] = []
        requeued: list[Request] = []
        # Decode receives priority so long prompts cannot pause active output.
        self._run_batch(decoding, self._decode_batch, self._apply_decode, deferred, preempted=requeued)

        if self._backend_error is None:
            remaining_tokens = max(0, self.config.max_num_batched_tokens - len(decoding))
            chunks = self._select_prefill_chunks(prefilling, remaining_tokens)
            if chunks:
                metadata = {req.request_id: (chunk, final) for req, chunk, final in chunks}

                def prefill(batch: list[Request]) -> list[tuple[int | None, object]]:
                    """Build backend arguments for the selected rows of this prefill attempt."""
                    return self.backend.prefill_chunk(
                        [metadata[req.request_id][0] for req in batch],
                        [req.state for req in batch],
                        [req.prefix_match for req in batch],
                        [metadata[req.request_id][1] for req in batch],
                        prefill_backend=self.config.prefill_backend,
                    )

                def apply_prefill(req: Request, output: tuple[int | None, object]) -> None:
                    """Apply one result using the chunk length from the successful attempt."""
                    self._apply_prefill(req, len(metadata[req.request_id][0]), output)

                def shrink_prefill(req: Request) -> bool:
                    """Halve this request's chunk after OOM, if at least one token can remain."""
                    chunk, _ = metadata[req.request_id]
                    limit = len(chunk) // 2
                    if limit == 0:
                        return False
                    req._prefill_chunk_limit = limit
                    req._prefill_full_chunk_streak = 0
                    metadata[req.request_id] = (chunk[:limit], False)
                    return True

                self._run_batch(
                    [item[0] for item in chunks], prefill, apply_prefill, deferred,
                    shrink_prefill=shrink_prefill,
                )

        with self._lock:
            # Defer queue insertion until the current decode and prefill attempts end.
            deferred_ids = {req.request_id for req in deferred}
            for req in self._running:
                if req.request_id not in deferred_ids or req.status != RequestStatus.RUNNING or self._closed:
                    continue
                if self._reset_for_requeue(req):
                    requeued.append(req)
            for req in self._running:
                if req.status == RequestStatus.CANCELLED and not req.ready.is_set():
                    self._cancel_request(req, req.error)
            self._running = [r for r in self._running if r.status == RequestStatus.RUNNING]
            self._update_kv_blocked()
            if self._kv_blocked:
                self._preempt_newest(requeued)
            if requeued:
                self._waiting.extend(requeued)
                self._waiting = deque(sorted(self._waiting, key=lambda req: req._arrival_order))

    def _preempt_newest(self, requeued: list[Request]) -> bool:
        """Preempt the newest active request with KV blocks under the state lock.

        If none hold blocks, preempt the newest active request. Release its KV
        and stage it for requeue if cleanup succeeds. Return whether a victim
        was found, even if cleanup failed.
        """
        victim = max(
            (req for req in self._running if req.status == RequestStatus.RUNNING),
            key=lambda req: (self._allocated_blocks(req) > 0, req._arrival_order),
            default=None,
        )
        if victim is None:
            return False
        self._running.remove(victim)
        self._preemption_count += 1
        self._kv_blocked.pop(victim.request_id, None)
        if self._reset_for_requeue(victim):
            requeued.append(victim)
        return True

    def _make_decode_room(self, error: KVBatchCapacityError, requeued: list[Request]) -> bool:
        """Try reclaiming cached pages or preempting a request before retrying decode.

        The return value indicates whether to retry the reservation. The next
        backend attempt determines whether the remaining rows fit.
        """
        manager = self._kv_manager
        required = error.required_blocks
        if manager is None or required is None:
            return False
        with self._lock:
            cache = self.prefix_cache
            if cache is not None and manager.free_blocks < required:
                if cache.ensure_free_blocks(required, keep=()):
                    return True
            return self._preempt_newest(requeued)

    def _reset_for_requeue(self, req: Request) -> bool:
        """Release KV and reset admission and prefill progress for a waiting request.

        Keep emitted tokens so a preempted decode can rebuild its context.
        Return false if cleanup fails and the request is marked failed.
        """
        try:
            self._release_request_state(req)
        except Exception as exc:
            self._fail_requests([req], exc)
            return False
        if req.output_tokens:
            # The last sampled token is still the input to the next decode step.
            req._replay_tokens = (*req.prompt_tokens, *req.output_tokens[:-1])
        req.prefill_cursor = 0
        req.prefix_cached_tokens = 0
        req._admission_bypasses = 0
        req._prefill_chunk_limit = None
        req._prefill_full_chunk_streak = 0
        req.status = RequestStatus.WAITING
        return True

    def _update_kv_blocked(self) -> None:
        """Refresh pending KV waits under the state lock.

        Drop inactive requests, try reclaiming cache-owned pages, and unblock
        rows whose next reservation fits the current pool.
        """
        manager = self._kv_manager
        if not self._kv_blocked or manager is None:
            return
        active = {req.request_id for req in self._running}
        self._kv_blocked = {
            request_id: blocked for request_id, blocked in self._kv_blocked.items()
            if request_id in active
        }
        if not self._kv_blocked:
            return
        required = min(blocks for blocks, _ in self._kv_blocked.values())
        if manager.free_blocks < required and self.prefix_cache is not None:
            self.prefix_cache.ensure_free_blocks(required, keep=())
        free = manager.free_blocks
        self._kv_blocked = {
            request_id: blocked for request_id, blocked in self._kv_blocked.items()
            if blocked[0] > free
        }

    def _decode_batch(self, batch: list[Request]) -> list[tuple[int, object, bool]]:
        """Feed each request's last emitted token and current KV state to decode."""
        return self.backend.decode_step(
            [req.output_tokens[-1] for req in batch], [req.state for req in batch],
        )

    def _run_batch(
        self,
        requests: list[Request],
        execute: Callable[[list[Request]], Sequence[Any]],
        apply: Callable[[Request, Any], None],
        deferred: list[Request],
        *,
        shrink_prefill: Callable[[Request], bool] | None = None,
        preempted: list[Request] | None = None,
    ) -> None:
        """Execute a batch and apply successful outputs one row at a time.

        Retry healthy rows after a row error. On decode KV pressure, try to
        reclaim or preempt before falling back to smaller batches. Single-row
        capacity errors can defer an unstarted request or block an active
        request. A single-row prefill OOM can also shrink its chunk. Apply
        results under the state lock and stop scheduling on a fatal backend error.
        """
        pending = [requests]
        while pending:
            batch = [req for req in pending.pop() if req.status == RequestStatus.RUNNING]
            if not batch:
                continue
            try:
                outputs = execute(batch)
            except RequestBatchError as exc:
                if not 0 <= exc.row < len(batch):
                    self._stop_backend(BackendFatalError("backend reported an invalid batch row"))
                    return
                self._fail_requests([batch[exc.row]], exc)
                pending.append(batch[:exc.row] + batch[exc.row + 1:])
            except (KVBatchCapacityError, BackendBatchOutOfMemory) as exc:
                # Both errors guarantee that this attempt left input KV state reusable.
                if (
                    isinstance(exc, KVBatchCapacityError)
                    and preempted is not None
                    and self._make_decode_room(exc, preempted)
                ):
                    pending.append(batch)
                elif len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend((batch[mid:], batch[:mid]))
                elif isinstance(exc, KVBatchCapacityError):
                    req = batch[0]
                    if req.state is None:
                        deferred.extend(batch)
                    elif self._kv_manager is not None and exc.required_blocks is not None:
                        with self._lock:
                            if req.status == RequestStatus.RUNNING:
                                if req.request_id not in self._kv_blocked:
                                    self._kv_blocked_events += 1
                                self._kv_blocked[req.request_id] = (exc.required_blocks, str(exc))
                    else:
                        self._fail_requests(batch, exc)
                elif shrink_prefill is not None and shrink_prefill(batch[0]):
                    pending.append(batch)
                else:
                    self._fail_requests(batch, exc)
            except BackendFatalError as exc:
                self._stop_backend(exc)
                return
            except Exception as exc:
                self._fail_requests(batch, exc)
            else:
                if not isinstance(outputs, Sequence) or len(outputs) != len(batch):
                    self._stop_backend(BackendFatalError("backend returned the wrong batch size"))
                    return
                for req, output in zip(batch, outputs):
                    with self._lock:
                        try:
                            apply(req, output)
                        except Exception as exc:
                            self._fail_requests([req], exc)

    def _apply_decode(self, req: Request, output: tuple[int, object, bool]) -> None:
        """Apply one decode result under the state lock and handle cancellation or completion."""
        token, state, backend_done = output
        req.state = state
        if req.status == RequestStatus.CANCELLED:
            self._release_request_state(req)
            req.ready.set()
        else:
            req.output_tokens.append(token)
            if backend_done or self._done(req):
                self._finish(req)

    def _apply_prefill(self, req: Request, chunk_size: int, output: tuple[int | None, object]) -> None:
        """Advance one request's prefill cursor and adopt its KV state under the state lock.

        A returned token starts decode or finishes the request. Replay chunks
        rebuild KV while preserving the tokens that were already emitted.
        """
        token, state = output
        if req._replay_tokens is not None and req.prefill_cursor == req.prefix_cached_tokens:
            self._replay_count += 1
        req.state = state
        req.prefill_cursor += chunk_size
        req.prefill_chunks += 1
        req.prefix_match = None
        if req.status == RequestStatus.CANCELLED:
            self._release_request_state(req)
            req.ready.set()
        elif token is None:
            if req._replay_tokens is not None and req.prefill_cursor >= len(req._replay_tokens):
                req._replay_tokens = None
            self._recover_prefill_chunk_limit(req, chunk_size)
        else:
            if self.prefix_cache is not None:
                self.prefix_cache.insert_hashes(req._prefix_hashes, state.block_table)
            req.output_tokens.append(token)
            if self._done(req):
                self._finish(req)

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

    def _admission_blocks(self, req: Request) -> int:
        """Budget KV for the prompt or replay before deducting prefix hits."""
        # A resumed request also needs room to consume its last sampled token.
        return self._blocks_for_tokens(len(req._prefill_tokens) + int(req._replay_tokens is not None))

    def _blocks_for_tokens(self, tokens: int) -> int:
        """Round a token count up to whole blocks using the saved KV manager."""
        block_size = self._kv_manager.block_size
        return (tokens + block_size - 1) // block_size

    @staticmethod
    def _allocated_blocks(req: Request) -> int:
        """Count blocks in the request's KV state or retained prefix match."""
        table = getattr(req.state, "block_table", None)
        if table is None and req.prefix_match is not None:
            table = req.prefix_match.block_table
        return table.num_blocks if table is not None else 0

    def _admit_waiting(self) -> None:
        """Move fitting requests into the running queue under the state lock.

        Account for unfinished prefill and the concurrent admission watermark.
        Prefer the queue head and limit both lookahead and bypasses.
        """
        reserved = 0
        if self._kv_manager is not None:
            for req in self._running:
                if req.prefill_cursor >= len(req._prefill_tokens):
                    continue
                reserved += self._admission_blocks(req) - self._allocated_blocks(req)

        scan_limit = self.config.admission_scan_limit
        while self._waiting and len(self._running) < self.max_num_seqs:
            head = self._waiting[0]
            limit = 1 if head._admission_bypasses >= _MAX_WAITING_HEAD_BYPASSES else scan_limit
            watermark = self._kv_admission_watermark_blocks if self._running else 0
            candidate = self._find_admission(reserved + watermark, limit)
            if candidate is None:
                break
            index, blocks = candidate
            req = self._waiting[index]
            del self._waiting[index]
            # Removing a later entry must not extend this head's lookahead window.
            scan_limit = scan_limit - 1 if index else self.config.admission_scan_limit
            if blocks is None:
                continue
            if index:
                head._admission_bypasses += 1
            req.status = RequestStatus.RUNNING
            self._running.append(req)
            reserved += blocks

    def _find_admission(self, reserved: int, limit: int) -> tuple[int, int | None] | None:
        """Scan the queue window and return an index and its additional KV budget.

        Use a cheap capacity bound before checking prefix hits and eviction.
        An index paired with None identifies a failed request to remove. A
        bare None means the scan found no candidate.
        """
        manager = self._kv_manager
        budget = 0 if manager is None else manager.free_blocks - reserved
        if self.prefix_cache is not None:
            # A cached page can contribute either a hit or an eviction.
            budget += self.prefix_cache.cached_blocks
        for index, req in enumerate(islice(self._waiting, limit)):
            blocks = self._admission_blocks(req) if manager is not None else 0
            if blocks > budget:
                continue
            try:
                additional_blocks = self._reserve_request(req, reserved, blocks)
            except Exception as exc:
                req.status = RequestStatus.FAILED
                req.error = str(exc)
                req.ready.set()
                return index, None
            if additional_blocks is not None:
                return index, additional_blocks
        return None

    def _reserve_request(self, req: Request, reserved: int, blocks: int) -> int | None:
        """Confirm that a request fits and retain its matched prefix pages.

        Return the number of additional blocks to count against the current
        admission budget, or None if the request cannot fit even after eviction.
        """
        manager = self._kv_manager
        if manager is None:
            return 0
        cache = self.prefix_cache
        if cache is None:
            return blocks if reserved + blocks <= manager.free_blocks else None

        matched = cache.lookup_hashes(req._prefix_hashes, prompt_length=len(req._prefill_tokens))
        blocks -= len(matched)
        if not cache.ensure_free_blocks(reserved + blocks, keep={block_id for _, block_id in matched}):
            return None
        # A match owns its pages until the first prefill chunk consumes it.
        req.prefix_match = match = cache.retain_match(matched)
        req.prefix_cached_tokens = match.matched_tokens
        req.prefill_cursor = match.matched_tokens
        return blocks

    def _select_prefill_chunks(
        self, requests: list[Request], token_budget: int
    ) -> list[tuple[Request, list[int], bool]]:
        """Choose prefill chunks in rotating order within the remaining token budget.

        Each result carries the tokens to process and whether the backend
        should return the first generated token after processing them.
        """
        requests = [r for r in requests
                    if r.status == RequestStatus.RUNNING and r.prefill_cursor < len(r._prefill_tokens)]
        if not requests or token_budget <= 0:
            return []
        start = self._prefill_rotation % len(requests)
        ordered = requests[start:] + requests[:start]
        selected: list[tuple[Request, list[int], bool]] = []
        remaining = token_budget
        for req in ordered:
            prefill_tokens = req._prefill_tokens
            pending = len(prefill_tokens) - req.prefill_cursor
            chunk_limit = req._prefill_chunk_limit or self.config.prefill_chunk_size
            count = min(chunk_limit, pending, remaining)
            if count <= 0:
                break
            end = req.prefill_cursor + count
            selected.append((req, list(prefill_tokens[req.prefill_cursor:end]),
                             end == len(prefill_tokens) and req._replay_tokens is None))
            remaining -= count
        if selected:
            self._prefill_rotation = (start + 1) % len(requests)
        return selected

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

    def _release_prefix_match(self, req: Request) -> None:
        """Drop a prefix match and release the request's temporary block references."""
        match = req.prefix_match
        req.prefix_match = None
        table = getattr(match, "block_table", None)
        if self._kv_manager is not None and table is not None and not table.released:
            self._kv_manager.release(table)

    def _release_request_state(self, req: Request) -> None:
        """Clear replay and release both the request state and any separate prefix match.

        A prefix table shared with the current state is released through that
        state. If backend cleanup fails, try the saved manager and report errors.
        """
        req._replay_tokens = None
        state_table = getattr(req.state, "block_table", None)
        match_table = getattr(req.prefix_match, "block_table", None)
        errors: list[Exception] = []
        if match_table is not None and match_table is not state_table:
            try:
                self._release_prefix_match(req)
            except Exception as exc:
                errors.append(exc)
        else:
            req.prefix_match = None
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
                    if (
                        self._kv_manager is not None
                        and state_table is not None
                        and not state_table.released
                    ):
                        try:
                            self._kv_manager.release(state_table)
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
            if req.status in (RequestStatus.FINISHED, RequestStatus.FAILED, RequestStatus.CANCELLED):
                return
            if req.status == RequestStatus.WAITING:
                try:
                    self._waiting.remove(req)
                except ValueError:
                    pass
                self._cancel_request(req, "request cancelled")
                return
            req.status = RequestStatus.CANCELLED

    def clear_prefix_cache(self) -> None:
        """Wait for the current step and drop the prefix cache's KV references."""
        with self._step_lock:
            if self.prefix_cache is not None:
                self.prefix_cache.clear()

    def stats(self) -> dict[str, Any]:
        """Return current queue sizes and cumulative scheduler and cache counters."""
        with self._lock:
            stats = {
                "waiting": len(self._waiting),
                "running": len(self._running),
                "kv_blocked": len(self._kv_blocked),
                "preemption_count": self._preemption_count,
                "replay_count": self._replay_count,
                "kv_blocked_events": self._kv_blocked_events,
                "max_num_seqs": self.max_num_seqs,
                "max_model_len": self.config.max_model_len,
                "max_num_batched_tokens": self.config.max_num_batched_tokens,
                "prefill_chunk_size": self.config.prefill_chunk_size,
                "prefill_backend": self.config.prefill_backend,
            }
            if self.prefix_cache is not None:
                stats["prefix_cache"] = self.prefix_cache.snapshot()
            return stats
