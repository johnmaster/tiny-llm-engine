"""Public engine API and scheduler worker lifecycle."""

from __future__ import annotations

from collections import deque
from threading import Event, RLock, Thread, current_thread

from tinyllm.config import EngineConfig
from tinyllm.core import Request, RequestStatus
from tinyllm.model_executor.interfaces import AsyncBatchOutput, ModelBackend
from tinyllm.scheduler import AsyncScheduler, Scheduler, SchedulerOutput


_SCHEDULER_POLL_INTERVAL = 0.001


def _supports_async_scheduling(backend: ModelBackend) -> bool:
    if not hasattr(backend, "execute_batch_async"):
        return False
    return bool(getattr(backend, "supports_async_scheduling", True))


class LLMEngine:
    def __init__(
        self,
        backend: ModelBackend,
        config: EngineConfig | None = None,
        *,
        max_num_seqs: int | None = None,
    ) -> None:
        self.backend = backend
        if config is not None and max_num_seqs is not None:
            raise ValueError("pass either config or max_num_seqs, not both")
        if config is None:
            config = EngineConfig(max_num_seqs=8 if max_num_seqs is None else max_num_seqs)
        self.config = config
        self.async_scheduling = config.async_scheduling and _supports_async_scheduling(backend)

        if self.async_scheduling:
            self._scheduler: Scheduler = AsyncScheduler(backend, config=config)
            self._batch_queue_size = 2
            self._batch_queue: deque[tuple[SchedulerOutput, AsyncBatchOutput]] | None = deque(
                maxlen=self._batch_queue_size
            )
            self._step_fn = self._step_with_batch_queue
        else:
            self._scheduler = Scheduler(backend, config=config)
            self._batch_queue_size = 1
            self._batch_queue = None
            self._step_fn = self._scheduler.step

        self._stop = Event()
        self._wakeup = Event()
        self._shutdown_complete = Event()
        self._lifecycle_lock = RLock()
        self._closed = False
        self._thread: Thread | None = None

    def submit(self, prompt: str, max_tokens: int = 32, *, priority: int = 0) -> Request:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("cannot submit a request after engine shutdown")
            req = self._scheduler.add_request(prompt, max_tokens, priority=priority)
            self._wakeup.set()
            self.start()
            return req

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("cannot start an engine after shutdown")
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = Thread(target=self._loop, daemon=True, name="tinyllm-scheduler")
            self._thread.start()

    def step(self) -> bool:
        """Execute one engine step (synchronous or pipelined via ``batch_queue``)."""
        return self._step_fn()

    def _step_with_batch_queue(self) -> bool:
        """Schedule and overlap execution using a 2-slot batch queue (vLLM style).

        1. While the batch queue has room, schedule and asynchronously launch a
           new batch without waiting for the previous batch's D2H transfer.
        2. Once the queue is full (or no additional batch can be scheduled), pop
           the oldest in-flight batch, wait for its output, and update scheduler
           state.
        """
        batch_queue = self._batch_queue
        assert batch_queue is not None
        assert len(batch_queue) < self._batch_queue_size

        scheduled_work = False
        if self._scheduler.has_requests():
            scheduler_output = self._scheduler.schedule()
            if not scheduler_output.is_empty:
                scheduled_work = True
                async_output = self._scheduler.launch_batch_async(
                    scheduler_output,
                    drain_in_flight=self._drain_batch_queue,
                )
                if async_output is not None:
                    batch_queue.appendleft((scheduler_output, async_output))
                    if len(batch_queue) < self._batch_queue_size and self._scheduler.has_requests():
                        return True
                else:
                    # launch_batch_async handled recovery synchronously after draining.
                    return True

        if not batch_queue:
            return scheduled_work

        scheduler_output, async_output = batch_queue.pop()
        self._scheduler.finish_batch_async(scheduler_output, async_output)
        return True

    def _drain_batch_queue(self) -> None:
        """Drain all in-flight batches in FIFO order."""
        batch_queue = self._batch_queue
        if not batch_queue:
            return
        while batch_queue:
            scheduler_output, async_output = batch_queue.pop()
            self._scheduler.finish_batch_async(scheduler_output, async_output)

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                self._wakeup.clear()
                did_work = self._step_fn()
                if not did_work and not self._stop.is_set():
                    self._wakeup.wait(_SCHEDULER_POLL_INTERVAL)
        finally:
            self._drain_batch_queue()

    def wait(self, req: Request, timeout: float | None = None) -> bool:
        """Wait until a submitted request reaches a terminal state."""
        return req.done.wait(timeout)

    def cancel(self, req: Request) -> None:
        """Cancel a request submitted to this engine."""
        self._scheduler.cancel(req)
        self._wakeup.set()

    def stats(self) -> dict[str, object]:
        """Return a snapshot of scheduler and cache counters."""
        return self._scheduler.stats()

    def clear_prefix_cache(self) -> None:
        """Clear cached KV prefixes after the current scheduler step finishes."""
        self._scheduler.clear_prefix_cache()

    def shutdown(self) -> None:
        """Stop accepting requests and wait for in-flight work before releasing KV storage."""
        with self._lifecycle_lock:
            thread = self._thread
            if thread is current_thread():
                raise RuntimeError("shutdown cannot be called from the scheduler worker thread")
            first_shutdown = not self._closed
            if first_shutdown:
                self._closed = True
                self._scheduler.begin_shutdown()
                self._stop.set()
                self._wakeup.set()

        if not first_shutdown:
            self._shutdown_complete.wait()
            return

        # Wait for in-flight model calls before releasing their KV tables.
        try:
            if thread is not None:
                thread.join()
            else:
                self._drain_batch_queue()
            self._release_resources()
        finally:
            self._shutdown_complete.set()

    def _release_resources(self) -> None:
        """Release request state, cached prefixes, and backend storage in order."""
        try:
            self._scheduler.finish_shutdown()
        finally:
            try:
                self._scheduler.clear_prefix_cache()
            finally:
                release_cache = getattr(self.backend, "release_kv_cache_storage", None)
                if release_cache is not None:
                    release_cache()

    def generate(
        self, prompt: str, max_tokens: int = 32, timeout: float = 300, *, priority: int = 0
    ) -> Request:
        req = self.submit(prompt, max_tokens, priority=priority)
        if not self.wait(req, timeout):
            self.cancel(req)
            raise TimeoutError(f"request {req.request_id} timed out")

        if req.status == RequestStatus.FAILED:
            raise RuntimeError(req.error)
        if req.status == RequestStatus.CANCELLED:
            raise RuntimeError(req.error or f"request {req.request_id} was cancelled")

        return req
