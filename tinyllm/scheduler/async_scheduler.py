"""Asynchronous scheduler ported from vLLM's v1 AsyncScheduler design.

Advances request state optimistically with output token placeholders right after
scheduling so the engine can schedule and launch step ``t + 1`` while step ``t``
is still executing on the device.
"""

from __future__ import annotations

from tinyllm.core import Request, RequestStatus
from tinyllm.model_executor.interfaces import ScheduledRequestInput
from tinyllm.scheduler.output import SchedulerOutput
from tinyllm.scheduler.scheduler import Scheduler


class AsyncScheduler(Scheduler):
    """Scheduler that overlaps step ``t + 1`` scheduling/launch with step ``t`` execution."""

    is_async_scheduler: bool = True

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        for req, row in zip(scheduler_output.requests, scheduler_output.rows):
            if not row.sample:
                continue
            # This step will sample one new token; reserve a placeholder slot so
            # the next step can schedule decode immediately without waiting for D2H.
            req.num_output_placeholders += 1

    def _rollback_scheduled_row(self, req: Request, row: ScheduledRequestInput) -> None:
        super()._rollback_scheduled_row(req, row)
        if row.sample:
            req.num_output_placeholders = max(0, req.num_output_placeholders - 1)

    def _update_request_with_output(
        self,
        req: Request,
        row: ScheduledRequestInput,
        token: int | None,
        backend_done: bool,
        *,
        is_stale: bool = False,
    ) -> bool:
        status_before_update = req.status
        stopped = self._apply_sampled_token(req, row, token, backend_done)

        # Placeholders were zeroed at preemption; a stale delivery must not
        # decrement them (which would underflow).
        if not is_stale and token is not None:
            req.num_output_placeholders -= 1
            assert req.num_output_placeholders >= 0

        # Only cache blocks whose tokens have both completed execution and been
        # confirmed on the host. Preempted requests are skipped.
        if status_before_update == RequestStatus.RUNNING and req.block_table is not None:
            confirmed = min(
                req.num_computed_tokens - req.num_in_flight_tokens,
                req.num_computed_tokens - req.num_output_placeholders,
                req.num_tokens,
            )
            self._cache_computed_blocks(req, confirmed)

        return stopped
