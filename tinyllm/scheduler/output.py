"""Batch scheduling output shared between the scheduler and engine loop."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import Request
from ..model_executor.interfaces import BatchInput


@dataclass
class SchedulerOutput:
    """Scheduled batch plan produced by ``Scheduler.schedule()``."""

    sched_step_seq: int
    requests: list[Request] = field(default_factory=list)
    scheduled_tokens: dict[str, int] = field(default_factory=dict)
    rows: list[BatchInput] = field(default_factory=list)
    resuming: set[str] = field(default_factory=set)
    total_num_scheduled_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return self.total_num_scheduled_tokens == 0
