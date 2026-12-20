"""Batch scheduling output shared between the scheduler and engine loop."""

from __future__ import annotations

from dataclasses import dataclass, field

from tinyllm.core import Request
from tinyllm.kv_cache import BlockTable
from tinyllm.model_executor.interfaces import ScheduledRequestInput


@dataclass(frozen=True)
class SlotAllocationRecord:
    """Rollback metadata for scheduler-owned KV block allocations."""

    table: BlockTable
    previous_token_count: int
    appended_block_ids: tuple[int, ...]
    created_table: bool
    had_prefix_match: bool
    cow_copied: bool = False


@dataclass
class SchedulerOutput:
    """Scheduled batch plan produced by ``Scheduler.schedule()``."""

    sched_step_seq: int
    requests: list[Request] = field(default_factory=list)
    scheduled_tokens: dict[str, int] = field(default_factory=dict)
    rows: list[ScheduledRequestInput] = field(default_factory=list)
    resuming: set[str] = field(default_factory=set)
    total_num_scheduled_tokens: int = 0
    new_block_ids: dict[str, tuple[int, ...]] = field(default_factory=dict)
    finished_req_ids: set[str] = field(default_factory=set)
    allocations: dict[str, SlotAllocationRecord] = field(default_factory=dict, repr=False)

    @property
    def is_empty(self) -> bool:
        return self.total_num_scheduled_tokens == 0
