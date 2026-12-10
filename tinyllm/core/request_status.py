"""Lifecycle states for an inference request."""
from enum import Enum


class RequestStatus(str, Enum):
    WAITING = "waiting"
    PREEMPTED = "preempted"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def __str__(self) -> str:
        return self.value
