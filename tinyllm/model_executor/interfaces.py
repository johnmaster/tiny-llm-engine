"""Interface between scheduling and model execution."""

from __future__ import annotations
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..kv_cache import BlockTable


class RequestBatchError(ValueError):
    """A known invalid batch row detected before any request state changes."""

    def __init__(self, row: int, message: str) -> None:
        super().__init__(message)
        self.row = row


class BackendFatalError(RuntimeError):
    """Backend state cannot safely be used for further inference."""


class BackendBatchOutOfMemory(RuntimeError):
    """Execution ran out of memory and left input state safe to retry."""


PLACEHOLDER_TOKEN_ID = -1


def is_eos_token(token: int, eos_token_id: int | Sequence[int] | None) -> bool:
    """Check a generated token against the backend's configured EOS IDs."""
    if isinstance(eos_token_id, Sequence):
        return token in eos_token_id
    return token == eos_token_id


@dataclass
class ScheduledKVState:
    """Request KV block table ownership managed directly by the scheduler."""

    block_table: BlockTable

    @property
    def token_count(self) -> int:
        return self.block_table.token_count


@dataclass(frozen=True)
class ScheduledRequestInput:
    """One request's token slice, KV state, and sampling and decode hints."""

    tokens: Sequence[int]
    state: ScheduledKVState | None
    sample: bool
    decode: bool
    request_id: str = ""
    placeholder_input: bool = False
    block_table: BlockTable | None = None
    new_block_ids: tuple[int, ...] = ()
    old_token_count: int = 0
    resumed_from_preemption: bool = False


class AsyncBatchOutput(Protocol):
    """Handle for an in-flight batch whose KV states are committed at launch."""

    @property
    def states(self) -> Sequence[ScheduledKVState | None]: ...

    def get_output(self) -> list[tuple[int | None, ScheduledKVState | None, bool]]:
        """Wait for the batch result to reach the host and return per-row outputs."""
        ...


class SyncBatchOutput:
    """Immediate ``AsyncBatchOutput`` adapter for synchronous backends."""

    def __init__(
        self, outputs: list[tuple[int | None, ScheduledKVState | None, bool]]
    ) -> None:
        self._outputs = outputs
        self.states: list[ScheduledKVState | None] = [state for _, state, _ in outputs]

    def get_output(self) -> list[tuple[int | None, ScheduledKVState | None, bool]]:
        return self._outputs


class ModelBackend(Protocol):
    """Execute a batch of request token slices.

    RequestBatchError and BackendBatchOutOfMemory must leave input state reusable.
    BackendFatalError signals that further calls on this backend are unsafe.
    """

    eos_token_id: int | Sequence[int] | None

    def encode(self, prompt: str) -> list[int]: ...
    def decode(self, tokens: Sequence[int]) -> str: ...
    def execute_batch(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "packed",
        finished_req_ids: Iterable[str] = (),
    ) -> list[tuple[int | None, ScheduledKVState | None, bool]]:
        """Return the sampled token, updated state, and stop flag for each row."""
        ...
