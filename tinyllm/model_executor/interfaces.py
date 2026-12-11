"""Interface between scheduling and model execution."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..kv_cache import PrefixMatch


class RequestBatchError(ValueError):
    """A known invalid batch row detected before any request state changes."""

    def __init__(self, row: int, message: str) -> None:
        super().__init__(message)
        self.row = row


class BackendFatalError(RuntimeError):
    """Backend state cannot safely be used for further inference."""


class BackendBatchOutOfMemory(RuntimeError):
    """Execution ran out of memory and left input state safe to retry."""


def is_eos_token(token: int, eos_token_id: int | Sequence[int] | None) -> bool:
    """Check a generated token against the backend's configured EOS IDs."""
    if isinstance(eos_token_id, Sequence):
        return token in eos_token_id
    return token == eos_token_id


@dataclass(frozen=True)
class BatchInput:
    """One request's token slice, state, and sampling and decode hints."""

    tokens: Sequence[int]
    state: object | None
    prefix_match: PrefixMatch | None
    sample: bool
    decode: bool


class ModelBackend(Protocol):
    """Execute a batch of request token slices.

    RequestBatchError, KVBatchCapacityError, and BackendBatchOutOfMemory
    must leave input state reusable.
    BackendFatalError signals that further calls on this backend are unsafe.
    """

    eos_token_id: int | Sequence[int] | None

    def encode(self, prompt: str) -> list[int]: ...
    def decode(self, tokens: Sequence[int]) -> str: ...
    def execute_batch(
        self,
        rows: Sequence[BatchInput],
        *,
        prefill_backend: str = "packed",
    ) -> list[tuple[int | None, object, bool]]:
        """Return the sampled token, updated state, and stop flag for each row."""
        ...
