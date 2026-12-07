"""Interface between scheduling and model execution."""
from __future__ import annotations
from collections.abc import Sequence
from typing import Protocol

from ..kv_cache import PrefixMatch


class RequestBatchError(ValueError):
    """A known invalid batch row detected before any request state changes."""

    def __init__(self, row: int, message: str):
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


class ModelBackend(Protocol):
    """Execute batched decode and chunked prefill.

    RequestBatchError, KVBatchCapacityError, and BackendBatchOutOfMemory
    must leave input state reusable.
    BackendFatalError signals that further calls on this backend are unsafe.
    """
    eos_token_id: int | Sequence[int] | None

    def encode(self, prompt: str) -> list[int]: ...
    def decode(self, tokens: Sequence[int]) -> str: ...
    def prefill_chunk(self, token_chunks: Sequence[Sequence[int]],
                      states: Sequence[object | None],
                      prefix_matches: Sequence[PrefixMatch | None],
                      final_chunks: Sequence[bool], *,
                      prefill_backend: str = "hf") -> list[tuple[int | None, object]]: ...
    def decode_step(self, tokens: Sequence[int], states: Sequence[object]) -> list[tuple[int, object, bool]]: ...
