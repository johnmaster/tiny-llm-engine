"""Request data shared by the engine and scheduler."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import count
from threading import Event
from typing import TYPE_CHECKING

from tinyllm.core.request_status import RequestStatus

if TYPE_CHECKING:
    from tinyllm.kv_cache.interfaces import BlockTable
    from tinyllm.kv_cache.prefix_cache import PrefixMatch

_request_ids = count(1)


@dataclass
class Request:
    """Track a prompt and its generated tokens through scheduling and execution."""

    prompt: str
    max_tokens: int
    request_id: str = field(default_factory=lambda: f"req-{next(_request_ids)}")
    prompt_tokens: Sequence[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    prefix_cached_tokens: int = 0
    num_computed_tokens: int = 0
    num_output_placeholders: int = 0
    num_in_flight_tokens: int = 0
    num_preempted_in_flight_tokens: int = 0
    prefill_chunks: int = 0
    released_block_ids: list[int] = field(default_factory=list)
    prefix_match: PrefixMatch | None = field(default=None, repr=False)
    block_table: BlockTable | None = None
    status: RequestStatus = RequestStatus.WAITING
    error: str | None = None
    done: Event = field(default_factory=Event, repr=False)
    priority: int = 0
    _arrival_order: int = field(default=0, init=False, repr=False, compare=False)
    _prefix_hashes: tuple[bytes, ...] = field(default=(), init=False, repr=False, compare=False)
    _cached_prefix_blocks: int = field(default=0, init=False, repr=False)
    _prefill_chunk_limit: int | None = field(default=None, init=False, repr=False)
    _prefill_full_chunk_streak: int = field(default=0, init=False, repr=False)
    _last_sched_seq: int = field(default=0, init=False, repr=False)
    _sync_block_table: bool = field(default=False, init=False, repr=False)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.output_tokens)

    @property
    def num_tokens_with_placeholders(self) -> int:
        return self.num_tokens + self.num_output_placeholders

    @property
    def prefill_cursor(self) -> int:
        """Number of prompt tokens with computed KV."""
        return min(self.num_computed_tokens, len(self.prompt_tokens))

    def token_slice(self, start: int, end: int) -> list[int]:
        """Read a token range across the prompt and generated output."""
        prompt_length = len(self.prompt_tokens)
        output_start = max(0, start - prompt_length)
        output_end = max(0, end - prompt_length)
        tokens = list(self.prompt_tokens[start:end])
        tokens.extend(self.output_tokens[output_start:output_end])
        return tokens
