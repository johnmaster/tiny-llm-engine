"""Deterministic backend for exercising the engine without a model or GPU."""
from __future__ import annotations
from typing import Sequence

from ..kv_cache import PrefixMatch
from .interfaces import BatchInput


class MockBackend:
    eos_token_id: int | Sequence[int] | None = None

    def encode(self, prompt: str) -> list[int]:
        return list(prompt.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")

    def execute_batch(
        self, rows: Sequence[BatchInput], *, prefill_backend: str = "packed",
    ) -> list[tuple[int | None, object, bool]]:
        if all(row.decode for row in rows):
            return self.decode_step([row.tokens[0] for row in rows], [row.state for row in rows])
        if not any(row.decode for row in rows):
            results = self.prefill_chunk(
                [row.tokens for row in rows], [row.state for row in rows],
                [row.prefix_match for row in rows], [row.sample for row in rows],
                prefill_backend=prefill_backend,
            )
            return [(token, state, False) for token, state in results]
        return [
            self._decode_token(row.state) if row.decode else (*self._prefill_token(row.state, row.sample), False)
            for row in rows
        ]

    @staticmethod
    def _prefill_token(state: object | None, sample: bool) -> tuple[int | None, object]:
        if sample:
            return ord("O"), 1
        return None, state if state is not None else 0

    def prefill_chunk(self, token_chunks: Sequence[Sequence[int]],
                      states: Sequence[object | None],
                      prefix_matches: Sequence[PrefixMatch | None],
                      final_chunks: Sequence[bool], *,
                      prefill_backend: str = "hf") -> list[tuple[int | None, object]]:
        return [self._prefill_token(state, final) for state, final in zip(states, final_chunks)]

    def decode_step(self, tokens: Sequence[int], states: Sequence[object]) -> list[tuple[int, object, bool]]:
        return [self._decode_token(state) for _, state in zip(tokens, states)]

    @staticmethod
    def _decode_token(state: object) -> tuple[int, object, bool]:
        response = "K, this is the tiny-llm mock backend."
        index = int(state)
        if index >= len(response):
            return 0, index, True
        return ord(response[index]), index + 1, index + 1 >= len(response)
