"""Deterministic in-memory backend stub for CPU unit tests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from tinyllm.model_executor.interfaces import (
    AsyncBatchOutput,
    ScheduledKVState,
    ScheduledRequestInput,
    SyncBatchOutput,
)


_DECODE_RESPONSE = "K, this is the tiny-llm test backend."


class FakeBackend:
    """Minimal deterministic ``ModelBackend`` implementation for scheduler unit tests."""

    eos_token_id: int | Sequence[int] | None = None
    supports_async_scheduling: bool = True

    def __init__(self) -> None:
        self._prev_sampled_tokens: dict[str, int] = {}
        self._decode_cursors: dict[str, int] = {}

    def _decode_cursor_map(self) -> dict[str, int]:
        mapping = self.__dict__.get("_decode_cursors")
        if mapping is None:
            mapping = {}
            self._decode_cursors = mapping
        return mapping

    def _prev_sampled_map(self) -> dict[str, int]:
        mapping = self.__dict__.get("_prev_sampled_tokens")
        if mapping is None:
            mapping = {}
            self._prev_sampled_tokens = mapping
        return mapping

    def clear_prev_sampled(self, request_ids: Sequence[str]) -> None:
        mapping = self.__dict__.get("_prev_sampled_tokens")
        if mapping is None:
            return
        for request_id in request_ids:
            mapping.pop(request_id, None)

    def encode(self, prompt: str) -> list[int]:
        return list(prompt.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")

    def execute_batch_async(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "packed",
        finished_req_ids: Iterable[str] = (),
    ) -> AsyncBatchOutput:
        """Resolve placeholder decode tokens from cached previous outputs."""
        self.clear_prev_sampled(tuple(finished_req_ids))
        prev_tokens = self._prev_sampled_map()
        resolved: list[ScheduledRequestInput] = []
        for row in rows:
            if row.placeholder_input:
                if row.request_id not in prev_tokens:
                    raise RuntimeError(
                        f"missing previous sampled token for placeholder request {row.request_id}"
                    )
                resolved.append(
                    replace(row, tokens=[prev_tokens[row.request_id]], placeholder_input=False)
                )
            else:
                resolved.append(row)
        outputs = self.execute_batch(
            resolved, prefill_backend=prefill_backend, finished_req_ids=finished_req_ids
        )
        for row, (token, _, _) in zip(rows, outputs):
            if row.request_id and token is not None:
                prev_tokens[row.request_id] = token
        return SyncBatchOutput(outputs)

    def execute_batch(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "packed",
        finished_req_ids: Iterable[str] = (),
    ) -> list[tuple[int | None, ScheduledKVState | None, bool]]:
        cursors = self._decode_cursor_map()
        for req_id in finished_req_ids:
            cursors.pop(req_id, None)
        if all(row.decode for row in rows):
            self._active_decode_req_ids = [row.request_id for row in rows]
            try:
                return self.decode_step(
                    [row.tokens[0] for row in rows],
                    [row.state for row in rows],
                )
            finally:
                self._active_decode_req_ids = []
        if not any(row.decode for row in rows):
            results = self.prefill_chunk(
                [row.tokens for row in rows],
                [row.state for row in rows],
                [row.sample for row in rows],
                prefill_backend=prefill_backend,
            )
            for row, (token, _) in zip(rows, results):
                if token is not None and row.request_id:
                    cursors[row.request_id] = 1
            return [(token, state, False) for token, state in results]
        outputs: list[tuple[int | None, ScheduledKVState | None, bool]] = []
        for row in rows:
            if row.decode:
                outputs.append(self._decode_token(row.state, row.request_id))
            else:
                token, state = self._prefill_token(row.state, row.sample)
                if token is not None and row.request_id:
                    cursors[row.request_id] = 1
                outputs.append((token, state, False))
        return outputs

    @staticmethod
    def _prefill_token(
        state: ScheduledKVState | None, sample: bool
    ) -> tuple[int | None, ScheduledKVState | None]:
        if sample:
            return ord("O"), state
        return None, state

    def prefill_chunk(
        self,
        token_chunks: Sequence[Sequence[int]],
        states: Sequence[ScheduledKVState | None],
        final_chunks: Sequence[bool],
        *,
        prefill_backend: str = "hf",
    ) -> list[tuple[int | None, ScheduledKVState | None]]:
        return [self._prefill_token(state, final) for state, final in zip(states, final_chunks)]

    def decode_step(
        self,
        tokens: Sequence[int],
        states: Sequence[ScheduledKVState | None],
    ) -> list[tuple[int, ScheduledKVState | None, bool]]:
        req_ids = self.__dict__.get("_active_decode_req_ids") or ("",) * len(tokens)
        return [
            self._decode_token(state, req_id) for _, state, req_id in zip(tokens, states, req_ids)
        ]

    def _decode_token(
        self, state: ScheduledKVState | None, request_id: str = ""
    ) -> tuple[int, ScheduledKVState | None, bool]:
        cursors = self._decode_cursor_map()
        index = cursors.get(request_id, 1)
        if index >= len(_DECODE_RESPONSE):
            return 0, state, True
        next_index = index + 1
        cursors[request_id] = next_index
        return ord(_DECODE_RESPONSE[index]), state, next_index >= len(_DECODE_RESPONSE)
