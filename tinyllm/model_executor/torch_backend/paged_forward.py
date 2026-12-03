"""Run model attention against the paged KV cache."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import TYPE_CHECKING, Any, Sequence

from ...attention.triton_paged import paged_decode_attention, paged_prefill_attention

if TYPE_CHECKING:
    from ...kv_cache import BlockTable, PagedKVTensorStore
    from .backend import TorchCausalLMBackend, _SequenceState


# Receives the batch context, layer index, query, kernel output, and attention scale.
PagedAttentionObserver = Callable[[dict[str, Any], int, Any, Any, float], None]


def install_paged_attention(backend: TorchCausalLMBackend) -> None:
    for _, module in backend._attention_modules:
        original_forward = module.forward

        def paged_forward(attention_module: Any, *args: Any,
                          _original: Any = original_forward, **kwargs: Any) -> Any:
            context = backend._paged_context
            if context is None:
                return _original(*args, **kwargs)
            return _paged_attention_forward(backend, attention_module, context, *args, **kwargs)

        module.forward = MethodType(paged_forward, module)


def _layer_pages(
    store: PagedKVTensorStore, layer_idx: int, tables: Sequence[BlockTable],
) -> tuple[Any, Any]:
    required_blocks = max(
        (max(table.block_ids, default=-1) + 1 for table in tables), default=0,
    )
    return store.layer_pages(layer_idx, required_blocks=required_blocks)


def _paged_attention_forward(
    backend: TorchCausalLMBackend,
    module: Any,
    context: dict[str, Any],
    hidden_states: Any,
    **kwargs: Any,
) -> tuple[Any, None]:
    """Run adapter-projected Q/K/V over the request's physical KV pages."""
    if backend.model_adapter is None:
        raise RuntimeError("paged attention was called without a registered model adapter")
    batch_size, query_length, _ = hidden_states.shape
    query, key, value = backend.model_adapter.project_qkv(
        backend, module, hidden_states, kwargs
    )

    layer_idx = backend.model_adapter.layer_index(module)
    scale = backend.model_adapter.attention_scale(module)
    observer = context.get("attention_observer")
    if context.get("mode", "decode") == "prefill":
        query_lengths = context["query_lengths"]
        for row, (table, old_length, valid_length) in enumerate(zip(
            context["tables"], context["old_lengths"], query_lengths
        )):
            backend.kv_cache.write_layer(
                table, layer_idx, old_length,
                key[row, :, :valid_length, :].permute(1, 0, 2).contiguous(),
                value[row, :, :valid_length, :].permute(1, 0, 2).contiguous(),
            )
        key_pages, value_pages = _layer_pages(backend.kv_cache, layer_idx, context["tables"])
        attention_output = paged_prefill_attention(
            query, key_pages, value_pages, context["page_table"],
            context["old_lengths_tensor"], context["query_lengths_tensor"], scale,
            block_m=backend.paged_prefill_block_m,
            block_n=backend.paged_prefill_block_n,
        )
        if observer is not None:
            observer(context, layer_idx, query, attention_output, scale)
        attention_output = attention_output.transpose(1, 2).contiguous()
        backend._paged_prefill_calls[layer_idx] += 1
    else:
        if query_length != 1:
            raise RuntimeError("paged decode only supports one query token per sequence")
        for row, (table, old_length) in enumerate(
            zip(context["tables"], context["old_lengths"])
        ):
            backend.kv_cache.write_layer(
                table, layer_idx, old_length,
                key[row, :, 0, :].unsqueeze(0), value[row, :, 0, :].unsqueeze(0),
            )
        key_pages, value_pages = _layer_pages(backend.kv_cache, layer_idx, context["tables"])
        attention_output = paged_decode_attention(
            query[:, :, 0, :], key_pages, value_pages, context["page_table"],
            context["lengths"], scale,
        )
        if observer is not None:
            observer(context, layer_idx, query, attention_output, scale)
        backend._paged_attention_calls[layer_idx] += 1
        attention_output = attention_output.unsqueeze(1).contiguous()
    attention_output = attention_output.reshape(batch_size, query_length, -1).contiguous()
    projected = backend.model_adapter.project_output(module, attention_output)
    return backend.model_adapter.format_attention_output(module, projected)


def decode_step_paged(
    backend: TorchCausalLMBackend,
    tokens: Sequence[int],
    states: Sequence[_SequenceState],
    old_lengths: list[int],
) -> list[tuple[int, object, bool]]:
    """Run adapter-backed decode over paged KV without dense KV gathering."""
    torch = backend.torch
    for state in states:
        backend.kv_cache.append(state.block_table, 1)

    ids = torch.tensor(tokens, dtype=torch.long, device=backend.device).unsqueeze(1)
    positions = torch.tensor(old_lengths, dtype=torch.long, device=backend.device).unsqueeze(1)
    backend._paged_context = {
        "tables": [state.block_table for state in states],
        "old_lengths": old_lengths,
    }
    try:
        backend._paged_context["page_table"], backend._paged_context["lengths"] = (
            backend.kv_cache.device_page_table(backend._paged_context["tables"])
        )
        with torch.inference_mode():
            output = backend.model(
                input_ids=ids,
                attention_mask=None,
                position_ids=positions,
                use_cache=False,
                return_dict=True,
            )
    finally:
        backend._paged_context = None

    next_tokens = output.logits[:, -1, :].argmax(dim=-1).tolist()
    return [
        (int(token), state, backend.eos_token_id is not None and int(token) == backend.eos_token_id)
        for token, state in zip(next_tokens, states)
    ]
