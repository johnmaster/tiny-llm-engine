"""Run model attention against the paged KV cache."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import TYPE_CHECKING, Any, Sequence

from ...attention.triton_paged import paged_decode_attention, paged_prefill_attention

if TYPE_CHECKING:
    from ...kv_cache import BlockTable, PagedKVTensorStore
    from .backend import TorchCausalLMBackend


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


def prepare_paged_batch(backend: TorchCausalLMBackend, context: dict[str, Any]) -> None:
    """Prepare page and write mappings once, before the model runs any layer."""
    tables = context["tables"]
    if "query_lengths" not in context:
        context["query_lengths"] = [1] * len(tables)
    if backend.device.type == "cuda":
        op = getattr(backend.torch.ops.tinyllm_cuda, "reshape_and_cache", None)
        if op is not None:
            # Resolve write ownership before exporting the page table, since a
            # copy-on-write can change the physical block ID.
            context["cache_slots"] = backend.kv_cache.device_append_slots(
                tables, context["old_lengths"], context["query_lengths"],
            )
    context["page_table"], context["lengths"] = backend.kv_cache.device_page_table(tables)


def _write_paged_kv(
    backend: TorchCausalLMBackend, context: dict[str, Any],
    layer_idx: int, key: Any, value: Any,
) -> tuple[Any, Any]:
    store = backend.kv_cache
    slots = context.get("cache_slots")
    if "graph_layer_pages" in context:
        key_pages, value_pages = context["graph_layer_pages"][layer_idx]
        backend.torch.ops.tinyllm_cuda.reshape_and_cache(key, value, key_pages, value_pages, slots)
        return key_pages, value_pages

    tables = context["tables"]
    if slots is not None and key.dtype == value.dtype == store.dtype:
        key_pages, value_pages = _layer_pages(store, layer_idx, tables)
        backend.torch.ops.tinyllm_cuda.reshape_and_cache(key, value, key_pages, value_pages, slots)
        return key_pages, value_pages

    for row, (table, start, length) in enumerate(
        zip(tables, context["old_lengths"], context["query_lengths"])
    ):
        store.write_layer(
            table, layer_idx, start,
            key[row, :, :length, :].transpose(0, 1),
            value[row, :, :length, :].transpose(0, 1),
        )
    return _layer_pages(store, layer_idx, tables)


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
    is_prefill = context.get("mode") == "prefill"
    if not is_prefill and query_length != 1:
        raise RuntimeError("paged decode only supports one query token per sequence")
    query, key, value = backend.model_adapter.project_qkv(
        backend, module, hidden_states, kwargs
    )

    layer_idx = backend.model_adapter.layer_index(module)
    scale = backend.model_adapter.attention_scale(module)
    observer = context.get("attention_observer")
    key_pages, value_pages = _write_paged_kv(backend, context, layer_idx, key, value)
    if is_prefill:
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
        attention_output = paged_decode_attention(
            query[:, :, 0, :], key_pages, value_pages, context["page_table"],
            context["lengths"], scale,
        )
        if observer is not None:
            observer(context, layer_idx, query, attention_output, scale)
        if "graph_layer_pages" not in context:
            backend._paged_attention_calls[layer_idx] += 1
        attention_output = attention_output.unsqueeze(1).contiguous()
    attention_output = attention_output.reshape(batch_size, query_length, -1).contiguous()
    projected = backend.model_adapter.project_output(module, attention_output)
    return backend.model_adapter.format_attention_output(module, projected)


def decode_tokens(backend: TorchCausalLMBackend, ids: Any, positions: Any) -> Any:
    """Run the model and select the next token on the GPU."""
    with backend.torch.inference_mode():
        output = backend.model(
            input_ids=ids, attention_mask=None, position_ids=positions,
            use_cache=False, return_dict=True,
        )
        return output.logits[:, -1, :].argmax(dim=-1)


def decode_step_paged(
    backend: TorchCausalLMBackend,
    tokens: Sequence[int],
    tables: list[BlockTable],
    old_lengths: list[int],
) -> list[int]:
    """Run adapter-backed decode on the batch's reserved KV pages."""
    torch = backend.torch

    ids = torch.tensor(tokens, dtype=torch.long, device=backend.device).unsqueeze(1)
    positions = torch.tensor(old_lengths, dtype=torch.long, device=backend.device).unsqueeze(1)
    backend._paged_context = {
        "tables": tables,
        "old_lengths": old_lengths,
    }
    try:
        prepare_paged_batch(backend, backend._paged_context)
        next_tokens = decode_tokens(backend, ids, positions)
    finally:
        backend._paged_context = None

    return next_tokens.tolist()
