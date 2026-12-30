"""Run model attention against the paged KV cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import MethodType
from typing import TYPE_CHECKING, Any

from tinyllm.attention.triton_paged import (
    paged_decode_attention,
    paged_packed_attention,
    triton,
)

if TYPE_CHECKING:
    from tinyllm.kv_cache import BlockTable, PagedKVTensorStore
    from tinyllm.model_executor.torch_backend.backend import TorchCausalLMBackend


# Receives the batch context, layer index, query, kernel output, and attention scale.
PagedAttentionObserver = Callable[[dict[str, Any], int, Any, Any, float], None]


def install_paged_attention(backend: TorchCausalLMBackend) -> None:
    for _, module in backend._attention_modules:
        original_forward = module.forward

        def paged_forward(
            attention_module: Any, *args: Any, _original: Any = original_forward, **kwargs: Any
        ) -> Any:
            context = backend._paged_context
            if context is None:
                return _original(*args, **kwargs)
            return _paged_attention_forward(backend, attention_module, context, *args, **kwargs)

        module.forward = MethodType(paged_forward, module)


def required_page_count(tables: Sequence[BlockTable]) -> int:
    """Return the backing pool size needed to address the highest physical page ID."""
    return max(
        (max(table.block_ids, default=-1) + 1 for table in tables),
        default=0,
    )


def _layer_pages(
    store: PagedKVTensorStore,
    layer_idx: int,
    tables: Sequence[BlockTable],
) -> tuple[Any, Any]:
    return store.layer_pages(layer_idx, required_blocks=required_page_count(tables))


def prepare_paged_batch(backend: TorchCausalLMBackend, context: dict[str, Any]) -> None:
    """Prepare packed page and write mappings once, before the model runs any layer."""
    tables = context["tables"]
    if "query_lengths" not in context:
        context["query_lengths"] = [1] * len(tables)
    context["cache_slots"] = backend.kv_cache.device_append_slots(
        tables,
        context["old_lengths"],
        context["query_lengths"],
        packed=True,
    )
    context["page_table"], context["lengths"] = backend.kv_cache.device_page_table(tables)


def _write_packed_kv(
    backend: TorchCausalLMBackend,
    context: dict[str, Any],
    layer_idx: int,
    key: Any,
    value: Any,
) -> tuple[Any, Any]:
    store = backend.kv_cache
    slots = context["cache_slots"]
    if "graph_layer_pages" in context:
        pages = context["graph_layer_pages"][layer_idx]
    else:
        pages = _layer_pages(store, layer_idx, context["tables"])

    if key.is_cuda and store.is_fp8:
        op = getattr(backend.torch.ops.tinyllm_cuda, "reshape_and_cache_fp8", None)
        if op is not None:
            op(
                key.transpose(0, 1).unsqueeze(0),
                value.transpose(0, 1).unsqueeze(0),
                *pages,
                slots.unsqueeze(0),
                store.k_scale,
                store.v_scale,
            )
            return pages
    elif key.is_cuda and key.dtype == value.dtype == store.dtype:
        op = getattr(backend.torch.ops.tinyllm_cuda, "reshape_and_cache", None)
        if op is not None:
            # The existing writer accepts a single strided row containing all tokens.
            op(
                key.transpose(0, 1).unsqueeze(0),
                value.transpose(0, 1).unsqueeze(0),
                *pages,
                slots.unsqueeze(0),
            )
            return pages

    if store.is_fp8:
        fp8_max = float(backend.torch.finfo(store.dtype).max)
        for page, projection, kv_scale in zip(pages, (key, value), (store.k_scale, store.v_scale)):
            quantized = (projection.float() / kv_scale).clamp(-fp8_max, fp8_max).to(store.dtype)
            page.flatten(0, 1).index_copy_(0, slots, quantized)
    else:
        for page, projection in zip(pages, (key, value)):
            page.flatten(0, 1).index_copy_(0, slots, projection.to(page.dtype))
    return pages


def _packed_attention_forward(
    backend: TorchCausalLMBackend,
    module: Any,
    context: dict[str, Any],
    query: Any,
    key: Any,
    value: Any,
) -> Any:
    store = backend.kv_cache
    layer_idx = backend.model_adapter.layer_index(module)
    scale = backend.model_adapter.attention_scale(module)
    observer = context.get("attention_observer")
    key_pages, value_pages = _write_packed_kv(backend, context, layer_idx, key, value)

    if context["mode"] == "packed_decode":
        output = paged_decode_attention(
            query,
            key_pages,
            value_pages,
            context["page_table"],
            context["lengths"],
            scale,
            k_scale=store.k_scale,
            v_scale=store.v_scale,
        )
        if observer is not None:
            observer(context, layer_idx, query, output, scale)
        if "graph_layer_pages" not in context:
            backend._paged_attention_calls[layer_idx] += 1
        return output

    if "tiles" in context:
        tiles = context["tiles"]
        decode_rows = context["decode_rows"]
        output = paged_packed_attention(
            query,
            key_pages,
            value_pages,
            context["page_table"],
            context.get("old_lengths_tensor"),
            context["query_start_loc_tensor"],
            tiles,
            scale,
            block_m=backend.paged_prefill_block_m,
            block_n=backend.paged_prefill_block_n,
            decode_rows=decode_rows,
            lengths=context["lengths"],
            k_scale=store.k_scale,
            v_scale=store.v_scale,
        )
        if observer is not None:
            observer(context, layer_idx, query, output, scale)
        backend._paged_attention_calls[layer_idx] += int(decode_rows is not None)
        backend._paged_prefill_calls[layer_idx] += int(tiles is not None)
        return output

    # The reference path gathers only a single request at a time.
    torch = backend.torch
    output = torch.empty_like(query)
    groups = query.size(1) // key.size(1)
    starts = context["query_start_loc"]
    for table, old_length, start, end in zip(
        context["tables"], context["old_lengths"], starts, starts[1:]
    ):
        keys, values = store.gather_layer(table, layer_idx)
        if store.is_fp8:
            keys = (keys.float() * store.k_scale).to(query.dtype)
            values = (values.float() * store.v_scale).to(query.dtype)
        positions = torch.arange(table.token_count, device=query.device)
        mask = positions[None, :] <= positions[old_length:, None]
        result = torch.nn.functional.scaled_dot_product_attention(
            query[start:end].transpose(0, 1).unsqueeze(0),
            keys.repeat_interleave(groups, dim=1),
            values.repeat_interleave(groups, dim=1),
            attn_mask=mask,
            scale=scale,
        )
        output[start:end] = result.squeeze(0).transpose(0, 1)

    return output


def _paged_attention_forward(
    backend: TorchCausalLMBackend,
    module: Any,
    context: dict[str, Any],
    hidden_states: Any,
    **kwargs: Any,
) -> tuple[Any, None]:
    """Run adapter-projected Q/K/V over the request's physical KV pages."""
    if hidden_states.ndim != 2:
        raise RuntimeError(
            f"paged attention expects 2D packed hidden states, got shape {tuple(hidden_states.shape)}"
        )
    adapter = backend.model_adapter
    query, key, value = adapter.project_qkv(backend, module, hidden_states, kwargs)
    attention = _packed_attention_forward(backend, module, context, query, key, value)
    projected = adapter.project_output(module, attention.flatten(1))
    return adapter.format_attention_output(module, projected)


def decode_tokens(backend: TorchCausalLMBackend, ids: Any, positions: Any) -> Any:
    """Run the model and select the next token on the GPU."""
    with backend.torch.inference_mode():
        output = backend.model(
            input_ids=ids,
            attention_mask=None,
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        )
        return output.logits.argmax(dim=-1)


def decode_step_paged_tensor(
    backend: TorchCausalLMBackend,
    tokens: Sequence[int],
    tables: list[BlockTable],
    old_lengths: list[int],
    *,
    fill_input_ids: Callable[[Any], None] | None = None,
    staged_inputs: dict[str, Any] | None = None,
) -> Any:
    """Run adapter-backed packed decode and return sampled token IDs on the backend device."""
    torch = backend.torch
    if staged_inputs is not None:
        ids = staged_inputs["input_ids"]
        positions = staged_inputs["position_ids"]
        if fill_input_ids is not None:
            fill_input_ids(ids)
        backend._paged_context = {
            "mode": "packed_decode",
            "packed": True,
            "tables": tables,
            "old_lengths": old_lengths,
            "query_lengths": [1] * len(tables),
            "page_table": staged_inputs["page_table"],
            "lengths": staged_inputs["lengths"],
            "cache_slots": staged_inputs["cache_slots"],
        }
        try:
            return decode_tokens(backend, ids, positions)
        finally:
            backend._paged_context = None

    ids = torch.tensor(tokens, dtype=torch.long, device=backend.device)
    if fill_input_ids is not None:
        fill_input_ids(ids)
    positions = torch.tensor(old_lengths, dtype=torch.long, device=backend.device)
    backend._paged_context = {
        "mode": "packed_decode",
        "packed": True,
        "tables": tables,
        "old_lengths": old_lengths,
    }
    try:
        prepare_paged_batch(backend, backend._paged_context)
        return decode_tokens(backend, ids, positions)
    finally:
        backend._paged_context = None
