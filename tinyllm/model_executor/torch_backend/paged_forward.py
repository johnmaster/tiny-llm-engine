"""Run model attention against the paged KV cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import accumulate
from types import MethodType
from typing import TYPE_CHECKING, Any

from ...attention.triton_paged import (
    paged_decode_attention,
    paged_packed_attention,
    paged_prefill_attention,
    triton,
)

if TYPE_CHECKING:
    from ...kv_cache import BlockTable, PagedKVTensorStore
    from .backend import TorchCausalLMBackend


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
    """Prepare page and write mappings once, before the model runs any layer."""
    tables = context["tables"]
    if "query_lengths" not in context:
        context["query_lengths"] = [1] * len(tables)
    packed = bool(context.get("packed"))
    if packed or (
        backend.device.type == "cuda"
        and getattr(backend.torch.ops.tinyllm_cuda, "reshape_and_cache", None) is not None
    ):
        # Resolve copy-on-write before exporting the physical page table.
        context["cache_slots"] = backend.kv_cache.device_append_slots(
            tables,
            context["old_lengths"],
            context["query_lengths"],
            packed=packed,
        )
    context["page_table"], context["lengths"] = backend.kv_cache.device_page_table(tables)


def prepare_padded_prefill(
    backend: TorchCausalLMBackend,
    tables: list[BlockTable],
    old_lengths: list[int],
    chunk_lengths: list[int],
    attention_observer: PagedAttentionObserver | None,
) -> dict[str, Any]:
    """Prepare the paged attention context for a padded prefill batch."""
    torch, device = backend.torch, backend.device
    context: dict[str, Any] = {
        "mode": "prefill",
        "tables": tables,
        "old_lengths": old_lengths,
        "query_lengths": chunk_lengths,
        "old_lengths_tensor": torch.tensor(old_lengths, dtype=torch.int32, device=device),
        "query_lengths_tensor": torch.tensor(chunk_lengths, dtype=torch.int32, device=device),
    }
    if attention_observer is not None:
        context["attention_observer"] = attention_observer
    prepare_paged_batch(backend, context)
    return context


def prepare_packed_batch(
    backend: TorchCausalLMBackend,
    tables: list[BlockTable],
    old_lengths: list[int],
    query_lengths: list[int],
) -> dict[str, Any]:
    """Map packed query ranges and tiles to their request's physical pages."""
    torch, device = backend.torch, backend.device
    query_start_loc = list(accumulate(query_lengths, initial=0))
    context: dict[str, Any] = {
        "mode": "packed",
        "packed": True,
        "tables": tables,
        "old_lengths": old_lengths,
        "query_lengths": query_lengths,
        "query_start_loc": query_start_loc,
    }
    prepare_paged_batch(backend, context)
    if device.type == "cuda" and triton is not None:
        decode_rows = []
        tiles = []
        for row, count in enumerate(query_lengths):
            if count == 1:
                decode_rows.append(row)
            else:
                tiles.extend(
                    (row, start) for start in range(0, count, backend.paged_prefill_block_m)
                )
        context["decode_rows"] = (
            torch.tensor(decode_rows, dtype=torch.int32, device=device) if decode_rows else None
        )
        context["tiles"] = torch.tensor(tiles, dtype=torch.int32, device=device) if tiles else None
        context["query_start_loc_tensor"] = torch.tensor(
            query_start_loc, dtype=torch.int32, device=device
        )
        if tiles:
            context["old_lengths_tensor"] = torch.tensor(
                old_lengths, dtype=torch.int32, device=device
            )
    return context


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
    if key.is_cuda and key.dtype == value.dtype == store.dtype:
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
    key_pages, value_pages = _write_packed_kv(backend, context, layer_idx, key, value)
    if context["mode"] == "packed_decode":
        output = paged_decode_attention(
            query,
            key_pages,
            value_pages,
            context["page_table"],
            context["lengths"],
            scale,
        )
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
        )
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


def _write_paged_kv(
    backend: TorchCausalLMBackend,
    context: dict[str, Any],
    layer_idx: int,
    key: Any,
    value: Any,
) -> tuple[Any, Any]:
    store = backend.kv_cache
    slots = context.get("cache_slots")
    graph_pages = context.get("graph_layer_pages")
    if graph_pages is not None or (slots is not None and key.dtype == value.dtype == store.dtype):
        pages = (
            graph_pages[layer_idx]
            if graph_pages is not None
            else _layer_pages(store, layer_idx, context["tables"])
        )
        backend.torch.ops.tinyllm_cuda.reshape_and_cache(key, value, *pages, slots)
        return pages

    tables = context["tables"]
    for row, (table, start, length) in enumerate(
        zip(tables, context["old_lengths"], context["query_lengths"])
    ):
        store.write_layer(
            table,
            layer_idx,
            start,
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
    adapter = backend.model_adapter
    if adapter is None:
        raise RuntimeError("paged attention was called without a registered model adapter")
    if hidden_states.ndim == 2:
        query, key, value = adapter.project_qkv(backend, module, hidden_states, kwargs)
        attention = _packed_attention_forward(backend, module, context, query, key, value)
        projected = adapter.project_output(module, attention.flatten(1))
        return adapter.format_attention_output(module, projected)

    batch_size, query_length, _ = hidden_states.shape
    is_prefill = context.get("mode") == "prefill"
    if not is_prefill and query_length != 1:
        raise RuntimeError("paged decode only supports one query token per sequence")
    query, key, value = adapter.project_qkv(backend, module, hidden_states, kwargs)

    layer_idx = adapter.layer_index(module)
    scale = adapter.attention_scale(module)
    observer = context.get("attention_observer")
    key_pages, value_pages = _write_paged_kv(backend, context, layer_idx, key, value)
    if is_prefill:
        attention_output = paged_prefill_attention(
            query,
            key_pages,
            value_pages,
            context["page_table"],
            context["old_lengths_tensor"],
            context["query_lengths_tensor"],
            scale,
            block_m=backend.paged_prefill_block_m,
            block_n=backend.paged_prefill_block_n,
        )
        if observer is not None:
            observer(context, layer_idx, query, attention_output, scale)
        attention_output = attention_output.transpose(1, 2).contiguous()
        backend._paged_prefill_calls[layer_idx] += 1
    else:
        attention_output = paged_decode_attention(
            query[:, :, 0, :],
            key_pages,
            value_pages,
            context["page_table"],
            context["lengths"],
            scale,
        )
        if observer is not None:
            observer(context, layer_idx, query, attention_output, scale)
        if "graph_layer_pages" not in context:
            backend._paged_attention_calls[layer_idx] += 1
        attention_output = attention_output.unsqueeze(1).contiguous()
    attention_output = attention_output.reshape(batch_size, query_length, -1).contiguous()
    projected = adapter.project_output(module, attention_output)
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
        logits = output.logits if ids.ndim == 1 else output.logits[:, -1, :]
        return logits.argmax(dim=-1)


def decode_step_paged_tensor(
    backend: TorchCausalLMBackend,
    tokens: Sequence[int],
    tables: list[BlockTable],
    old_lengths: list[int],
    *,
    patch_input_ids: Callable[[Any], None] | None = None,
    staged_inputs: dict[str, Any] | None = None,
) -> Any:
    """Run adapter-backed decode and return sampled token IDs on the backend device."""
    torch = backend.torch
    packed = backend._supports_packed_forward
    if staged_inputs is not None:
        ids = staged_inputs["input_ids"]
        positions = staged_inputs["position_ids"]
        if patch_input_ids is not None:
            patch_input_ids(ids)
        if not packed:
            ids, positions = ids.unsqueeze(1), positions.unsqueeze(1)
        context: dict[str, Any] = {
            "mode": "packed_decode" if packed else "decode",
            "packed": packed,
            "tables": tables,
            "old_lengths": old_lengths,
            "query_lengths": [1] * len(tables),
            "page_table": staged_inputs["page_table"],
            "lengths": staged_inputs["lengths"],
        }
        if packed:
            context["cache_slots"] = staged_inputs["cache_slots"]
        elif (
            backend.device.type == "cuda"
            and getattr(backend.torch.ops.tinyllm_cuda, "reshape_and_cache", None) is not None
        ):
            context["cache_slots"] = staged_inputs["cache_slots"].unsqueeze(1)
        backend._paged_context = context
        try:
            return decode_tokens(backend, ids, positions)
        finally:
            backend._paged_context = None

    ids = torch.tensor(tokens, dtype=torch.long, device=backend.device)
    if patch_input_ids is not None:
        patch_input_ids(ids)
    positions = torch.tensor(old_lengths, dtype=torch.long, device=backend.device)
    if not packed:
        ids, positions = ids.unsqueeze(1), positions.unsqueeze(1)
    backend._paged_context = {
        "mode": "packed_decode" if packed else "decode",
        "packed": packed,
        "tables": tables,
        "old_lengths": old_lengths,
    }
    try:
        prepare_paged_batch(backend, backend._paged_context)
        return decode_tokens(backend, ids, positions)
    finally:
        backend._paged_context = None


def decode_step_paged(
    backend: TorchCausalLMBackend,
    tokens: Sequence[int],
    tables: list[BlockTable],
    old_lengths: list[int],
) -> list[int]:
    """Run adapter-backed decode on the batch's reserved KV pages."""
    return decode_step_paged_tensor(backend, tokens, tables, old_lengths).tolist()
