"""Compare paged attention with dense reference computations."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Sequence

from tinyllm.kv_cache import BlockTable
from tinyllm.model_executor.interfaces import ScheduledKVState, ScheduledRequestInput
from tinyllm.model_executor.torch_backend.paged_forward import prepare_paged_batch

if TYPE_CHECKING:
    from tinyllm.model_executor.torch_backend import TorchCausalLMBackend


def _dense_prefill(
    backend: TorchCausalLMBackend,
    prompts: Sequence[Sequence[int]],
    lengths: list[int],
    *,
    use_cache: bool,
) -> Any:
    """Run a full-prompt dense reference with right-padded inputs."""
    torch = backend.torch
    input_ids = torch.full(
        (len(prompts), max(lengths)), backend.tokenizer.pad_token_id,
        dtype=torch.long, device=backend.device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, (prompt, length) in enumerate(zip(prompts, lengths)):
        input_ids[row, :length] = torch.tensor(prompt, dtype=torch.long, device=backend.device)
        attention_mask[row, :length] = 1
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
    with torch.inference_mode():
        return backend.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
        )


def compare_paged_prefill(
    backend: TorchCausalLMBackend,
    prompt_batches: Sequence[Sequence[int]],
    *,
    chunk_size: int = 32,
    kernel_atol: float = 1e-2,
    kernel_rtol: float = 1e-2,
) -> dict[str, Any]:
    """Verification-only: compare dense prefill with direct Triton paged prefill.

    This runs reference and candidate paths and captures intermediate tensors. It is
    called by kernel comparison scripts, not by normal Engine/Scheduler inference.
    """
    if not backend._paged_decode_enabled:
        raise RuntimeError(
            "paged prefill comparison requires a registered model adapter for this architecture"
        )
    prompts = [list(prompt) for prompt in prompt_batches]
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("prompt batch and each prompt must be nonempty")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")

    prompt_lengths = [len(prompt) for prompt in prompts]
    dense_attention_capture: dict[str, Any] = {}
    backend._attention_output_capture = dense_attention_capture
    try:
        dense_output = _dense_prefill(backend, prompts, prompt_lengths, use_cache=False)
    finally:
        backend._attention_output_capture = None
    dense_logits = backend._last_valid_logits(dense_output.logits, prompt_lengths).float().cpu()
    dense_tokens = dense_logits.argmax(dim=-1).tolist()
    del dense_output
    dense_layer_outputs: dict[int, list[Any]] = {}
    for layer_idx, (name, _) in enumerate(backend._attention_modules):
        layer_output = dense_attention_capture.get(name)
        if layer_output is not None:
            dense_layer_outputs[layer_idx] = [
                layer_output[row, len(prompt) - 1].float().cpu()
                for row, prompt in enumerate(prompts)
            ]
    del dense_attention_capture
    cursors = [0] * len(prompts)
    states: list[object | None] = [None] * len(prompts)
    paged_tokens: list[int | None] = [None] * len(prompts)
    paged_logits: list[Any | None] = [None] * len(prompts)
    paged_layer_outputs: list[dict[int, Any]] = [{} for _ in prompts]
    kernel_checks: list[dict[str, Any]] = []
    chunk_index = 0
    try:
        while any(cursor < len(prompt) for cursor, prompt in zip(cursors, prompts)):
            rows = [index for index, (cursor, prompt) in enumerate(zip(cursors, prompts))
                    if cursor < len(prompt)]
            chunks = [
                prompts[index][cursors[index]:cursors[index] + chunk_size]
                for index in rows
            ]
            final_chunks = [
                cursors[index] + len(chunk) == len(prompts[index])
                for index, chunk in zip(rows, chunks)
            ]
            chunk_logits: list[Any] = []
            chunk_attention_capture: dict[str, Any] = {}
            backend._attention_output_capture = chunk_attention_capture
            batch_rows: list[ScheduledRequestInput] = []
            for index, chunk, final in zip(rows, chunks, final_chunks):
                existing = states[index].block_table if states[index] is not None else None
                old_len = existing.token_count if existing is not None else 0
                table, appended, _ = backend.kv_cache.manager.allocate_slots(existing, len(chunk))
                state = ScheduledKVState(table)
                states[index] = state
                batch_rows.append(
                    ScheduledRequestInput(
                        chunk,
                        state,
                        sample=final,
                        decode=False,
                        request_id=f"verify-{index}",
                        block_table=table,
                        new_block_ids=tuple(table.block_ids if existing is None else appended),
                        old_token_count=old_len,
                    )
                )
            try:
                outputs = backend._prefill_chunk_async(
                    batch_rows,
                    prefill_backend="triton_paged",
                    attention_observer=partial(
                        _check_paged_prefill, backend, checks=kernel_checks, step=chunk_index,
                        atol=kernel_atol, rtol=kernel_rtol,
                    ),
                    logits_capture=chunk_logits,
                ).get_output()
            finally:
                backend._attention_output_capture = None
            for layer_idx, (name, _) in enumerate(backend._attention_modules):
                layer_output = chunk_attention_capture.get(name)
                if layer_output is None:
                    continue
                for local_row, (global_row, chunk, final) in enumerate(
                    zip(rows, chunks, final_chunks)
                ):
                    if final:
                        paged_layer_outputs[global_row][layer_idx] = (
                            layer_output[local_row, len(chunk) - 1].float().cpu()
                        )
            del chunk_attention_capture
            for index, chunk, final, (token, state, _), row_logits in zip(
                rows, chunks, final_chunks, outputs, chunk_logits
            ):
                states[index] = state
                cursors[index] += len(chunk)
                if token is not None:
                    paged_tokens[index] = token
                if final:
                    paged_logits[index] = row_logits
            chunk_index += 1
        attention_output_checks = []
        for request_idx in range(len(prompts)):
            for layer_idx, dense_rows in dense_layer_outputs.items():
                paged_output = paged_layer_outputs[request_idx].get(layer_idx)
                if paged_output is None:
                    continue
                reference = dense_rows[request_idx]
                error = (reference - paged_output).abs()
                attention_output_checks.append({
                    "request": request_idx,
                    "layer": layer_idx,
                    "max_abs_error": float(error.max().item()),
                    "mean_abs_error": float(error.mean().item()),
                    "close": bool(backend.torch.allclose(
                        reference, paged_output,
                        atol=kernel_atol, rtol=kernel_rtol,
                    )),
                })
        return {
            "dense_tokens": dense_tokens,
            "paged_tokens": paged_tokens,
            "dense_logits": dense_logits,
            "paged_logits": backend.torch.stack(paged_logits).cpu(),
            "kernel_checks": kernel_checks,
            "attention_output_checks": attention_output_checks,
            "chunk_count": chunk_index,
        }
    finally:
        backend._paged_context = None
        for state in states:
            if state is not None and not state.block_table.released:
                backend.kv_cache.release(state.block_table)


def compare_paged_decode_batch(
    backend: TorchCausalLMBackend,
    prompt_batches: Sequence[Sequence[Sequence[int]]],
    *,
    steps: int = 4,
    atol: float = 5e-2,
    rtol: float = 5e-2,
    kernel_atol: float = 1e-2,
    kernel_rtol: float = 1e-2,
) -> dict[str, Any]:
    """Verification-only: compare paged decode against dense SDPA and eager.

    This runs multiple reference paths and records numerical diagnostics. It is
    called by kernel comparison scripts, not by normal Engine/Scheduler inference.
    """
    if not backend._paged_decode_enabled:
        raise RuntimeError(
            "paged decode comparison requires a registered model adapter for this architecture"
        )
    prompts = [list(prompt) for prompt in prompt_batches]
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("prompt batch and each prompt must be nonempty")
    if len(prompts) > backend.kv_cache.manager.num_blocks:
        raise ValueError("batch is larger than the configured KV page pool")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    prompt_lengths = [len(prompt) for prompt in prompts]
    max_prompt_length = max(prompt_lengths)
    if max_prompt_length + steps > backend.kv_cache.manager.num_blocks * backend.kv_block_size:
        raise ValueError("prompt plus steps exceeds the allocated paged KV capacity")

    torch = backend.torch
    batch_size = len(prompts)
    block_tables: list[BlockTable] = []
    requests = [{"index": row, "prompt_length": length, "steps": []}
                for row, length in enumerate(prompt_lengths)]
    kernel_checks: list[dict[str, Any]] = []

    def clone_dense_cache(cache: Any) -> Any:
        return backend._cache_from_legacy(tuple(
            (key.clone(), value.clone()) for key, value in backend._legacy_cache(cache)
        ))

    def dense_decode(cache: Any, token_ids: Any, mask: Any, positions: Any,
                     attention_impl: str) -> Any:
        original_backends: dict[int, tuple[Any, Any]] = {}
        try:
            for _, module in backend._attention_modules:
                config = module.config
                config_id = id(config)
                if config_id not in original_backends:
                    original_backends[config_id] = (
                        config, getattr(config, "_attn_implementation", None)
                    )
                config._attn_implementation = attention_impl
            backend._paged_context = None
            with torch.inference_mode():
                return backend.model(
                    input_ids=token_ids,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
        finally:
            for config, original in original_backends.values():
                config._attn_implementation = original

    def logits_metrics(reference: Any, candidate: Any) -> dict[str, Any]:
        difference = (reference - candidate).abs()
        relative_l2 = (torch.linalg.vector_norm(difference)
                       / torch.linalg.vector_norm(reference).clamp_min(1e-12))
        cosine = torch.nn.functional.cosine_similarity(
            reference.reshape(1, -1), candidate.reshape(1, -1)
        )[0]
        top_k = min(10, reference.numel())
        reference_top = torch.topk(reference, top_k)
        candidate_top = torch.topk(candidate, top_k)
        overlap = len(set(reference_top.indices.tolist())
                      & set(candidate_top.indices.tolist())) / top_k
        max_index = int(difference.argmax().item())
        top_two = torch.topk(reference, min(2, reference.numel())).values
        margin = top_two[0] - top_two[1] if top_two.numel() > 1 else top_two[0]
        return {
            "max_abs_error": float(difference[max_index].item()),
            "mean_abs_error": float(difference.mean().item()),
            "relative_l2_error": float(relative_l2.item()),
            "cosine_similarity": float(cosine.item()),
            "top10_overlap": float(overlap),
            "max_error_token_id": max_index,
            "reference_at_max_error": float(reference[max_index].item()),
            "candidate_at_max_error": float(candidate[max_index].item()),
            "reference_top1_margin": float(margin.item()),
            "allclose": bool(torch.allclose(reference, candidate, atol=atol, rtol=rtol)),
        }

    try:
        width = max_prompt_length
        prefill_output = _dense_prefill(backend, prompts, prompt_lengths, use_cache=True)
        prefill_cache = prefill_output.past_key_values
        sdpa_cache = clone_dense_cache(prefill_cache)
        eager_cache = clone_dense_cache(prefill_cache)
        layer_cache = backend._legacy_cache(prefill_cache)
        for row, length in enumerate(prompt_lengths):
            table = backend.kv_cache.allocate(length)
            block_tables.append(table)
            backend._write_dense_cache_row(
                table, layer_cache, row=row, source_start=0, target_start=0, length=length,
            )

        initial_logits = backend._last_valid_logits(prefill_output.logits, prompt_lengths)
        next_tokens = initial_logits.argmax(dim=-1)
        del prefill_output, prefill_cache, layer_cache

        for step in range(steps):
            physical_width = width + step
            decode_ids = next_tokens.to(device=backend.device, dtype=torch.long).unsqueeze(1)
            dense_mask = torch.zeros((batch_size, physical_width + 1), dtype=torch.long,
                                     device=backend.device)
            for row, length in enumerate(prompt_lengths):
                dense_mask[row, :length] = 1
                dense_mask[row, width:physical_width + 1] = 1
            decode_positions = torch.tensor(
                [[length + step] for length in prompt_lengths],
                dtype=torch.long, device=backend.device,
            )

            sdpa_output = dense_decode(
                sdpa_cache, decode_ids, dense_mask, decode_positions, "sdpa"
            )
            sdpa_cache = sdpa_output.past_key_values
            reference_logits = sdpa_output.logits[:, -1, :].float()
            eager_output = dense_decode(
                eager_cache, decode_ids, dense_mask, decode_positions, "eager"
            )
            eager_cache = eager_output.past_key_values
            eager_logits = eager_output.logits[:, -1, :].float()

            for table in block_tables:
                backend.kv_cache.append(table, 1)
            backend._paged_context = {
                "tables": block_tables,
                "old_lengths": [length + step for length in prompt_lengths],
                "attention_observer": partial(
                    _check_paged_decode, backend, checks=kernel_checks, step=step + 1,
                    atol=kernel_atol, rtol=kernel_rtol,
                ),
            }
            prepare_paged_batch(backend, backend._paged_context)
            with torch.inference_mode():
                paged_output = backend.model(
                    input_ids=decode_ids,
                    attention_mask=None,
                    position_ids=decode_positions,
                    use_cache=False,
                    return_dict=True,
                )
            backend._paged_context = None
            paged_logits = paged_output.logits[:, -1, :].float()
            for row in range(batch_size):
                ref = reference_logits[row]
                eager = eager_logits[row]
                paged = paged_logits[row]
                paged_metrics = logits_metrics(ref, paged)
                eager_metrics = logits_metrics(ref, eager)
                reference_token = int(ref.argmax().item())
                paged_token = int(paged.argmax().item())
                requests[row]["steps"].append({
                    "step": step + 1,
                    "kv_length": prompt_lengths[row] + step + 1,
                    **paged_metrics,
                    "dense_backend_max_abs_error": eager_metrics["max_abs_error"],
                    "dense_backend_mean_abs_error": eager_metrics["mean_abs_error"],
                    "dense_backend_relative_l2_error": eager_metrics["relative_l2_error"],
                    "dense_backend_cosine_similarity": eager_metrics["cosine_similarity"],
                    "dense_backend_top10_overlap": eager_metrics["top10_overlap"],
                    "dense_backend_logits_close": eager_metrics["allclose"],
                    "dense_backend_token_match": (
                        reference_token == int(eager.argmax().item())
                    ),
                    "reference_token": reference_token,
                    "paged_token": paged_token,
                    "token_match": reference_token == paged_token,
                    "logits_close": paged_metrics["allclose"],
                })
            next_tokens = reference_logits.argmax(dim=-1)

        return {"requests": requests, "kernel_checks": kernel_checks}
    finally:
        backend._paged_context = None
        for table in block_tables:
            if not table.released:
                backend.kv_cache.release(table)


def _check_paged_prefill(
    backend: TorchCausalLMBackend,
    context: dict[str, Any],
    layer_idx: int,
    query: Any,
    attention_output: Any,
    scale: float,
    *,
    checks: list[dict[str, Any]],
    step: int,
    atol: float,
    rtol: float,
) -> None:
    torch = backend.torch
    query_lengths = context["query_lengths"]
    query_heads = query.shape[1]
    groups = query_heads // backend.kv_cache.num_kv_heads
    for row, (table, old_length, valid_length) in enumerate(zip(
        context["tables"], context["old_lengths"], query_lengths
    )):
        dense_key, dense_value = backend.kv_cache.gather_layer(table, layer_idx)
        dense_key = dense_key[0].repeat_interleave(groups, dim=0).float()
        dense_value = dense_value[0].repeat_interleave(groups, dim=0).float()
        query_fp32 = query[row, :, :valid_length, :].float()
        valid_kv_length = old_length + valid_length
        key_positions = torch.arange(valid_kv_length, device=backend.device)
        query_limits = old_length + torch.arange(valid_length, device=backend.device)
        scores = torch.einsum(
            "hqd,hkd->hqk", query_fp32,
            dense_key[:, :valid_kv_length, :],
        ) * scale
        causal_mask = key_positions[None, :] > query_limits[:, None]
        scores = scores.masked_fill(causal_mask[None, :, :], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        reference_output = torch.einsum(
            "hqk,hkd->hqd", probabilities,
            dense_value[:, :valid_kv_length, :],
        ).permute(1, 0, 2).to(dtype=attention_output.dtype)
        actual_output = attention_output[row, :, :valid_length, :].permute(1, 0, 2)
        error = (reference_output.float() - actual_output.float()).abs()
        reference_norm = torch.linalg.vector_norm(reference_output.float())
        relative_l2 = torch.linalg.vector_norm(error) / reference_norm.clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(
            reference_output.float().reshape(1, -1),
            actual_output.float().reshape(1, -1),
        )[0]
        checks.append({
            "mode": "prefill",
            "step": step,
            "request": row,
            "layer": layer_idx,
            "query_tokens": valid_length,
            "max_abs_error": float(error.max().item()),
            "mean_abs_error": float(error.mean().item()),
            "relative_l2_error": float(relative_l2.item()),
            "cosine_similarity": float(cosine.item()),
            "close": bool(torch.allclose(
                reference_output, actual_output,
                atol=atol, rtol=rtol,
            )),
        })


def _check_paged_decode(
    backend: TorchCausalLMBackend,
    context: dict[str, Any],
    layer_idx: int,
    query: Any,
    attention_output: Any,
    scale: float,
    *,
    checks: list[dict[str, Any]],
    step: int,
    atol: float,
    rtol: float,
) -> None:
    torch = backend.torch
    query_heads = query.shape[1]
    groups = query_heads // backend.kv_cache.num_kv_heads
    for row, table in enumerate(context["tables"]):
        dense_key, dense_value = backend.kv_cache.gather_layer(table, layer_idx)
        dense_key = dense_key[0].repeat_interleave(groups, dim=0).float()
        dense_value = dense_value[0].repeat_interleave(groups, dim=0).float()
        query_fp32 = query[row, :, 0, :].float()
        scores = torch.einsum("hd,hld->hl", query_fp32, dense_key)
        probabilities = torch.softmax(scores * scale, dim=-1)
        reference_output = torch.einsum(
            "hl,hld->hd", probabilities, dense_value
        ).to(dtype=attention_output.dtype)
        actual_output = attention_output[row]
        error = (reference_output.float() - actual_output.float()).abs()
        reference_norm = torch.linalg.vector_norm(reference_output.float())
        relative_l2 = torch.linalg.vector_norm(error) / reference_norm.clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(
            reference_output.float().reshape(1, -1),
            actual_output.float().reshape(1, -1),
        )[0]
        checks.append({
            "step": step,
            "request": row,
            "layer": layer_idx,
            "max_abs_error": float(error.max().item()),
            "mean_abs_error": float(error.mean().item()),
            "relative_l2_error": float(relative_l2.item()),
            "cosine_similarity": float(cosine.item()),
            "close": bool(torch.allclose(
                reference_output, actual_output,
                atol=atol, rtol=rtol,
            )),
        })
