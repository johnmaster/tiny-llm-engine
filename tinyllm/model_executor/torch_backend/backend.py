"""PyTorch causal language model execution with batched prefill and decode.

Loads native Qwen3 or Transformers models, uses greedy sampling, and connects
supported architectures to paged attention through registered adapters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ...kv_cache import BlockTable, KVCacheOutOfBlocks, PagedKVTensorStore, PrefixMatch
from ..adapters import resolve_model_adapter
from . import paged_forward


@dataclass
class _SequenceState:
    block_table: BlockTable

    @property
    def token_count(self) -> int:
        return self.block_table.token_count


def _validate_backend_options(
    torch: Any,
    *,
    dtype: str,
    device: str,
    attention_backend: str,
    max_num_seqs: int,
    max_model_len: int,
    kv_block_size: int,
    paged_prefill_block_m: int,
    paged_prefill_block_n: int,
) -> Any:
    """Validate backend options and resolve the requested model dtype."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA GPU")
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError("dtype must be auto, float16, bfloat16, or float32")
    supported_attention = {"sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"}
    if attention_backend not in supported_attention:
        choices = ", ".join(sorted(supported_attention))
        raise ValueError(f"attention_backend must be one of: {choices}")
    if attention_backend.startswith("flash_attention") and not device.startswith("cuda"):
        raise ValueError(f"{attention_backend} requires a CUDA device")
    if paged_prefill_block_m not in (16, 32) or paged_prefill_block_n not in (64, 128):
        raise ValueError(
            "paged prefill tiles must use block_m in {16, 32} "
            "and block_n in {64, 128}"
        )
    if max_num_seqs < 1 or max_model_len < 1 or kv_block_size < 1:
        raise ValueError("max_num_seqs, max_model_len, and kv_block_size must be positive")
    return dtype_map[dtype]


def _supports_native_qwen3(config: Any) -> bool:
    """Check whether the config uses the native Qwen3 checkpoint layout."""
    return (
        config.model_type == "qwen3"
        and not getattr(config, "quantization_config", None)
        and not getattr(config, "use_sliding_window", False)
        and all(kind == "full_attention" for kind in (getattr(config, "layer_types", None) or ()))
    )


class TorchCausalLMBackend:
    def __init__(self, model_name_or_path: str, *, dtype: str = "auto", device: str = "cuda",
                 attention_backend: str = "sdpa", max_num_seqs: int = 8,
                 max_model_len: int = 8192, kv_block_size: int = 16,
                 paged_prefill_block_m: int = 16,
                 paged_prefill_block_n: int = 64):
        try:
            import torch
            from transformers import AutoConfig, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("GPU backend requires: pip install -e '.[gpu]'") from exc

        model_dtype = _validate_backend_options(
            torch, dtype=dtype, device=device, attention_backend=attention_backend,
            max_num_seqs=max_num_seqs, max_model_len=max_model_len, kv_block_size=kv_block_size,
            paged_prefill_block_m=paged_prefill_block_m, paged_prefill_block_n=paged_prefill_block_n,
        )
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise RuntimeError("tokenizer needs a pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(model_name_or_path)
        self.model = self._load_model(model_name_or_path, config, model_dtype, attention_backend)
        self.model.eval()
        if attention_backend.startswith("flash_attention") and self.model.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                f"{attention_backend} requires float16 or bfloat16 model weights; "
                f"loaded dtype is {self.model.dtype}. Set --dtype bfloat16 or --dtype float16."
            )
        self.attention_backend = attention_backend
        config = getattr(self.model.config, "text_config", None) or self.model.config
        self.model_adapter = resolve_model_adapter(config)
        self.paged_prefill_block_m = paged_prefill_block_m
        self.paged_prefill_block_n = paged_prefill_block_n
        self._configure_attention_layers(attention_backend)

        num_layers = len(self._attention_layers) or int(config.num_hidden_layers)
        num_kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
        head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        max_blocks = max_num_seqs * ((max_model_len + kv_block_size - 1) // kv_block_size)
        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            bytes_per_block = (num_layers * 2 * num_kv_heads * head_dim * kv_block_size
                               * torch.empty((), dtype=self.model.dtype).element_size())
            # Reserve GPU memory for dense batches, logits, and CUDA workspaces.
            memory_limited_blocks = max(1, int(free_bytes * 0.45) // bytes_per_block)
            max_blocks = min(max_blocks, memory_limited_blocks)
        self.kv_block_size = kv_block_size
        self.kv_cache = PagedKVTensorStore(
            torch=torch,
            num_blocks=max_blocks,
            block_size=kv_block_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.model.dtype,
            device=self.device,
        )
        self._paged_context: dict[str, Any] | None = None
        self._paged_decode_enabled = self.model_adapter is not None
        if self._paged_decode_enabled:
            self._paged_attention_calls = [0] * len(self._attention_modules)
            self._paged_prefill_calls = [0] * len(self._attention_modules)
            paged_forward.install_paged_attention(self)
        else:
            self._paged_attention_calls = []
            self._paged_prefill_calls = []
        if (getattr(config, "model_type", None) in ("qwen2", "qwen3")
                and not self._paged_decode_enabled):
            raise RuntimeError(
                f"This Transformers {config.model_type} implementation is not supported "
                "by the registered model adapter"
            )

    def _configure_attention_layers(self, attention_backend: str) -> None:
        """Discover and validate attention layers and register diagnostic hooks."""
        self._attention_calls: dict[str, int] = {}
        self._attention_output_capture: dict[str, Any] | None = None
        self._attention_layers: list[tuple[str, str]] = []
        self._attention_modules: list[tuple[str, Any]] = []
        if self.model_adapter is not None:
            candidate_modules = self.model_adapter.find_attention_modules(self.model)
        else:
            candidate_modules = [
                (name, module) for name, module in self.model.named_modules()
                if name.endswith(".self_attn") and hasattr(module, "config")
            ]
        for name, module in candidate_modules:
            configured_backend = getattr(module.config, "_attn_implementation", None)
            if configured_backend is None:
                continue
            self._attention_layers.append((name, configured_backend))
            self._attention_modules.append((name, module))
            self._attention_calls[name] = 0

            def count_attention_call(_module: Any, _inputs: Any, _output: Any,
                                     layer_name: str = name) -> None:
                self._attention_calls[layer_name] += 1
                if self._attention_output_capture is not None:
                    attention_output = _output[0] if isinstance(_output, tuple) else _output
                    if isinstance(attention_output, self.torch.Tensor):
                        self._attention_output_capture[layer_name] = attention_output.detach()

            module.register_forward_hook(count_attention_call)

        if self.model_adapter is not None and len(self._attention_modules) != len(candidate_modules):
            raise RuntimeError(
                f"The {self.model_adapter.name} adapter found attention layers without "
                "a configured attention backend"
            )

        mismatched = [(name, backend) for name, backend in self._attention_layers
                      if backend != attention_backend]
        if mismatched:
            details = ", ".join(f"{name}={backend}" for name, backend in mismatched)
            raise RuntimeError(
                f"Some attention layers did not select {attention_backend}: {details}"
            )

    def _load_model(self, model_name_or_path: str, config: Any, dtype: Any,
                    attention_backend: str) -> Any:
        if _supports_native_qwen3(config):
            from ..safetensors_checkpoint import SafetensorsCheckpoint

            checkpoint = SafetensorsCheckpoint.find(
                model_name_or_path, getattr(config, "_commit_hash", None),
            )
            if checkpoint is not None:
                from ..models.qwen3 import load_qwen3

                return load_qwen3(config, checkpoint, self.device, dtype, attention_backend)

        from transformers import AutoModelForCausalLM

        try:
            return AutoModelForCausalLM.from_pretrained(
                model_name_or_path, config=config, dtype=dtype,
                attn_implementation=attention_backend, low_cpu_mem_usage=True,
            ).to(self.device)
        except (ImportError, RuntimeError, ValueError) as exc:
            if attention_backend == "sdpa":
                raise
            raise RuntimeError(
                f"Could not initialize attention backend '{attention_backend}'. "
                "Check that the installed Transformers release supports it and that its "
                "FlashAttention kernel is installed and compatible with this PyTorch/CUDA/GPU. "
                "For RTX 5090, use flash_attention_4 with a Transformers release that supports "
                "it and flash-attn-4 built for CUDA 13."
            ) from exc

    def attention_summary(self) -> str | None:
        """Runtime diagnostic: summarize configured and actually called attention layers.

        Used by the CLI and verification scripts; the scheduler does not depend on it.
        """
        if not self._attention_layers:
            return None
        total = len(self._attention_layers)
        invoked = sum(self._attention_calls[name] > 0 for name, _ in self._attention_layers)
        prefill_layers = sum(count > 0 for count in self._paged_prefill_calls)
        if self._paged_decode_enabled:
            paged_layers = sum(count > 0 for count in self._paged_attention_calls)
            decode_mode = f"Triton paged decode {paged_layers}/{len(self._paged_attention_calls)} layers"
        else:
            decode_mode = "HF dense cache"
        prefill_mode = (f"Triton paged prefill {prefill_layers}/{total} layers"
                        if prefill_layers else self.attention_backend)
        adapter_name = self.model_adapter.name if self.model_adapter is not None else "HF"
        return (f"Model adapter: {adapter_name}; attention layers executed: {invoked}/{total}; "
                f"prefill backend: {prefill_mode}; decode: {decode_mode}")

    def kv_cache_summary(self) -> str:
        """Runtime diagnostic: summarize KV storage allocation and commitment."""
        stats = self.kv_cache.manager.snapshot()
        return (f"Paged KV storage: backend={self.kv_cache.storage_backend}; "
                f"block_size={self.kv_block_size}; "
                f"active_blocks={self.kv_cache.materialized_blocks}/"
                f"{stats['total_blocks']}; committed_blocks="
                f"{self.kv_cache.committed_blocks}/{stats['total_blocks']}")

    def release_state(self, state: object) -> None:
        if isinstance(state, _SequenceState):
            self.kv_cache.release(state.block_table)

    def release_kv_cache_storage(self) -> None:
        """Return KV backing memory when an owning Engine shuts down."""
        self.kv_cache.close()

    def encode(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=True)

    def decode(self, tokens: Sequence[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _legacy_cache(self, cache: Any) -> tuple[tuple[Any, Any], ...]:
        if hasattr(cache, "to_legacy_cache"):
            cache = cache.to_legacy_cache()
        elif hasattr(cache, "layers"):
            # Newer Transformers caches expose per-layer tensors directly.
            return tuple((layer.keys, layer.values) for layer in cache.layers)
        return tuple((key, value) for key, value in cache)

    @staticmethod
    def _cache_from_legacy(layers: Sequence[tuple[Any, Any]]) -> Any:
        """Build the Cache object required by recent Transformers releases."""
        from transformers import DynamicCache

        if hasattr(DynamicCache, "from_legacy_cache"):
            return DynamicCache.from_legacy_cache(tuple(layers))

        # Transformers releases that removed from_legacy_cache accept the
        # same per-layer tensors through the cache constructor.
        try:
            return DynamicCache(ddp_cache_data=tuple(layers))
        except TypeError:
            # Keep compatibility with Cache implementations whose DynamicCache
            # constructor is empty but which still support incremental updates.
            cache = DynamicCache()
            for layer_idx, (key, value) in enumerate(layers):
                cache.update(key, value, layer_idx)
            return cache

    def _gather_dense_cache(
        self,
        tables: Sequence[BlockTable | None],
        lengths: Sequence[int],
        width: int,
        *,
        pad_left: bool,
    ) -> Any:
        """Batch cached rows, aligning history for prefill or decode."""
        torch = self.torch
        layers = []
        for layer_idx in range(self.kv_cache.num_layers):
            keys, values = [], []
            for table, length in zip(tables, lengths):
                if table is None:
                    shape = (1, self.kv_cache.num_kv_heads, 0, self.kv_cache.head_dim)
                    key = torch.empty(shape, dtype=self.model.dtype, device=self.device)
                    value = torch.empty_like(key)
                else:
                    key, value = self.kv_cache.gather_layer(table, layer_idx)
                missing = width - length
                if missing:
                    padding = (0, 0, missing, 0) if pad_left else (0, 0, 0, missing)
                    key = torch.nn.functional.pad(key, padding)
                    value = torch.nn.functional.pad(value, padding)
                keys.append(key)
                values.append(value)
            layers.append((torch.cat(keys, dim=0), torch.cat(values, dim=0)))
        return self._cache_from_legacy(layers)

    def _write_dense_cache_row(
        self,
        table: BlockTable,
        layers: Sequence[tuple[Any, Any]],
        *,
        row: int,
        source_start: int,
        target_start: int,
        length: int,
    ) -> None:
        """Copy the new tokens in one dense cache row to the request's KV pages."""
        token_slice = slice(source_start, source_start + length)
        for layer_idx, (key, value) in enumerate(layers):
            key_tokens = key[row, :, token_slice, :].permute(1, 0, 2).contiguous()
            value_tokens = value[row, :, token_slice, :].permute(1, 0, 2).contiguous()
            self.kv_cache.write_layer(table, layer_idx, target_start, key_tokens, value_tokens)

    @staticmethod
    def _last_valid_logits(logits: Any, lengths: list[int]) -> Any:
        return logits[range(len(lengths)), [length - 1 for length in lengths], :]

    def _validate_prefill_chunk(
        self,
        chunk_lengths: Sequence[int],
        states: Sequence[object | None],
        prefix_matches: Sequence[PrefixMatch | None],
        final_chunks: Sequence[bool],
        prefill_backend: str,
    ) -> None:
        batch_size = len(chunk_lengths)
        if not (len(states) == len(prefix_matches) == len(final_chunks) == batch_size):
            raise ValueError("prefill chunk metadata must match the batch size")
        if any(length == 0 for length in chunk_lengths):
            raise ValueError("prefill chunks must contain at least one token")
        if prefill_backend not in ("hf", "triton_paged"):
            raise ValueError("prefill_backend must be 'hf' or 'triton_paged'")
        if prefill_backend == "triton_paged" and not self._paged_decode_enabled:
            raise RuntimeError(
                "Triton paged prefill requires a registered model adapter for this architecture"
            )

    def _check_prefill_capacity(
        self,
        tables: Sequence[BlockTable | None],
        old_lengths: Sequence[int],
        chunk_lengths: Sequence[int],
    ) -> None:
        # Fail before modifying any request table if the whole chunk batch
        # cannot reserve its required pages. The scheduler can then evict
        # cache-only references and retry this prefill from the full prompt.
        required_blocks = 0
        for table, old_length, chunk_length in zip(tables, old_lengths, chunk_lengths):
            new_length = old_length + chunk_length
            required = (new_length + self.kv_block_size - 1) // self.kv_block_size
            required_blocks += required - (0 if table is None else len(table.block_ids))
            if table is not None and old_length % self.kv_block_size:
                last_block = table.block_ids[-1]
                if self.kv_cache.manager.ref_count(last_block) > 1:
                    required_blocks += 1
        if required_blocks > self.kv_cache.manager.free_blocks:
            raise KVCacheOutOfBlocks(
                f"prefill chunk needs {required_blocks} KV blocks, "
                f"only {self.kv_cache.manager.free_blocks} are free"
            )

    def _extend_prefill_table(
        self, table: BlockTable | None, chunk_length: int, created_tables: list[BlockTable],
    ) -> BlockTable:
        if table is None:
            table = self.kv_cache.allocate(chunk_length)
            created_tables.append(table)
        else:
            self.kv_cache.append(table, chunk_length)
        return table

    def prefill_chunk(
        self,
        token_chunks: Sequence[Sequence[int]],
        states: Sequence[object | None],
        prefix_matches: Sequence[PrefixMatch | None],
        final_chunks: Sequence[bool],
        *,
        prefill_backend: str = "hf",
        attention_observer: paged_forward.PagedAttentionObserver | None = None,
        logits_capture: list[Any] | None = None,
    ) -> list[tuple[int | None, object]]:
        """Append one prefill chunk per sequence and return logits when complete.

        The optional observer receives each paged attention layer's output.
        """
        if not token_chunks:
            return []
        batch_size = len(token_chunks)
        chunk_lengths = [len(chunk) for chunk in token_chunks]
        self._validate_prefill_chunk(
            chunk_lengths, states, prefix_matches, final_chunks, prefill_backend,
        )
        use_paged_prefill = prefill_backend == "triton_paged"
        torch = self.torch
        old_lengths: list[int] = []
        tables: list[BlockTable | None] = []
        match_owned_tables: list[BlockTable] = []
        created_tables: list[BlockTable] = []
        for state, match in zip(states, prefix_matches):
            if state is not None and match is not None and match.block_table is not None:
                raise ValueError("a prefill chunk cannot use both state and prefix match")
            if state is not None:
                table = state.block_table
                old_length = state.token_count
            elif match is not None and match.block_table is not None:
                table = match.block_table
                old_length = match.matched_tokens
                match_owned_tables.append(table)
            else:
                table = None
                old_length = 0
            tables.append(table)
            old_lengths.append(old_length)

        try:
            self._check_prefill_capacity(tables, old_lengths, chunk_lengths)

            max_past = max(old_lengths, default=0)
            width = max(chunk_lengths)
            if use_paged_prefill:
                for row, chunk_length in enumerate(chunk_lengths):
                    tables[row] = self._extend_prefill_table(
                        tables[row], chunk_length, created_tables,
                    )
                page_table, _ = self.kv_cache.device_page_table(
                    [table for table in tables if table is not None]
                )
                self._paged_context = {
                    "mode": "prefill",
                    "tables": tables,
                    "old_lengths": old_lengths,
                    "query_lengths": chunk_lengths,
                    "page_table": page_table,
                    "old_lengths_tensor": torch.tensor(
                        old_lengths, dtype=torch.int32, device=self.device
                    ),
                    "query_lengths_tensor": torch.tensor(
                        chunk_lengths, dtype=torch.int32, device=self.device
                    ),
                }
                if attention_observer is not None:
                    self._paged_context["attention_observer"] = attention_observer

            past_key_values = None
            if max_past and not use_paged_prefill:
                past_key_values = self._gather_dense_cache(
                    tables, old_lengths, max_past, pad_left=True,
                )

            input_ids = torch.full(
                (batch_size, width), self.tokenizer.pad_token_id,
                dtype=torch.long, device=self.device,
            )
            attention_mask = None
            if not use_paged_prefill:
                attention_mask = torch.zeros(
                    (batch_size, max_past + width), dtype=torch.long, device=self.device
                )
            position_ids = torch.zeros((batch_size, width), dtype=torch.long,
                                       device=self.device)
            for row, (chunk, chunk_length, old_length) in enumerate(
                zip(token_chunks, chunk_lengths, old_lengths)
            ):
                input_ids[row, :chunk_length] = torch.tensor(
                    chunk, dtype=torch.long, device=self.device
                )
                if attention_mask is not None:
                    attention_mask[row, max_past - old_length:max_past + chunk_length] = 1
                position_ids[row, :chunk_length] = torch.arange(
                    old_length, old_length + chunk_length,
                    dtype=torch.long, device=self.device,
                )

            try:
                with torch.inference_mode():
                    output = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        use_cache=not use_paged_prefill,
                        return_dict=True,
                    )
            finally:
                self._paged_context = None
            logits = self._last_valid_logits(output.logits, chunk_lengths)
            if logits_capture is not None:
                logits_capture.extend(logits.detach().float().cpu().unbind(dim=0))
            next_tokens = logits.argmax(dim=-1).tolist()
            full_cache = (
                self._legacy_cache(output.past_key_values)
                if not use_paged_prefill else None
            )

            results = []
            for row, (chunk_length, old_length, token, final) in enumerate(
                zip(chunk_lengths, old_lengths, next_tokens, final_chunks)
            ):
                table = tables[row]
                if full_cache is not None:
                    table = self._extend_prefill_table(table, chunk_length, created_tables)
                    self._write_dense_cache_row(
                        table, full_cache, row=row, source_start=max_past,
                        target_start=old_length, length=chunk_length,
                    )
                if table is None:
                    raise RuntimeError("paged prefill did not allocate a KV block table")
                results.append((int(token) if final else None, _SequenceState(table)))
            return results
        except Exception:
            self._paged_context = None
            released: set[int] = set()
            for table in match_owned_tables + created_tables:
                if not table._released and id(table) not in released:
                    self.kv_cache.release(table)
                    released.add(id(table))
            raise

    def decode_step(self, tokens: Sequence[int], states: Sequence[object]) -> list[tuple[int, object, bool]]:
        if not tokens:
            return []
        torch = self.torch
        seq_states = [state for state in states]
        lengths = [state.token_count for state in seq_states]
        if self._paged_decode_enabled:
            return paged_forward.decode_step_paged(self, tokens, seq_states, lengths)
        width = max(lengths)
        past_key_values = self._gather_dense_cache(
            [state.block_table for state in seq_states], lengths, width, pad_left=False,
        )

        ids = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(1)
        # Right-pad shorter KV histories. Mask padding positions and assign each
        # new token its logical position, independent of the padded batch width.
        mask = torch.zeros((len(tokens), width + 1), dtype=torch.long, device=self.device)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
            mask[row, width] = 1
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)[:, -1:]
        with torch.inference_mode():
            output = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                past_key_values=past_key_values, use_cache=True, return_dict=True)
        next_tokens = output.logits[:, -1, :].argmax(dim=-1).tolist()
        cache = self._legacy_cache(output.past_key_values)
        results = []
        for row, (token, state) in enumerate(zip(next_tokens, seq_states)):
            old_length = state.token_count
            self.kv_cache.append(state.block_table, 1)
            self._write_dense_cache_row(
                state.block_table, cache, row=row, source_start=width,
                target_start=old_length, length=1,
            )
            token = int(token)
            results.append((token, state,
                            self.eos_token_id is not None and token == self.eos_token_id))
        return results
