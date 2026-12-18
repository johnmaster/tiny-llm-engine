"""PyTorch causal language model execution with batched prefill and decode.

Loads native Qwen3 or Transformers models, uses greedy sampling, and connects
supported architectures to paged attention through registered adapters.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import accumulate, chain
from numbers import Integral
from typing import Any

from ...kv_cache import BlockTable, PagedKVTensorStore, PrefixMatch
from ...kv_cache.cuda_vmm import CudaVMMOutOfMemory
from ..adapters import resolve_model_adapter
from ..interfaces import (
    BackendBatchOutOfMemory,
    BackendFatalError,
    ScheduledRequestInput,
    RequestBatchError,
    ScheduledKVState,
    is_eos_token,
)
from . import paged_forward
from .decode_graph import PagedDecodeGraph
from .input_batch import GPUInputBatch
from .piecewise_graph import PiecewisePackedGraph

logger = logging.getLogger(__name__)


@dataclass
class _SequenceState:
    block_table: BlockTable

    @property
    def token_count(self) -> int:
        return self.block_table.token_count


class AsyncTorchBatchOutput:
    """Async batch handle that copies sampled tokens off-device on a dedicated stream."""

    def __init__(
        self,
        *,
        torch: Any,
        states: list[object],
        sample_flags: list[bool],
        sampled_token_ids: Any | None,
        eos_token_id: int | Sequence[int] | None,
        copy_stream: Any | None,
    ) -> None:
        self.states = states
        self._sample_flags = sample_flags
        self._eos_token_id = eos_token_id
        self._sampled_token_ids = sampled_token_ids
        self._sampled_cpu: Any | None = None
        self._ready_event: Any | None = None
        self._output: list[tuple[int | None, object, bool]] | None = None

        if sampled_token_ids is not None and sampled_token_ids.numel() > 0:
            if copy_stream is not None and sampled_token_ids.is_cuda:
                default_stream = torch.cuda.current_stream(sampled_token_ids.device)
                self._ready_event = torch.cuda.Event(blocking=True)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_stream(default_stream)
                    self._sampled_cpu = torch.empty(
                        sampled_token_ids.shape,
                        dtype=sampled_token_ids.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                    self._sampled_cpu.copy_(sampled_token_ids, non_blocking=True)
                    self._ready_event.record()
            else:
                self._sampled_cpu = sampled_token_ids.to("cpu")

    def get_output(self) -> list[tuple[int | None, object, bool]]:
        if self._output is not None:
            return self._output
        if self._ready_event is not None:
            self._ready_event.synchronize()
        # Release device tensor reference once the D2H transfer has completed.
        self._sampled_token_ids = None
        sampled_iter = (
            iter(self._sampled_cpu.tolist()) if self._sampled_cpu is not None else iter(())
        )
        outputs: list[tuple[int | None, object, bool]] = []
        for sample, state in zip(self._sample_flags, self.states):
            token = int(next(sampled_iter)) if sample else None
            done = token is not None and is_eos_token(token, self._eos_token_id)
            outputs.append((token, state, done))
        self._output = outputs
        return outputs


def _validate_backend_options(
    torch: Any,
    *,
    dtype: str,
    device: str,
    attention_backend: str,
    max_num_seqs: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    kv_block_size: int,
    paged_prefill_block_m: int,
    paged_prefill_block_n: int,
    gpu_memory_utilization: float,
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
            "paged prefill tiles must use block_m in {16, 32} and block_n in {64, 128}"
        )
    if max_num_seqs < 1 or max_model_len < 1 or max_num_batched_tokens < 1 or kv_block_size < 1:
        raise ValueError(
            "max_num_seqs, max_model_len, max_num_batched_tokens, and kv_block_size must be positive"
        )
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    return dtype_map[dtype]


def _supports_native_qwen3(config: Any) -> bool:
    """Check whether the config uses the native Qwen3 checkpoint layout."""
    if (
        config.model_type != "qwen3"
        or getattr(config, "quantization_config", None)
        or getattr(config, "use_sliding_window", False)
    ):
        return False
    layer_types = getattr(config, "layer_types", None) or ()
    return all(kind == "full_attention" for kind in layer_types)


class TorchCausalLMBackend:
    supports_async_scheduling: bool = True
    scheduler_managed_kv: bool = True

    def __init__(
        self,
        model_name_or_path: str,
        *,
        dtype: str = "auto",
        device: str = "cuda",
        attention_backend: str = "sdpa",
        max_num_seqs: int = 8,
        max_model_len: int = 8192,
        max_num_batched_tokens: int = 512,
        kv_block_size: int = 16,
        paged_prefill_block_m: int = 16,
        paged_prefill_block_n: int = 64,
        gpu_memory_utilization: float = 0.85,
        enable_cuda_graph_decode: bool = False,
        enable_piecewise_cuda_graph: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        except ImportError as exc:
            raise RuntimeError("GPU backend requires: pip install -e '.[gpu]'") from exc

        model_dtype = _validate_backend_options(
            torch,
            dtype=dtype,
            device=device,
            attention_backend=attention_backend,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_block_size=kv_block_size,
            paged_prefill_block_m=paged_prefill_block_m,
            paged_prefill_block_n=paged_prefill_block_n,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self._enable_cuda_graph_decode = enable_cuda_graph_decode
        self._enable_piecewise_cuda_graph = enable_piecewise_cuda_graph
        self._peak_activation_bytes = 0
        self._cudagraph_memory_bytes = 0
        self._profiled_kv_memory_bytes = 0
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise RuntimeError("tokenizer needs a pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(model_name_or_path)
        self.model = self._load_model(model_name_or_path, config, model_dtype, attention_backend)
        self.model.eval()
        if attention_backend.startswith("flash_attention") and self.model.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise RuntimeError(
                f"{attention_backend} requires float16 or bfloat16 model weights; "
                f"loaded dtype is {self.model.dtype}. Set --dtype bfloat16 or --dtype float16."
            )
        self.attention_backend = attention_backend
        text_config = getattr(self.model.config, "text_config", None) or self.model.config
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is None:
            # The native model loader only loads the model config and weights.
            try:
                generation_config = GenerationConfig.from_pretrained(model_name_or_path)
            except OSError:
                pass
        self.eos_token_id = getattr(generation_config, "eos_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = getattr(text_config, "eos_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = self.tokenizer.eos_token_id
        self._vocab_size = getattr(text_config, "vocab_size", None)
        self._fatal_error: str | None = None
        self.model_adapter = resolve_model_adapter(text_config)
        self._supports_packed_forward = False
        if self.model_adapter is not None and self.model_adapter.name == "qwen3":
            from ..models.qwen3 import Qwen3ForCausalLM

            self._supports_packed_forward = isinstance(self.model, Qwen3ForCausalLM)
        self.paged_prefill_block_m = paged_prefill_block_m
        self.paged_prefill_block_n = paged_prefill_block_n
        self._paged_context: dict[str, Any] | None = None
        self._configure_attention_layers(attention_backend)

        max_pages = (max_model_len + kv_block_size - 1) // kv_block_size
        self.kv_block_size = kv_block_size
        self.kv_cache = self._create_kv_cache(text_config, max_num_seqs * max_pages)
        self._configure_paged_attention(text_config)
        self._decode_graph: PagedDecodeGraph | None = None
        if enable_cuda_graph_decode:
            graph_max_pages = min(max_pages, self.kv_cache.manager.num_blocks)
            self._decode_graph = self._make_decode_graph(graph_max_pages, max_num_seqs)
        self._piecewise_graph: PiecewisePackedGraph | None = None
        if enable_piecewise_cuda_graph:
            self._piecewise_graph = self._make_piecewise_graph(max_num_batched_tokens)
        self._input_batch = GPUInputBatch(
            torch,
            max_num_seqs=max_num_seqs,
            max_blocks_per_req=min(max_pages, self.kv_cache.manager.num_blocks),
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=kv_block_size,
            device=self.device,
        )
        self._async_output_copy_stream = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._prev_sampled_tokens: dict[str, tuple[Any, int]] = {}
        self._last_sampled_tensor: Any = None
        self._last_sampled_req_ids: list[str] = []

    def _profile_run(self, max_num_batched_tokens: int) -> None:
        """Run one dummy forward pass to measure peak activation and workspace memory."""
        torch = self.torch
        profile_tokens = max(1, min(max_num_batched_tokens, self.max_model_len))
        input_ids = torch.zeros((1, profile_tokens), dtype=torch.long, device=self.device)
        position_ids = torch.arange(profile_tokens, dtype=torch.long, device=self.device).unsqueeze(
            0
        )
        with torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
            del output
        del input_ids, position_ids

    def _estimate_cudagraph_memory_bytes(self, config: Any, bytes_per_element: int) -> int:
        """Estimate GPU memory needed for enabled decode/piecewise CUDA Graph pools."""
        if not self._supports_packed_forward:
            return 0
        total = 0
        if self._enable_piecewise_cuda_graph:
            profile_tokens = max(1, min(self.max_num_batched_tokens, self.max_model_len))
            total += PiecewisePackedGraph.estimate_memory_bytes(
                config, bytes_per_element, profile_tokens
            )
        if self._enable_cuda_graph_decode:
            max_pages = (self.max_model_len + self.kv_block_size - 1) // self.kv_block_size
            total += PagedDecodeGraph.estimate_memory_bytes(
                config, bytes_per_element, self.max_num_seqs, max_pages
            )
        return total

    def _determine_available_kv_memory(
        self,
        max_num_batched_tokens: int,
        bytes_per_block: int,
        *,
        cudagraph_memory_bytes: int = 0,
    ) -> int:
        """Profile peak activation memory and compute KV cache byte budget (vLLM style)."""
        torch = self.torch
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        allocated_before = torch.cuda.memory_allocated(self.device)

        self._profile_run(max_num_batched_tokens)
        torch.cuda.synchronize(self.device)
        peak_allocated = torch.cuda.max_memory_allocated(self.device)
        peak_activation_bytes = max(0, peak_allocated - allocated_before)

        gc.collect()
        torch.cuda.empty_cache()
        free_after, total_memory = torch.cuda.mem_get_info(self.device)
        requested_memory = int(total_memory * self.gpu_memory_utilization)
        used_memory = total_memory - free_after
        headroom_bytes = peak_activation_bytes + cudagraph_memory_bytes
        non_kv_memory = used_memory + headroom_bytes
        available_kv_bytes = min(
            requested_memory - non_kv_memory,
            free_after - headroom_bytes,
        )
        self._peak_activation_bytes = peak_activation_bytes
        self._cudagraph_memory_bytes = cudagraph_memory_bytes
        self._profiled_kv_memory_bytes = max(0, available_kv_bytes)
        if available_kv_bytes < bytes_per_block:
            gib = 1024**3
            raise RuntimeError(
                "Not enough GPU memory for KV cache after startup profiling: "
                f"total={total_memory / gib:.2f} GiB, free={free_after / gib:.2f} GiB, "
                f"peak_activation={peak_activation_bytes / gib:.2f} GiB, "
                f"cudagraph_reserve={cudagraph_memory_bytes / gib:.2f} GiB, "
                f"gpu_memory_utilization={self.gpu_memory_utilization:.2f}. "
                "Try raising --gpu-memory-utilization or lowering --max-num-batched-tokens."
            )
        memory_limited_blocks = available_kv_bytes // bytes_per_block
        gib = 1024**3
        logger.info(
            "Startup memory profile: total=%.2f GiB, free=%.2f GiB, "
            "peak_activation=%.2f GiB, cudagraph_reserve=%.2f GiB, "
            "available_kv=%.2f GiB (%d blocks)",
            total_memory / gib,
            free_after / gib,
            peak_activation_bytes / gib,
            cudagraph_memory_bytes / gib,
            available_kv_bytes / gib,
            memory_limited_blocks,
        )
        return memory_limited_blocks

    def _create_kv_cache(self, config: Any, max_blocks: int) -> PagedKVTensorStore:
        torch = self.torch
        block_size = self.kv_block_size
        num_layers = len(self._attention_layers) or int(config.num_hidden_layers)
        num_kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
        head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        if self.device.type == "cuda":
            bytes_per_element = torch.empty((), dtype=self.model.dtype).element_size()
            bytes_per_block = (
                num_layers * 2 * num_kv_heads * head_dim * block_size * bytes_per_element
            )
            cudagraph_memory_bytes = self._estimate_cudagraph_memory_bytes(
                config, bytes_per_element
            )
            memory_limited_blocks = self._determine_available_kv_memory(
                self.max_num_batched_tokens,
                bytes_per_block,
                cudagraph_memory_bytes=cudagraph_memory_bytes,
            )
            max_blocks = min(max_blocks, memory_limited_blocks)
        return PagedKVTensorStore(
            torch=torch,
            num_blocks=max_blocks,
            block_size=block_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.model.dtype,
            device=self.device,
        )

    def _configure_paged_attention(self, config: Any) -> None:
        self._paged_decode_enabled = self.model_adapter is not None
        num_paged_layers = len(self._attention_modules) if self._paged_decode_enabled else 0
        self._paged_attention_calls = [0] * num_paged_layers
        self._paged_prefill_calls = [0] * num_paged_layers
        if not self._paged_decode_enabled:
            if getattr(config, "model_type", None) in ("qwen2", "qwen3"):
                raise RuntimeError(
                    f"This Transformers {config.model_type} implementation is not supported "
                    "by the registered model adapter"
                )
            return

        if self.device.type == "cuda":
            from ...ops.cuda_kernels import load_cuda_kernels

            load_cuda_kernels()
        paged_forward.install_paged_attention(self)

    def _make_decode_graph(self, max_pages: int, max_batch_size: int) -> PagedDecodeGraph | None:
        """Limit capture to the CUDA decode path with the native Qwen3 RoPE."""
        if self.device.type == "cuda" and self._paged_decode_enabled:
            from ...attention.triton_paged import triton
            from ..models.qwen3 import Qwen3ForCausalLM, RotaryEmbedding

            if (
                isinstance(self.model, Qwen3ForCausalLM)
                and isinstance(self.model.model.rotary_emb, RotaryEmbedding)
                and triton is not None
                and hasattr(self.torch.ops.tinyllm_cuda, "reshape_and_cache")
            ):
                return PagedDecodeGraph(self, max_pages, max_batch_size)
        logger.warning(
            "CUDA Graph decode requires native Qwen3 on CUDA with default RoPE, "
            "Triton, and the prebuilt reshape_and_cache kernel; using eager decode"
        )
        return None

    def _make_piecewise_graph(self, max_tokens: int) -> PiecewisePackedGraph | None:
        """Limit piecewise capture to packed native Qwen3 on CUDA with default RoPE."""
        if self.device.type == "cuda" and self._paged_decode_enabled:
            from ...attention.triton_paged import triton
            from ..models.qwen3 import Qwen3ForCausalLM, RotaryEmbedding

            if (
                isinstance(self.model, Qwen3ForCausalLM)
                and isinstance(self.model.model.rotary_emb, RotaryEmbedding)
                and triton is not None
                and hasattr(self.torch.ops.tinyllm_cuda, "reshape_and_cache")
            ):
                return PiecewisePackedGraph(self, max_tokens)
        logger.warning(
            "Piecewise CUDA Graph requires native Qwen3 on CUDA with default RoPE, "
            "Triton, and the prebuilt reshape_and_cache kernel; using eager packed execution"
        )
        return None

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
                (name, module)
                for name, module in self.model.named_modules()
                if name.endswith(".self_attn") and hasattr(module, "config")
            ]
        for name, module in candidate_modules:
            configured_backend = getattr(module.config, "_attn_implementation", None)
            if configured_backend is None:
                continue
            self._attention_layers.append((name, configured_backend))
            self._attention_modules.append((name, module))
            self._attention_calls[name] = 0

            def count_attention_call(
                _module: Any, _inputs: Any, output: Any, layer_name: str = name
            ) -> None:
                if self._paged_context is not None and "graph_layer_pages" in self._paged_context:
                    return
                self._attention_calls[layer_name] += 1
                if self._attention_output_capture is not None:
                    attention_output = output[0] if isinstance(output, tuple) else output
                    if isinstance(attention_output, self.torch.Tensor):
                        # Clone because fused_add_rms_norm updates attention_output in place.
                        self._attention_output_capture[layer_name] = (
                            attention_output.detach().clone()
                        )

            module.register_forward_hook(count_attention_call)

        if self.model_adapter is not None and len(self._attention_modules) != len(
            candidate_modules
        ):
            raise RuntimeError(
                f"The {self.model_adapter.name} adapter found attention layers without "
                "a configured attention backend"
            )

        mismatched = [
            (name, backend)
            for name, backend in self._attention_layers
            if backend != attention_backend
        ]
        if mismatched:
            details = ", ".join(f"{name}={backend}" for name, backend in mismatched)
            raise RuntimeError(
                f"Some attention layers did not select {attention_backend}: {details}"
            )

    def _load_model(
        self, model_name_or_path: str, config: Any, dtype: Any, attention_backend: str
    ) -> Any:
        if _supports_native_qwen3(config):
            from ..safetensors_checkpoint import SafetensorsCheckpoint

            checkpoint = SafetensorsCheckpoint.find(
                model_name_or_path,
                getattr(config, "_commit_hash", None),
            )
            if checkpoint is not None:
                from ..models.qwen3 import load_qwen3

                return load_qwen3(config, checkpoint, self.device, dtype, attention_backend)

        from transformers import AutoModelForCausalLM

        try:
            return AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                config=config,
                dtype=dtype,
                attn_implementation=attention_backend,
                low_cpu_mem_usage=True,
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
            decode_mode = (
                f"Triton paged decode {paged_layers}/{len(self._paged_attention_calls)} layers"
            )
            if self._decode_graph is not None:
                decode_mode += f", CUDA Graph replays: {self._decode_graph.replays}"
        else:
            decode_mode = "HF dense cache"
        prefill_mode = (
            f"Triton paged prefill {prefill_layers}/{total} layers"
            if prefill_layers
            else self.attention_backend
        )
        if self._piecewise_graph is not None:
            prefill_mode += f", Piecewise CUDA Graph replays: {self._piecewise_graph.replays}"
        adapter_name = self.model_adapter.name if self.model_adapter is not None else "HF"
        return (
            f"Model adapter: {adapter_name}; attention layers executed: {invoked}/{total}; "
            f"prefill backend: {prefill_mode}; decode: {decode_mode}"
        )

    def kv_cache_summary(self) -> str:
        """Runtime diagnostic: summarize KV storage allocation and commitment."""
        stats = self.kv_cache.manager.snapshot()
        return (
            f"Paged KV storage: backend={self.kv_cache.storage_backend}; "
            f"block_size={self.kv_block_size}; "
            f"active_blocks={self.kv_cache.materialized_blocks}/"
            f"{stats['total_blocks']}; committed_blocks="
            f"{self.kv_cache.committed_blocks}/{stats['total_blocks']}"
        )

    def release_state(self, state: object) -> None:
        if isinstance(state, (_SequenceState, ScheduledKVState)):
            if not state.block_table.released:
                self.kv_cache.release(state.block_table)

    def clear_finished_requests(self, finished_req_ids: Iterable[str]) -> None:
        """Evict finished or preempted requests from persistent GPU batch buffers."""
        ids = tuple(finished_req_ids)
        if not ids:
            return
        self._input_batch.clear_finished(ids)
        self.clear_prev_sampled(ids)

    def clear_prev_sampled(self, request_ids: Sequence[str]) -> None:
        """Drop GPU references to cached sampled tokens for finished or preempted requests."""
        if not request_ids:
            return
        cleared = False
        for request_id in request_ids:
            if self._prev_sampled_tokens.pop(request_id, None) is not None:
                cleared = True
        if cleared and self._last_sampled_req_ids:
            cleared_set = set(request_ids)
            if any(req_id in cleared_set for req_id in self._last_sampled_req_ids):
                self._last_sampled_tensor = None
                self._last_sampled_req_ids = []

    def release_kv_cache_storage(self) -> None:
        """Return KV backing memory when an owning Engine shuts down."""
        self._input_batch.reset()
        self._prev_sampled_tokens.clear()
        self._last_sampled_tensor = None
        self._last_sampled_req_ids = []
        if self._decode_graph is not None:
            self._decode_graph.reset()
        if self._piecewise_graph is not None:
            self._piecewise_graph.reset()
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
                    if key.size(2) > length:
                        key = key[:, :, :length, :]
                        value = value[:, :, :length, :]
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
        if prefill_backend not in ("hf", "triton_paged"):
            raise ValueError("prefill_backend must be 'hf' or 'triton_paged'")
        if prefill_backend == "triton_paged" and not self._paged_decode_enabled:
            raise RuntimeError(
                "Triton paged prefill requires a registered model adapter for this architecture"
            )

    def _validate_row(
        self,
        row: int,
        tokens: Sequence[int],
        state: object | None,
        match: PrefixMatch | None,
        *,
        request_id: str = "",
        placeholder_input: bool = False,
    ) -> BlockTable | None:
        if len(tokens) == 0:
            raise RequestBatchError(row, "prefill chunks must contain at least one token")
        if placeholder_input:
            if len(tokens) != 1:
                raise RequestBatchError(row, "placeholder decode input must contain one token")
            if request_id not in self._prev_sampled_tokens:
                raise RequestBatchError(
                    row, f"missing cached GPU sampled token for placeholder request {request_id}"
                )
        elif any(
            not isinstance(token, Integral)
            or token < 0
            or (self._vocab_size is not None and token >= self._vocab_size)
            for token in tokens
        ):
            raise RequestBatchError(row, "token ID is outside the model vocabulary")
        table = None
        if state is not None:
            if not isinstance(state, (_SequenceState, ScheduledKVState)):
                raise RequestBatchError(row, "invalid sequence state")
            table = state.block_table
        if match is not None:
            if not isinstance(match, PrefixMatch):
                raise RequestBatchError(row, "invalid prefix match")
            if table is not None and match.block_table is not None:
                raise RequestBatchError(
                    row, "a prefill chunk cannot use both state and prefix match"
                )
            if match.matched_tokens != getattr(match.block_table, "token_count", 0):
                raise RequestBatchError(row, "prefix match length does not match its KV table")
            if table is None:
                table = match.block_table
        if table is not None:
            try:
                self.kv_cache.manager.validate_table(table)
            except ValueError as exc:
                raise RequestBatchError(row, str(exc)) from exc
        return table

    @contextmanager
    def _execution_scope(self) -> Iterator[None]:
        if self._fatal_error is not None:
            raise BackendFatalError(self._fatal_error)
        try:
            yield
        except BackendFatalError as exc:
            self._fatal_error = str(exc)
            raise
        except (self.torch.OutOfMemoryError, CudaVMMOutOfMemory) as exc:
            # reserve_batch has already rolled back this attempt.
            raise BackendBatchOutOfMemory(str(exc)) from exc
        except RuntimeError as exc:
            if self.device.type == "cuda":
                message = str(exc).lower()
                if any(
                    marker in message
                    for marker in (
                        "device-side assert",
                        "illegal memory access",
                        "misaligned address",
                        "unspecified launch failure",
                        "context is destroyed",
                        "context has been destroyed",
                    )
                ):
                    self._fatal_error = str(exc)
                    raise BackendFatalError(str(exc)) from exc
                if any(
                    marker in message
                    for marker in (
                        "cuda out of memory",
                        "cuda error: out of memory",
                        "triton error [cuda]: out of memory",
                    )
                ):
                    raise BackendBatchOutOfMemory(str(exc)) from exc
            raise
        finally:
            self._paged_context = None

    def _record_sampled_tokens(
        self,
        sampled_req_ids: list[str],
        sampled_tensor: Any | None,
    ) -> None:
        """Cache sampled token IDs on-device for GPU-side placeholder patching next step."""
        if sampled_tensor is None or not sampled_req_ids:
            self._last_sampled_tensor = None
            self._last_sampled_req_ids = []
            return
        self._last_sampled_tensor = sampled_tensor
        self._last_sampled_req_ids = list(sampled_req_ids)
        for index, request_id in enumerate(sampled_req_ids):
            if request_id:
                self._prev_sampled_tokens[request_id] = (sampled_tensor, index)

    def _patch_placeholder_tokens(
        self,
        target_1d: Any,
        placeholder_targets: Sequence[tuple[int, str]],
    ) -> None:
        """Copy/scatter previous step's GPU sampled tokens into ``target_1d`` without CPU sync."""
        if not placeholder_targets:
            return
        torch = self.torch
        num_targets = len(placeholder_targets)
        last_tensor = self._last_sampled_tensor
        with torch.no_grad():
            if (
                last_tensor is not None
                and num_targets <= len(self._last_sampled_req_ids)
                and all(
                    pos == idx and req_id == self._last_sampled_req_ids[idx]
                    for idx, (pos, req_id) in enumerate(placeholder_targets)
                )
            ):
                target_1d[:num_targets].copy_(last_tensor[:num_targets], non_blocking=True)
                return

            groups: dict[int, tuple[Any, list[int], list[int]]] = {}
            for dst_pos, req_id in placeholder_targets:
                src_tensor, src_idx = self._prev_sampled_tokens[req_id]
                key = id(src_tensor)
                entry = groups.get(key)
                if entry is None:
                    groups[key] = (src_tensor, [dst_pos], [src_idx])
                else:
                    entry[1].append(dst_pos)
                    entry[2].append(src_idx)

            input_batch = getattr(self, "_input_batch", None)
            pin = self.device.type == "cuda"
            for src_tensor, dst_positions, src_indices in groups.values():
                if input_batch is not None:
                    dst_t, src_t = input_batch.stage_patch_indices(dst_positions, src_indices)
                elif pin:
                    dst_t = torch.tensor(dst_positions, dtype=torch.int64, pin_memory=True).to(
                        self.device, non_blocking=True
                    )
                    src_t = torch.tensor(src_indices, dtype=torch.int64, pin_memory=True).to(
                        self.device, non_blocking=True
                    )
                else:
                    dst_t = torch.tensor(dst_positions, dtype=torch.int64, device=self.device)
                    src_t = torch.tensor(src_indices, dtype=torch.int64, device=self.device)
                target_1d.scatter_(0, dst_t, src_tensor[src_t])

    def _has_scheduler_managed_tables(self, rows: Sequence[ScheduledRequestInput]) -> bool:
        managed = [row.block_table is not None for row in rows]
        if any(managed) and not all(managed):
            bad_row = managed.index(False)
            raise RequestBatchError(
                bad_row, "cannot mix scheduler-allocated and backend-allocated rows in one batch"
            )
        return all(managed)

    def _validate_managed_rows(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        require_nonempty_history: bool = False,
    ) -> tuple[list[BlockTable], list[int], list[int]]:
        tables: list[BlockTable] = []
        old_lengths: list[int] = []
        query_lengths: list[int] = []
        for idx, row in enumerate(rows):
            table = self._validate_row(
                idx,
                row.tokens,
                row.state,
                None,
                request_id=row.request_id,
                placeholder_input=row.placeholder_input,
            )
            if table is None:
                table = row.block_table
            if table is None:
                raise RequestBatchError(idx, "missing scheduler-allocated KV block table")
            try:
                self.kv_cache.manager.validate_table(table)
            except ValueError as exc:
                raise RequestBatchError(idx, str(exc)) from exc
            count = len(row.tokens)
            if row.old_token_count < 0 or row.old_token_count + count != table.token_count:
                raise RequestBatchError(
                    idx, "scheduler block table token_count does not match scheduled range"
                )
            if require_nonempty_history and row.old_token_count == 0:
                raise RequestBatchError(idx, "decode requires a nonempty sequence state")
            tables.append(table)
            old_lengths.append(row.old_token_count)
            query_lengths.append(count)
        return tables, old_lengths, query_lengths

    def execute_batch_async(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "packed",
        finished_req_ids: Iterable[str] = (),
    ) -> AsyncTorchBatchOutput:
        """Launch a batch on-device and initiate non-blocking D2H copy of sampled tokens."""
        finished = tuple(finished_req_ids)
        if not rows:
            if finished:
                self.clear_finished_requests(finished)
            return AsyncTorchBatchOutput(
                torch=self.torch,
                states=[],
                sample_flags=[],
                sampled_token_ids=None,
                eos_token_id=self.eos_token_id,
                copy_stream=self._async_output_copy_stream,
            )
        packed = prefill_backend == "packed" and self._supports_packed_forward
        if all(row.decode for row in rows) and (
            not packed or (self.device.type == "cuda" and paged_forward.triton is not None)
        ):
            return self._decode_step_async(rows, finished_req_ids=finished)
        if packed:
            return self._execute_packed_async(rows, finished_req_ids=finished)
        return self._prefill_chunk_async(
            rows,
            prefill_backend="hf" if prefill_backend == "packed" else prefill_backend,
            finished_req_ids=finished,
        )

    def _execute_packed_async(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        finished_req_ids: Sequence[str] = (),
    ) -> AsyncTorchBatchOutput:
        torch, device = self.torch, self.device
        scheduler_managed = self._has_scheduler_managed_tables(rows)
        if scheduler_managed:
            managed_tables, old_lengths, query_lengths = self._validate_managed_rows(rows)
            originals: list[BlockTable | None] = list(managed_tables)
            batch_ctx = nullcontext(managed_tables)
        else:
            originals = [
                self._validate_row(
                    index,
                    row.tokens,
                    row.state,
                    row.prefix_match,
                    request_id=row.request_id,
                    placeholder_input=row.placeholder_input,
                )
                for index, row in enumerate(rows)
            ]
            old_lengths = [table.token_count if table is not None else 0 for table in originals]
            query_lengths = [len(row.tokens) for row in rows]
            batch_ctx = self.kv_cache.manager.reserve_batch(zip(originals, query_lengths))

        use_persistent = scheduler_managed and all(row.request_id for row in rows)
        input_batch_ctx = (
            self._input_batch.transaction(rows, finished_req_ids)
            if use_persistent
            else nullcontext()
        )
        with self._execution_scope(), batch_ctx as tables, input_batch_ctx, torch.inference_mode():
            starts = list(accumulate(query_lengths, initial=0))
            flat_tokens: list[int] = []
            placeholder_targets: list[tuple[int, str]] = []
            for row, start in zip(rows, starts):
                if row.placeholder_input:
                    flat_tokens.append(0)
                    placeholder_targets.append((start, row.request_id))
                else:
                    flat_tokens.extend(row.tokens)
            positions = list(
                chain.from_iterable(
                    range(old, old + count) for old, count in zip(old_lengths, query_lengths)
                )
            )
            ends = starts[1:]
            sampled_positions = [end - 1 for row, end in zip(rows, ends) if row.sample]
            sampled_req_ids = [row.request_id for row in rows if row.sample]

            if use_persistent:
                decode_rows_list: list[int] = []
                tiles_list: list[tuple[int, int]] = []
                use_triton = device.type == "cuda" and paged_forward.triton is not None
                if use_triton:
                    for row_idx, count in enumerate(query_lengths):
                        if count == 1:
                            decode_rows_list.append(row_idx)
                        else:
                            tiles_list.extend(
                                (row_idx, start)
                                for start in range(0, count, self.paged_prefill_block_m)
                            )
                staged = self._input_batch.stage_packed_inputs(
                    num_reqs=len(rows),
                    flat_tokens=flat_tokens,
                    positions=positions,
                    old_lengths=old_lengths,
                    query_lengths=query_lengths,
                    query_start_loc=starts,
                    seq_lengths=[table.token_count for table in tables],
                    sampled_positions=sampled_positions,
                    decode_rows=decode_rows_list if use_triton else None,
                    tiles=tiles_list if use_triton else None,
                )
                context: dict[str, Any] = {
                    "mode": "packed",
                    "packed": True,
                    "tables": tables,
                    "old_lengths": old_lengths,
                    "query_lengths": query_lengths,
                    "query_start_loc": starts,
                    "cache_slots": staged["cache_slots"],
                    "page_table": staged["page_table"],
                    "lengths": staged["lengths"],
                }
                if use_triton:
                    context["decode_rows"] = staged["decode_rows"]
                    context["tiles"] = staged["tiles"]
                    context["query_start_loc_tensor"] = staged["query_start_loc_tensor"]
                    if tiles_list:
                        context["old_lengths_tensor"] = staged["old_lengths_tensor"]
                self._paged_context = context
                input_ids = staged["input_ids"]
                position_ids = staged["position_ids"]
                logits_indices = staged["logits_indices"]
            else:
                if finished_req_ids:
                    self.clear_finished_requests(finished_req_ids)
                context = paged_forward.prepare_packed_batch(
                    self, tables, old_lengths, query_lengths
                )
                self._paged_context = context
                input_ids = torch.tensor(flat_tokens, dtype=torch.long, device=device)
                position_ids = torch.tensor(positions, dtype=torch.long, device=device)
                logits_indices = torch.tensor(sampled_positions, dtype=torch.long, device=device)

            self._patch_placeholder_tokens(input_ids, placeholder_targets)
            logits = None
            if (
                self._piecewise_graph is not None
                and self._attention_output_capture is None
            ):
                logits = self._piecewise_graph.run(
                    input_ids,
                    position_ids,
                    logits_indices,
                    self._paged_context,
                )
            if logits is None:
                result = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    use_cache=False,
                    logits_indices=logits_indices,
                    return_dict=True,
                )
                logits = result.logits
            if logits.size(0) != len(sampled_positions):
                raise BackendFatalError("model returned the wrong number of packed logits")
            sampled_tensor = logits.argmax(dim=-1) if sampled_positions else None
            self._record_sampled_tokens(sampled_req_ids, sampled_tensor)
            if scheduler_managed:
                states: list[object] = [
                    row.state if row.state is not None else ScheduledKVState(table)
                    for row, table in zip(rows, tables)
                ]
            else:
                states = [
                    _SequenceState(original if original is not None else table)
                    for original, table in zip(originals, tables)
                ]
        return AsyncTorchBatchOutput(
            torch=torch,
            states=states,
            sample_flags=[row.sample for row in rows],
            sampled_token_ids=sampled_tensor,
            eos_token_id=self.eos_token_id,
            copy_stream=self._async_output_copy_stream,
        )

    def _prefill_chunk_async(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "hf",
        finished_req_ids: Sequence[str] = (),
    ) -> AsyncTorchBatchOutput:
        batch_size = len(rows)
        chunk_lengths = [len(row.tokens) for row in rows]
        states_in = [row.state for row in rows]
        prefix_matches = [row.prefix_match for row in rows]
        final_chunks = [row.sample for row in rows]
        self._validate_prefill_chunk(
            chunk_lengths,
            states_in,
            prefix_matches,
            final_chunks,
            prefill_backend,
        )
        use_paged_prefill = prefill_backend == "triton_paged"
        torch = self.torch
        scheduler_managed = self._has_scheduler_managed_tables(rows)
        if scheduler_managed:
            managed_tables, old_lengths, _ = self._validate_managed_rows(rows)
            originals: list[BlockTable | None] = list(managed_tables)
            batch_ctx = nullcontext(managed_tables)
        else:
            originals = [
                self._validate_row(
                    idx,
                    row.tokens,
                    row.state,
                    row.prefix_match,
                    request_id=row.request_id,
                    placeholder_input=row.placeholder_input,
                )
                for idx, row in enumerate(rows)
            ]
            old_lengths = [table.token_count if table is not None else 0 for table in originals]
            batch_ctx = self.kv_cache.manager.reserve_batch(zip(originals, chunk_lengths))

        max_past = max(old_lengths)
        safe_chunks = [[0] if row.placeholder_input else row.tokens for row in rows]
        placeholder_targets = [
            (idx, row.request_id) for idx, row in enumerate(rows) if row.placeholder_input
        ]

        use_persistent = scheduler_managed and all(row.request_id for row in rows)
        input_batch_ctx = (
            self._input_batch.transaction(rows, finished_req_ids)
            if use_persistent
            else nullcontext()
        )
        if not use_persistent and finished_req_ids:
            self.clear_finished_requests(finished_req_ids)

        with self._execution_scope(), batch_ctx as tables, input_batch_ctx:
            past_key_values = None
            if use_paged_prefill:
                self._paged_context = paged_forward.prepare_padded_prefill(
                    self,
                    tables,
                    old_lengths,
                    chunk_lengths,
                    None,
                )
            elif max_past:
                past_key_values = self._gather_dense_cache(
                    originals,
                    old_lengths,
                    max_past,
                    pad_left=True,
                )

            input_ids, position_ids, attention_mask = self._prepare_prefill_inputs(
                safe_chunks,
                old_lengths,
                chunk_lengths,
                dense_past_width=None if use_paged_prefill else max_past,
            )
            if placeholder_targets:
                self._patch_placeholder_tokens(input_ids[:, 0], placeholder_targets)

            with torch.inference_mode():
                output = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=not use_paged_prefill,
                    return_dict=True,
                )
            if output.logits.shape[0] != batch_size:
                raise BackendFatalError("model returned the wrong prefill batch size")
            logits = self._last_valid_logits(output.logits, chunk_lengths)
            sampled_rows = [idx for idx, final in enumerate(final_chunks) if final]
            sampled_req_ids = [rows[idx].request_id for idx in sampled_rows]
            sampled_tensor = (
                logits[sampled_rows].argmax(dim=-1) if sampled_rows else None
            )
            if not use_paged_prefill:
                full_cache = self._legacy_cache(output.past_key_values)
                for row_idx, (table, old_length, chunk_length) in enumerate(
                    zip(tables, old_lengths, chunk_lengths)
                ):
                    self._write_dense_cache_row(
                        table,
                        full_cache,
                        row=row_idx,
                        source_start=max_past,
                        target_start=old_length,
                        length=chunk_length,
                    )
            self._record_sampled_tokens(sampled_req_ids, sampled_tensor)
            if scheduler_managed:
                states_out: list[object] = [
                    row.state if row.state is not None else ScheduledKVState(table)
                    for row, table in zip(rows, tables)
                ]
            else:
                states_out = [
                    _SequenceState(original if original is not None else table)
                    for original, table in zip(originals, tables)
                ]
        return AsyncTorchBatchOutput(
            torch=torch,
            states=states_out,
            sample_flags=final_chunks,
            sampled_token_ids=sampled_tensor,
            eos_token_id=self.eos_token_id,
            copy_stream=self._async_output_copy_stream,
        )

    def _decode_step_async(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        finished_req_ids: Sequence[str] = (),
    ) -> AsyncTorchBatchOutput:
        scheduler_managed = self._has_scheduler_managed_tables(rows)
        tokens: list[int] = []
        placeholder_targets: list[tuple[int, str]] = []
        if scheduler_managed:
            managed_tables, lengths, _ = self._validate_managed_rows(
                rows, require_nonempty_history=True
            )
            originals = managed_tables
            batch_ctx = nullcontext(managed_tables)
        else:
            originals = []
            for idx, row in enumerate(rows):
                table = self._validate_row(
                    idx,
                    row.tokens,
                    row.state,
                    None,
                    request_id=row.request_id,
                    placeholder_input=row.placeholder_input,
                )
                if table is None or table.token_count == 0:
                    raise RequestBatchError(idx, "decode requires a nonempty sequence state")
                originals.append(table)
            lengths = [table.token_count for table in originals]
            batch_ctx = self.kv_cache.manager.reserve_batch([(table, 1) for table in originals])

        for idx, row in enumerate(rows):
            if row.placeholder_input:
                tokens.append(0)
                placeholder_targets.append((idx, row.request_id))
            else:
                tokens.append(int(row.tokens[0]))

        use_persistent = scheduler_managed and all(row.request_id for row in rows)
        input_batch_ctx = (
            self._input_batch.transaction(rows, finished_req_ids)
            if use_persistent
            else nullcontext()
        )
        if not use_persistent and finished_req_ids:
            self.clear_finished_requests(finished_req_ids)

        patch_fn = (
            (lambda target_1d: self._patch_placeholder_tokens(target_1d, placeholder_targets))
            if placeholder_targets
            else None
        )
        with self._execution_scope(), batch_ctx as working, input_batch_ctx:
            if self._paged_decode_enabled:
                staged_inputs = None
                if use_persistent and (
                    self._decode_graph is None or self._attention_output_capture is not None
                ):
                    staged_inputs = self._input_batch.stage_decode_inputs(
                        tokens=tokens,
                        old_lengths=lengths,
                        seq_lengths=[table.token_count for table in working],
                    )
                sampled_tensor = self._decode_step_paged_tensor(
                    tokens,
                    working,
                    lengths,
                    patch_input_ids=patch_fn,
                    staged_inputs=staged_inputs,
                    input_batch=self._input_batch if use_persistent else None,
                )
            else:
                sampled_tensor = self._decode_step_dense_tensor(
                    tokens, originals, working, lengths, patch_input_ids=patch_fn
                )
            if sampled_tensor.shape[0] != len(rows):
                raise BackendFatalError("model returned the wrong decode batch size")
            self._record_sampled_tokens([row.request_id for row in rows], sampled_tensor)
            states_out: list[object] = [
                row.state if row.state is not None else ScheduledKVState(table)
                for row, table in zip(rows, working)
            ]
        return AsyncTorchBatchOutput(
            torch=self.torch,
            states=states_out,
            sample_flags=[True] * len(rows),
            sampled_token_ids=sampled_tensor,
            eos_token_id=self.eos_token_id,
            copy_stream=self._async_output_copy_stream,
        )

    def _decode_step_paged_tensor(
        self,
        tokens: Sequence[int],
        tables: list[BlockTable],
        lengths: list[int],
        *,
        patch_input_ids: Any | None = None,
        staged_inputs: dict[str, Any] | None = None,
        input_batch: GPUInputBatch | None = None,
    ) -> Any:
        """Replay the batch's CUDA Graph or eager paged decode and return GPU token IDs."""
        if self._decode_graph is not None and self._attention_output_capture is None:
            result = self._decode_graph.run_tensor(
                tokens,
                tables,
                lengths,
                patch_input_ids=patch_input_ids,
                input_batch=input_batch,
            )
            if result is not None:
                # Python hooks run during capture, but replay only launches GPU work.
                for layer, (name, _) in enumerate(self._attention_layers):
                    self._paged_attention_calls[layer] += 1
                    self._attention_calls[name] += 1
                return result
        return paged_forward.decode_step_paged_tensor(
            self,
            tokens,
            tables,
            lengths,
            patch_input_ids=patch_input_ids,
            staged_inputs=staged_inputs,
        )

    def _decode_step_dense_tensor(
        self,
        tokens: Sequence[int],
        originals: Sequence[BlockTable],
        working: Sequence[BlockTable],
        lengths: list[int],
        *,
        patch_input_ids: Any | None = None,
    ) -> Any:
        torch = self.torch
        width = max(lengths)
        past_key_values = self._gather_dense_cache(originals, lengths, width, pad_left=False)

        ids = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(1)
        if patch_input_ids is not None:
            patch_input_ids(ids[:, 0])
        # Right-pad shorter KV histories and assign each new token its logical position.
        mask = torch.zeros((len(tokens), width + 1), dtype=torch.long, device=self.device)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        mask[:, width] = 1
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)[:, -1:]
        with torch.inference_mode():
            output = self.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
        next_tokens = output.logits[:, -1, :].argmax(dim=-1)
        cache = self._legacy_cache(output.past_key_values)
        for row, (old_length, table) in enumerate(zip(lengths, working)):
            self._write_dense_cache_row(
                table,
                cache,
                row=row,
                source_start=width,
                target_start=old_length,
                length=1,
            )
        return next_tokens

    def execute_batch(
        self,
        rows: Sequence[ScheduledRequestInput],
        *,
        prefill_backend: str = "packed",
        finished_req_ids: Iterable[str] = (),
    ) -> list[tuple[int | None, object, bool]]:
        """Run a token batch using packed native Qwen3 or a compatible backend."""
        if not rows:
            if finished_req_ids:
                self.clear_finished_requests(finished_req_ids)
            return []
        if self._has_scheduler_managed_tables(rows):
            return self.execute_batch_async(
                rows,
                prefill_backend=prefill_backend,
                finished_req_ids=finished_req_ids,
            ).get_output()
        packed = prefill_backend == "packed" and self._supports_packed_forward
        if all(row.decode for row in rows) and (
            not packed or (self.device.type == "cuda" and paged_forward.triton is not None)
        ):
            return self.decode_step([row.tokens[0] for row in rows], [row.state for row in rows])
        if packed:
            return self._execute_packed(rows)
        results = self.prefill_chunk(
            [row.tokens for row in rows],
            [row.state for row in rows],
            [row.prefix_match for row in rows],
            [row.sample for row in rows],
            prefill_backend="hf" if prefill_backend == "packed" else prefill_backend,
        )
        return [
            (token, state, token is not None and is_eos_token(token, self.eos_token_id))
            for token, state in results
        ]

    def _execute_packed(self, rows: Sequence[ScheduledRequestInput]) -> list[tuple[int | None, object, bool]]:
        torch, device = self.torch, self.device
        originals = [
            self._validate_row(index, row.tokens, row.state, row.prefix_match)
            for index, row in enumerate(rows)
        ]
        old_lengths = [table.token_count if table is not None else 0 for table in originals]
        query_lengths = [len(row.tokens) for row in rows]
        with self._execution_scope(), self.kv_cache.manager.reserve_batch(
            zip(originals, query_lengths),
        ) as tables, torch.inference_mode():
            context = paged_forward.prepare_packed_batch(self, tables, old_lengths, query_lengths)
            self._paged_context = context
            input_ids = torch.tensor(
                list(chain.from_iterable(row.tokens for row in rows)),
                dtype=torch.long,
                device=device,
            )
            positions = list(
                chain.from_iterable(
                    range(old, old + count) for old, count in zip(old_lengths, query_lengths)
                )
            )
            position_ids = torch.tensor(positions, dtype=torch.long, device=device)
            ends = context["query_start_loc"][1:]
            sampled_positions = [end - 1 for row, end in zip(rows, ends) if row.sample]
            logits_indices = torch.tensor(sampled_positions, dtype=torch.long, device=device)
            result = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
                logits_indices=logits_indices,
                return_dict=True,
            )
            if result.logits.size(0) != len(sampled_positions):
                raise BackendFatalError("model returned the wrong number of packed logits")
            sampled = iter(result.logits.argmax(dim=-1).tolist())
            outputs = []
            for row, original, table in zip(rows, originals, tables):
                token = next(sampled) if row.sample else None
                # reserve_batch commits the appended pages to the original table when it exists.
                state = _SequenceState(original if original is not None else table)
                outputs.append(
                    (token, state, token is not None and is_eos_token(token, self.eos_token_id))
                )
        return outputs

    def _prepare_prefill_inputs(
        self,
        token_chunks: Sequence[Sequence[int]],
        old_lengths: list[int],
        chunk_lengths: list[int],
        *,
        dense_past_width: int | None,
    ) -> tuple[Any, Any, Any]:
        """Right-pad input chunks and mask the left padding of dense KV histories."""
        torch = self.torch
        batch_size, width = len(token_chunks), max(chunk_lengths)
        pin = self.device.type == "cuda"
        input_ids_cpu = torch.full(
            (batch_size, width),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
            device="cpu",
            pin_memory=pin,
        )
        position_ids_cpu = torch.zeros(
            (batch_size, width),
            dtype=torch.long,
            device="cpu",
            pin_memory=pin,
        )
        attention_mask_cpu = None
        if dense_past_width is not None:
            attention_mask_cpu = torch.zeros(
                (batch_size, dense_past_width + width),
                dtype=torch.long,
                device="cpu",
                pin_memory=pin,
            )
        for row, (chunk, old_length, chunk_length) in enumerate(
            zip(token_chunks, old_lengths, chunk_lengths)
        ):
            input_ids_cpu[row, :chunk_length] = torch.tensor(chunk, dtype=torch.long)
            position_ids_cpu[row, :chunk_length] = torch.arange(
                old_length,
                old_length + chunk_length,
                dtype=torch.long,
            )
            if attention_mask_cpu is not None:
                start = dense_past_width - old_length
                end = dense_past_width + chunk_length
                attention_mask_cpu[row, start:end] = 1
        input_ids = input_ids_cpu.to(self.device, non_blocking=pin)
        position_ids = position_ids_cpu.to(self.device, non_blocking=pin)
        attention_mask = (
            attention_mask_cpu.to(self.device, non_blocking=pin)
            if attention_mask_cpu is not None
            else None
        )
        return input_ids, position_ids, attention_mask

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
        """Append one prefill chunk per sequence and sample on its final chunk.

        The optional observer receives each paged attention layer's output.
        """
        if not token_chunks:
            return []
        batch_size = len(token_chunks)
        chunk_lengths = [len(chunk) for chunk in token_chunks]
        self._validate_prefill_chunk(
            chunk_lengths,
            states,
            prefix_matches,
            final_chunks,
            prefill_backend,
        )
        use_paged_prefill = prefill_backend == "triton_paged"
        torch = self.torch
        originals = [
            self._validate_row(row, chunk, state, match)
            for row, (chunk, state, match) in enumerate(zip(token_chunks, states, prefix_matches))
        ]
        old_lengths = [table.token_count if table is not None else 0 for table in originals]
        max_past = max(old_lengths)

        with self._execution_scope(), self.kv_cache.manager.reserve_batch(
            zip(originals, chunk_lengths),
        ) as tables:
            past_key_values = None
            if use_paged_prefill:
                self._paged_context = paged_forward.prepare_padded_prefill(
                    self,
                    tables,
                    old_lengths,
                    chunk_lengths,
                    attention_observer,
                )
            elif max_past:
                past_key_values = self._gather_dense_cache(
                    originals,
                    old_lengths,
                    max_past,
                    pad_left=True,
                )

            input_ids, position_ids, attention_mask = self._prepare_prefill_inputs(
                token_chunks,
                old_lengths,
                chunk_lengths,
                dense_past_width=None if use_paged_prefill else max_past,
            )

            with torch.inference_mode():
                output = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=not use_paged_prefill,
                    return_dict=True,
                )
            if output.logits.shape[0] != batch_size:
                raise BackendFatalError("model returned the wrong prefill batch size")
            logits = self._last_valid_logits(output.logits, chunk_lengths)
            next_tokens = logits.argmax(dim=-1).tolist()
            if not use_paged_prefill:
                full_cache = self._legacy_cache(output.past_key_values)
                for row, (table, old_length, chunk_length) in enumerate(
                    zip(tables, old_lengths, chunk_lengths)
                ):
                    self._write_dense_cache_row(
                        table,
                        full_cache,
                        row=row,
                        source_start=max_past,
                        target_start=old_length,
                        length=chunk_length,
                    )
            results = []
            for token, final, original, table in zip(next_tokens, final_chunks, originals, tables):
                # Existing states keep their original tables after the append commits.
                state = _SequenceState(original if original is not None else table)
                results.append((int(token) if final else None, state))
            if logits_capture is not None:
                logits_capture.extend(logits.detach().float().cpu().unbind(dim=0))
        return results

    def decode_step(
        self, tokens: Sequence[int], states: Sequence[object]
    ) -> list[tuple[int, object, bool]]:
        if len(tokens) != len(states):
            raise ValueError("decode state count must match the batch size")
        if not tokens:
            return []
        originals: list[BlockTable] = []
        for row, (token, state) in enumerate(zip(tokens, states)):
            table = self._validate_row(row, (token,), state, None)
            if table is None or table.token_count == 0:
                raise RequestBatchError(row, "decode requires a nonempty sequence state")
            originals.append(table)
        lengths = [table.token_count for table in originals]
        with self._execution_scope(), self.kv_cache.manager.reserve_batch(
            [(table, 1) for table in originals]
        ) as working:
            if self._paged_decode_enabled:
                next_tokens = self._decode_step_paged(tokens, working, lengths)
            else:
                next_tokens = self._decode_step_dense(tokens, originals, working, lengths)
            if len(next_tokens) != len(states):
                raise BackendFatalError("model returned the wrong decode batch size")
            results = [
                (token, state, is_eos_token(token, self.eos_token_id))
                for token, state in zip(next_tokens, states)
            ]
        return results

    def _decode_step_paged(
        self,
        tokens: Sequence[int],
        tables: list[BlockTable],
        lengths: list[int],
    ) -> list[int]:
        """Replay the batch's CUDA Graph when attention observation is off."""
        if self._decode_graph is not None and self._attention_output_capture is None:
            result = self._decode_graph.run(tokens, tables, lengths)
            if result is not None:
                # Python hooks run during capture, but replay only launches GPU work.
                for layer, (name, _) in enumerate(self._attention_layers):
                    self._paged_attention_calls[layer] += 1
                    self._attention_calls[name] += 1
                return result
        return paged_forward.decode_step_paged(self, tokens, tables, lengths)

    def _decode_step_dense(
        self,
        tokens: Sequence[int],
        originals: Sequence[BlockTable],
        working: Sequence[BlockTable],
        lengths: list[int],
    ) -> list[int]:
        torch = self.torch
        width = max(lengths)
        past_key_values = self._gather_dense_cache(originals, lengths, width, pad_left=False)

        ids = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(1)
        # Right-pad shorter KV histories and assign each new token its logical position.
        mask = torch.zeros((len(tokens), width + 1), dtype=torch.long, device=self.device)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        mask[:, width] = 1
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)[:, -1:]
        with torch.inference_mode():
            output = self.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
        next_tokens = output.logits[:, -1, :].argmax(dim=-1).tolist()
        cache = self._legacy_cache(output.past_key_values)
        for row, (old_length, table) in enumerate(zip(lengths, working)):
            self._write_dense_cache_row(
                table,
                cache,
                row=row,
                source_start=width,
                target_start=old_length,
                length=1,
            )
        return next_tokens
