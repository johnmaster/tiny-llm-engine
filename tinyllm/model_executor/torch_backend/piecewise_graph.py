"""Piecewise CUDA Graph capture and replay for mixed packed prefill/decode batches.

Mirrors vLLM v1's piecewise CUDA Graph strategy for native Qwen3:
- Token-wise compute segments (embedding, RoPE, fused residual+RMSNorm, QKV/O
  projections, QK-norm, MLP+SiLU&Mul, final norm) are captured into per-bucket
  CUDA Graphs sharing a single graph memory pool.
- Paged attention (KV cache write + mixed Triton prefill/decode) runs eagerly
  between graph pieces on the exact unpadded active token slice ``[:num_tokens]``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tinyllm.model_executor.torch_backend.paged_forward import _packed_attention_forward

if TYPE_CHECKING:
    from tinyllm.model_executor.torch_backend.backend import TorchCausalLMBackend

logger = logging.getLogger(__name__)


def choose_piecewise_bucket(num_tokens: int, max_tokens: int) -> int | None:
    """Select the smallest power-of-2 token bucket up to ``max_tokens``."""
    if not 0 < num_tokens <= max_tokens:
        return None
    return min(max_tokens, 1 << (num_tokens - 1).bit_length())


def piecewise_bucket_sizes(max_tokens: int) -> list[int]:
    """Return all distinct bucket sizes reachable by ``choose_piecewise_bucket``."""
    if max_tokens < 1:
        return []
    buckets: list[int] = []
    size = 1
    while size < max_tokens:
        buckets.append(size)
        size <<= 1
    buckets.append(max_tokens)
    return buckets


@dataclass
class _CapturedPiecewiseBucket:
    bucket_size: int
    prologue: Any
    bridges: list[Any]
    epilogue: Any
    input_ids: Any
    position_ids: Any
    q: Any
    k: Any
    v: Any
    attn_out: Any
    final_hidden: Any


class PiecewisePackedGraph:
    """Capture non-attention segments of native Qwen3 into token-count buckets."""

    def __init__(self, backend: TorchCausalLMBackend, max_tokens: int) -> None:
        self.backend = backend
        self.max_tokens = max(1, max_tokens)
        self._captures: dict[int, _CapturedPiecewiseBucket] = {}
        self._disabled_sizes: set[int] = set()
        self._graph_pool: Any = None
        self.replays = 0

    @staticmethod
    def estimate_memory_bytes(config: Any, bytes_per_element: int, max_tokens: int) -> int:
        """Estimate GPU memory reserved by piecewise graph buffers, shared pool, and metadata."""
        buckets = piecewise_bucket_sizes(max_tokens)
        if not buckets:
            return 0
        num_layers = int(getattr(config, "num_hidden_layers", 1))
        hidden_size = int(getattr(config, "hidden_size", 1))
        intermediate_size = int(getattr(config, "intermediate_size", hidden_size * 4))
        num_heads = int(getattr(config, "num_attention_heads", 1))
        num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
        head_dim = int(getattr(config, "head_dim", hidden_size // max(1, num_heads)))
        qkv_dim = (num_heads + 2 * num_kv_heads) * head_dim

        # Static per-bucket boundary I/O tensors allocated in _capture (reused across all layers
        # within a bucket, but kept resident per bucket, hence scaled by sum(buckets)):
        # - 16 bytes: input_ids (int64, 8B) + position_ids (int64, 8B)
        # - 2 * head_dim: cos_buf + sin_buf
        # - 2 * hidden_size: residual + final_hidden
        # - 2 * num_heads * head_dim: q_buf + attn_out
        # - 2 * num_kv_heads * head_dim: k_buf + v_buf
        io_per_token = 16 + bytes_per_element * (
            2 * head_dim
            + 2 * hidden_size
            + 2 * num_heads * head_dim
            + 2 * num_kv_heads * head_dim
        )
        io_bytes = sum(buckets) * io_per_token

        # Shared CUDA Graph memory pool (cuda.graph_pool_handle) reused sequentially across all
        # buckets and pieces, so it only scales with max_bucket for one bridge piece's peak:
        # - 3 * intermediate_size: MLP gate_up (2x) + silu_and_mul output (1x)
        # - 2 * hidden_size: concurrent layer hidden / residual / projection intermediates
        # - 2 * qkv_dim: qkv_proj output + post-norm/RoPE Q/K/V before copying to static buffers
        max_bucket = buckets[-1]
        pool_bytes = max_bucket * bytes_per_element * (
            3 * intermediate_size + 2 * hidden_size + 2 * qkv_dim
        )

        # CUDA driver graph executable/node metadata across all buckets:
        # each bucket captures (num_layers + 1) pieces (1 prologue + (num_layers - 1) bridges +
        # 1 epilogue), budgeted at ~128 KiB of driver metadata per piece.
        graph_overhead_bytes = len(buckets) * (num_layers + 1) * 128 * 1024
        return io_bytes + pool_bytes + graph_overhead_bytes

    def reset(self) -> None:
        """Discard all captured piecewise graphs."""
        self._captures.clear()
        self._disabled_sizes.clear()
        self._graph_pool = None

    def _capture(self, bucket_size: int) -> _CapturedPiecewiseBucket:
        backend = self.backend
        torch = backend.torch
        cuda = torch.cuda
        model = backend.model.model
        layers = model.layers
        config = backend.model.config
        dtype = backend.model.dtype
        device = backend.device

        num_heads = int(config.num_attention_heads)
        num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
        head_dim = int(getattr(config, "head_dim", config.hidden_size // num_heads))
        hidden_size = int(config.hidden_size)

        input_ids = torch.zeros((bucket_size,), dtype=torch.long, device=device)
        position_ids = torch.zeros((bucket_size,), dtype=torch.long, device=device)
        cos_buf = torch.zeros((1, bucket_size, head_dim), dtype=dtype, device=device)
        sin_buf = torch.zeros((1, bucket_size, head_dim), dtype=dtype, device=device)
        residual = torch.zeros((bucket_size, hidden_size), dtype=dtype, device=device)
        q_buf = torch.zeros((bucket_size, num_heads, head_dim), dtype=dtype, device=device)
        k_buf = torch.zeros((bucket_size, num_kv_heads, head_dim), dtype=dtype, device=device)
        v_buf = torch.zeros((bucket_size, num_kv_heads, head_dim), dtype=dtype, device=device)
        attn_out = torch.zeros((bucket_size, num_heads, head_dim), dtype=dtype, device=device)
        final_hidden = torch.zeros((bucket_size, hidden_size), dtype=dtype, device=device)

        def run_prologue() -> None:
            emb = model.embed_tokens(input_ids)
            residual.copy_(emb)
            cos, sin = model.rotary_emb(residual.unsqueeze(0), position_ids.unsqueeze(0))
            cos_buf.copy_(cos)
            sin_buf.copy_(sin)
            if layers[0].self_attn.qkv_proj.supports_prequant_fp8_input:
                qkv_fp8, qkv_scale, _ = layers[0].input_layernorm.forward_quant_fp8(residual)
                q, k, v = layers[0].self_attn.project_qkv(
                    qkv_fp8,
                    (cos_buf, sin_buf),
                    fp8_scale=qkv_scale,
                    out_dtype=dtype,
                )
            else:
                hidden = layers[0].input_layernorm(residual)
                q, k, v = layers[0].self_attn.project_qkv(hidden, (cos_buf, sin_buf))
            q_buf.copy_(q)
            k_buf.copy_(k)
            v_buf.copy_(v)

        def make_bridge(prev_idx: int) -> Callable[[], None]:
            prev_layer = layers[prev_idx]
            next_layer = layers[prev_idx + 1]

            def run_bridge() -> None:
                projected = prev_layer.self_attn.o_proj(attn_out.flatten(1))
                if prev_layer.mlp.gate_up_proj.supports_prequant_fp8_input:
                    mlp_fp8, mlp_scale, res = (
                        prev_layer.post_attention_layernorm.forward_quant_fp8(projected, residual)
                    )
                    mlp_out = prev_layer.mlp.forward_fp8(mlp_fp8, mlp_scale, dtype)
                else:
                    hidden, res = prev_layer.post_attention_layernorm(projected, residual)
                    mlp_out = prev_layer.mlp(hidden)

                if next_layer.self_attn.qkv_proj.supports_prequant_fp8_input:
                    qkv_fp8, qkv_scale, res = next_layer.input_layernorm.forward_quant_fp8(
                        mlp_out, res
                    )
                    if res.data_ptr() != residual.data_ptr():
                        residual.copy_(res)
                    q, k, v = next_layer.self_attn.project_qkv(
                        qkv_fp8,
                        (cos_buf, sin_buf),
                        fp8_scale=qkv_scale,
                        out_dtype=dtype,
                    )
                else:
                    next_hidden, res = next_layer.input_layernorm(mlp_out, res)
                    if res.data_ptr() != residual.data_ptr():
                        residual.copy_(res)
                    q, k, v = next_layer.self_attn.project_qkv(next_hidden, (cos_buf, sin_buf))
                q_buf.copy_(q)
                k_buf.copy_(k)
                v_buf.copy_(v)

            return run_bridge

        def run_epilogue() -> None:
            last_layer = layers[-1]
            projected = last_layer.self_attn.o_proj(attn_out.flatten(1))
            if last_layer.mlp.gate_up_proj.supports_prequant_fp8_input:
                mlp_fp8, mlp_scale, res = last_layer.post_attention_layernorm.forward_quant_fp8(
                    projected, residual
                )
                mlp_out = last_layer.mlp.forward_fp8(mlp_fp8, mlp_scale, dtype)
            else:
                hidden, res = last_layer.post_attention_layernorm(projected, residual)
                mlp_out = last_layer.mlp(hidden)
            out_hidden, _ = model.norm(mlp_out, res)
            final_hidden.copy_(out_hidden)

        current_stream = cuda.current_stream(device)
        stream = cuda.Stream(device=device)
        stream.wait_stream(current_stream)
        if self._graph_pool is None:
            self._graph_pool = cuda.graph_pool_handle()
        pool = self._graph_pool

        bridge_fns = [make_bridge(idx) for idx in range(len(layers) - 1)]
        prologue_graph = cuda.CUDAGraph()
        bridge_graphs = [cuda.CUDAGraph() for _ in bridge_fns]
        epilogue_graph = cuda.CUDAGraph()

        with torch.inference_mode(), cuda.stream(stream):
            # Warm up all kernels on the capture stream before recording.
            run_prologue()
            for fn in bridge_fns:
                fn()
            run_epilogue()

            with cuda.graph(prologue_graph, pool=pool, stream=stream):
                run_prologue()
            for graph, fn in zip(bridge_graphs, bridge_fns):
                with cuda.graph(graph, pool=pool, stream=stream):
                    fn()
            with cuda.graph(epilogue_graph, pool=pool, stream=stream):
                run_epilogue()

        current_stream.wait_stream(stream)
        return _CapturedPiecewiseBucket(
            bucket_size=bucket_size,
            prologue=prologue_graph,
            bridges=bridge_graphs,
            epilogue=epilogue_graph,
            input_ids=input_ids,
            position_ids=position_ids,
            q=q_buf,
            k=k_buf,
            v=v_buf,
            attn_out=attn_out,
            final_hidden=final_hidden,
        )

    def run(
        self,
        input_ids: Any,
        position_ids: Any,
        logits_indices: Any,
        context: dict[str, Any],
    ) -> Any | None:
        """Execute a packed mixed batch via piecewise CUDA Graphs + eager paged attention."""
        num_tokens = int(input_ids.size(0))
        bucket = choose_piecewise_bucket(num_tokens, self.max_tokens)
        if bucket is None or bucket in self._disabled_sizes:
            return None

        capture = self._captures.get(bucket)
        if capture is None:
            try:
                capture = self._capture(bucket)
            except self.backend.torch.OutOfMemoryError as exc:
                self._disabled_sizes.add(bucket)
                logger.warning(
                    "Piecewise CUDA Graph token bucket %d ran out of memory during capture: %s",
                    bucket,
                    exc,
                )
                return None
            self._captures[bucket] = capture

        backend = self.backend
        layers = backend.model.model.layers

        capture.input_ids[:num_tokens].copy_(input_ids)
        capture.position_ids[:num_tokens].copy_(position_ids)
        if num_tokens < bucket:
            capture.input_ids[num_tokens:].zero_()
            capture.position_ids[num_tokens:].zero_()

        capture.prologue.replay()
        for layer_idx, layer in enumerate(layers):
            attn_module = layer.self_attn
            active_attn = _packed_attention_forward(
                backend,
                attn_module,
                context,
                capture.q[:num_tokens],
                capture.k[:num_tokens],
                capture.v[:num_tokens],
            )
            capture.attn_out[:num_tokens].copy_(active_attn)
            if layer_idx < len(backend._attention_layers):
                layer_name = backend._attention_layers[layer_idx][0]
                backend._attention_calls[layer_name] += 1
            if layer_idx < len(capture.bridges):
                capture.bridges[layer_idx].replay()
        capture.epilogue.replay()
        self.replays += 1

        if logits_indices.numel() == 0:
            return backend.model.lm_head(capture.final_hidden[:0])
        selected = capture.final_hidden.index_select(0, logits_indices)
        return backend.model.lm_head(selected)
