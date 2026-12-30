"""One-shot RTX 5090 / SM89+ verification and benchmark suite for W8A8 FP8 vs BF16.

Usage on GPU server:
    python3 tests/e2e/verify_fp8.py --model /data/lingbok/models/Qwen3-8B --build-kernels
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tinyllm.config import EngineConfig
from tinyllm.engine import LLMEngine
from tinyllm.model_executor.layers.linear import LinearBase
from tinyllm.model_executor.torch_backend import TorchCausalLMBackend
from tinyllm.ops.cuda_kernels import load_cuda_kernels
from tinyllm.ops.quantization.fp8 import probe_fp8_scaled_mm_mode
from tinyllm.quantization import Fp8Config

GIB = 1024**3

DEFAULT_PROMPTS = (
    "Explain how paged KV cache reduces memory fragmentation in LLM serving in three concise sentences.",
    "Summarize the difference between prefill and decode stages in autoregressive transformers.",
    "Write a short Python function that computes Fibonacci numbers iteratively.",
    "What are the main benefits of grouped-query attention (GQA) over multi-head attention?",
)


@dataclass
class RunMetrics:
    label: str
    quantization: str | None
    kv_cache_dtype: str
    cuda_graph: bool
    weight_gib: float
    kv_blocks: int
    available_kv_gib: float
    kv_storage_backend: str
    first_token_logits: torch.Tensor
    generated_tokens: list[int]
    generated_text: str
    single_ttft_ms: float
    single_decode_tok_s: float
    batch_throughput_tok_s: float
    decode_graph_replays: int
    piecewise_graph_replays: int


def _reset_cuda_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _model_parameter_bytes(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += param.numel() * param.element_size()
    return total


def _verify_fp8_model_layout(model: Any, expected_scheme: str) -> None:
    """Assert transformer projections are FP8 while embeddings, norms, and lm_head stay dense."""
    if model.model.embed_tokens.weight.dtype not in (torch.bfloat16, torch.float16):
        raise AssertionError(
            f"embed_tokens should remain BF16/FP16; got {model.model.embed_tokens.weight.dtype}"
        )
    if model.lm_head.weight.dtype not in (torch.bfloat16, torch.float16):
        raise AssertionError(f"lm_head should remain BF16/FP16; got {model.lm_head.weight.dtype}")
    if model.model.norm.weight.dtype not in (torch.bfloat16, torch.float16):
        raise AssertionError(f"model.norm should remain BF16/FP16; got {model.model.norm.weight.dtype}")

    for idx, layer in enumerate(model.model.layers):
        for proj_name, proj in (
            ("qkv_proj", layer.self_attn.qkv_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("gate_up_proj", layer.mlp.gate_up_proj),
            ("down_proj", layer.mlp.down_proj),
        ):
            if proj.weight.dtype != torch.float8_e4m3fn:
                raise AssertionError(
                    f"layer {idx} {proj_name} weight expected float8_e4m3fn, got {proj.weight.dtype}"
                )
            expected_scale_shape = (
                (1, proj.out_features) if expected_scheme == "per_channel" else (1,)
            )
            if tuple(proj.weight_scale.shape) != expected_scale_shape:
                raise AssertionError(
                    f"layer {idx} {proj_name} weight_scale expected {expected_scale_shape}, "
                    f"got {tuple(proj.weight_scale.shape)}"
                )


def _time_cuda_op(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.inference_mode()
def run_microbenchmark(scheme: str, use_fast_accum: bool, dtype: torch.dtype) -> None:
    print("\n=== Phase 1: Single-Op Microbenchmark (Qwen3-8B Projection Shapes) ===")
    print(
        f"{'Shape (K->N)':<16} {'M':>5} {'BF16 (ms)':>11} {'FP8 (ms)':>11} "
        f"{'Speedup':>9} {'Cosine':>9}"
    )
    print("-" * 66)

    shapes = (
        (4096, 6144),
        (4096, 4096),
        (4096, 24576),
        (12288, 4096),
    )
    token_counts = (1, 8, 128, 512)
    for in_features, out_features in shapes:
        weight = torch.randn(out_features, in_features, device="cuda", dtype=dtype) * 0.02
        fp8_layer = LinearBase(
            in_features,
            out_features,
            quant_config=Fp8Config(
                weight_quant_scheme=scheme,
                use_fast_accum=use_fast_accum,
            ),
            prefix="bench.proj",
        )
        fp8_layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        fp8_layer.quant_method.process_weights_after_loading(fp8_layer)

        for tokens in token_counts:
            x = torch.randn(tokens, in_features, device="cuda", dtype=dtype)
            bf16_out = F.linear(x, weight)
            fp8_out = fp8_layer(x)
            cosine = float(
                F.cosine_similarity(
                    fp8_out.float().flatten(), bf16_out.float().flatten(), dim=0
                )
            )
            if cosine < 0.99:
                raise AssertionError(
                    f"Microbenchmark accuracy too low for ({in_features}->{out_features}, M={tokens}): "
                    f"cosine={cosine:.6f}"
                )
            bf16_ms = _time_cuda_op(lambda: F.linear(x, weight))
            fp8_ms = _time_cuda_op(lambda: fp8_layer(x))
            speedup = bf16_ms / max(fp8_ms, 1e-9)
            print(
                f"{f'{in_features}->{out_features}':<16} {tokens:>5} "
                f"{bf16_ms:>11.4f} {fp8_ms:>11.4f} {speedup:>8.2f}x {cosine:>9.5f}"
            )
        del weight, fp8_layer
        _reset_cuda_memory()


@torch.inference_mode()
def _capture_first_token_logits(backend: TorchCausalLMBackend, prompt: str) -> torch.Tensor:
    token_ids = backend.encode(prompt)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=backend.device)
    position_ids = torch.arange(len(token_ids), dtype=torch.long, device=backend.device).unsqueeze(0)
    output = backend.model(
        input_ids=input_ids,
        position_ids=position_ids,
        use_cache=False,
        return_dict=True,
    )
    return output.logits[0, -1].detach().float().cpu()


def _measure_single_request(
    engine: LLMEngine,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> tuple[list[int], float, float]:
    """Return (output_tokens, ttft_ms, decode_tok_s)."""
    engine.start()
    submitted_at = time.perf_counter()
    req = engine.submit(prompt, max_tokens=max_tokens)
    first_token_at: float | None = None
    deadline = time.monotonic() + timeout
    while not req.done.is_set():
        if first_token_at is None and req.output_tokens:
            first_token_at = time.perf_counter()
        if time.monotonic() >= deadline:
            engine.cancel(req)
            raise TimeoutError("single request timed out")
        time.sleep(0.0005)
    finished_at = time.perf_counter()
    if req.error is not None:
        raise RuntimeError(req.error)
    if first_token_at is None:
        first_token_at = finished_at

    tokens = list(req.output_tokens)
    ttft_ms = (first_token_at - submitted_at) * 1000.0
    decode_tokens = max(0, len(tokens) - 1)
    decode_secs = max(finished_at - first_token_at, 1e-6)
    decode_tok_s = decode_tokens / decode_secs if decode_tokens > 0 else 0.0
    return tokens, ttft_ms, decode_tok_s


def _measure_concurrent_batch(
    engine: LLMEngine,
    prompts: list[str],
    max_tokens: int,
    timeout: float,
) -> float:
    """Submit all prompts simultaneously and measure aggregate output tok/s."""
    engine.start()
    start = time.perf_counter()
    requests = [engine.submit(prompt, max_tokens=max_tokens) for prompt in prompts]
    for req in requests:
        if not engine.wait(req, timeout):
            engine.cancel(req)
            raise TimeoutError(f"concurrent request {req.request_id} timed out")
        if req.error is not None:
            raise RuntimeError(req.error)
    elapsed = max(time.perf_counter() - start, 1e-6)
    total_output_tokens = sum(len(req.output_tokens) for req in requests)
    return total_output_tokens / elapsed


def run_engine_profile(
    *,
    label: str,
    model_path: str,
    dtype: str,
    attention_backend: str,
    quantization: str | None,
    kv_cache_dtype: str,
    enable_cuda_graph: bool,
    max_num_seqs: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    max_tokens: int,
    gpu_memory_utilization: float,
    expected_fp8_scheme: str | None,
    timeout: float,
) -> RunMetrics:
    _reset_cuda_memory()
    print(f"\n=== Running Profile: {label} ===")
    backend = TorchCausalLMBackend(
        model_path,
        dtype=dtype,
        device="cuda",
        attention_backend=attention_backend,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_cuda_graph_decode=enable_cuda_graph,
        enable_piecewise_cuda_graph=enable_cuda_graph,
    )
    engine = LLMEngine(
        backend,
        config=EngineConfig(
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            prefill_chunk_size=min(256, max_num_batched_tokens),
            enable_prefix_caching=False,
            gpu_memory_utilization=gpu_memory_utilization,
        ),
    )
    try:
        if quantization == "fp8" and expected_fp8_scheme is not None:
            _verify_fp8_model_layout(backend.model, expected_fp8_scheme)
        if kv_cache_dtype == "fp8" and backend.kv_cache.dtype != torch.float8_e4m3fn:
            raise AssertionError(
                f"Expected float8_e4m3fn KV cache, got {backend.kv_cache.dtype}"
            )

        weight_gib = _model_parameter_bytes(backend.model) / GIB
        kv_blocks = backend.kv_cache.manager.num_blocks
        available_kv_gib = backend._profiled_kv_memory_bytes / GIB
        kv_storage_backend = backend.kv_cache.storage_backend
        first_token_logits = _capture_first_token_logits(backend, DEFAULT_PROMPTS[0])

        # Warmup (triggers Triton JIT and CUDA Graph capture before timing).
        engine.generate(DEFAULT_PROMPTS[0], max_tokens=8, timeout=timeout)
        batch_prompts = [
            f"[req {idx}] {DEFAULT_PROMPTS[idx % len(DEFAULT_PROMPTS)]}"
            for idx in range(max_num_seqs)
        ]
        _measure_concurrent_batch(engine, batch_prompts, max_tokens=4, timeout=timeout)

        # Timed measurements.
        generated_tokens, single_ttft_ms, single_decode_tok_s = _measure_single_request(
            engine,
            DEFAULT_PROMPTS[0],
            max_tokens=max_tokens,
            timeout=timeout,
        )
        generated_text = backend.decode(generated_tokens)
        batch_tok_s = _measure_concurrent_batch(
            engine,
            batch_prompts,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        decode_replays = backend._decode_graph.replays if backend._decode_graph is not None else 0
        piecewise_replays = (
            backend._piecewise_graph.replays if backend._piecewise_graph is not None else 0
        )

        print(
            f"  weight={weight_gib:.2f} GiB | kv={kv_cache_dtype}/{kv_storage_backend} "
            f"blocks={kv_blocks} ({available_kv_gib:.2f} GiB) | "
            f"TTFT={single_ttft_ms:.1f} ms | decode={single_decode_tok_s:.1f} tok/s | "
            f"batch({max_num_seqs})={batch_tok_s:.1f} tok/s | "
            f"graph_replays(decode={decode_replays}, piecewise={piecewise_replays})"
        )
        preview = generated_text.replace("\n", " ")[:120]
        print(f"  sample output: {preview!r}")

        return RunMetrics(
            label=label,
            quantization=quantization,
            kv_cache_dtype=kv_cache_dtype,
            cuda_graph=enable_cuda_graph,
            weight_gib=weight_gib,
            kv_blocks=kv_blocks,
            available_kv_gib=available_kv_gib,
            kv_storage_backend=kv_storage_backend,
            first_token_logits=first_token_logits,
            generated_tokens=generated_tokens,
            generated_text=generated_text,
            single_ttft_ms=single_ttft_ms,
            single_decode_tok_s=single_decode_tok_s,
            batch_throughput_tok_s=batch_tok_s,
            decode_graph_replays=decode_replays,
            piecewise_graph_replays=piecewise_replays,
        )
    finally:
        engine.shutdown()
        del engine
        del backend
        _reset_cuda_memory()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end RTX 5090 / SM89+ verification and benchmark for W8A8 FP8 vs BF16"
    )
    parser.add_argument("--model", required=True, help="Path to BF16 Qwen3-8B checkpoint")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument(
        "--attention-backend",
        choices=("sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"),
        default="sdpa",
    )
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--build-kernels",
        action="store_true",
        help="rebuild tinyllm_cuda_kernels.so before running verification",
    )
    parser.add_argument(
        "--skip-microbench",
        action="store_true",
        help="skip Phase 1 single-op microbenchmark",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("verify_fp8.py requires a CUDA GPU (SM89+)")

    if args.build_kernels:
        print("=== Rebuilding native CUDA kernels ===")
        subprocess.run([sys.executable, "-m", "tinyllm.ops.build_cuda_kernels"], check=True)

    loaded_ext = load_cuda_kernels()
    has_fp8_quant_op = hasattr(torch.ops.tinyllm_cuda, "dynamic_per_token_quant_fp8")
    has_fused_norm_quant_op = hasattr(torch.ops.tinyllm_cuda, "fused_add_rms_norm_quant_fp8")
    has_fp8_kv_op = hasattr(torch.ops.tinyllm_cuda, "reshape_and_cache_fp8")
    device = torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(device)
    total_vram_gib = torch.cuda.get_device_properties(device).total_memory / GIB
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    scheme, use_fast_accum = probe_fp8_scaled_mm_mode(device, torch_dtype)

    print("=== Environment & Hardware ===")
    print(f"  GPU: {torch.cuda.get_device_name(device)} (SM{major}{minor}, {total_vram_gib:.1f} GiB)")
    print(f"  PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(
        f"  CUDA extension loaded: {loaded_ext} | "
        f"fp8_quant={has_fp8_quant_op}, fused_norm_quant={has_fused_norm_quant_op}, "
        f"fp8_kv_cache={has_fp8_kv_op}"
    )
    print(f"  Probed W8A8 FP8 mode: scheme={scheme}, use_fast_accum={use_fast_accum}")

    if not args.skip_microbench:
        run_microbenchmark(scheme, use_fast_accum, torch_dtype)

    common = dict(
        model_path=args.model,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        timeout=args.timeout,
    )

    bf16_eager = run_engine_profile(
        label="BF16 Eager",
        quantization=None,
        kv_cache_dtype="auto",
        enable_cuda_graph=False,
        expected_fp8_scheme=None,
        **common,
    )
    bf16_graph = run_engine_profile(
        label="BF16 CUDA Graph",
        quantization=None,
        kv_cache_dtype="auto",
        enable_cuda_graph=True,
        expected_fp8_scheme=None,
        **common,
    )
    fp8_eager = run_engine_profile(
        label="FP8 Eager",
        quantization="fp8",
        kv_cache_dtype="auto",
        enable_cuda_graph=False,
        expected_fp8_scheme=scheme,
        **common,
    )
    fp8_graph = run_engine_profile(
        label="FP8 CUDA Graph",
        quantization="fp8",
        kv_cache_dtype="auto",
        enable_cuda_graph=True,
        expected_fp8_scheme=scheme,
        **common,
    )
    fp8_kv_graph = run_engine_profile(
        label="FP8 + FP8KV Graph",
        quantization="fp8",
        kv_cache_dtype="fp8",
        enable_cuda_graph=True,
        expected_fp8_scheme=scheme,
        **common,
    )

    # Accuracy & consistency assertions
    logits_cos = float(
        F.cosine_similarity(
            fp8_eager.first_token_logits, bf16_eager.first_token_logits, dim=0
        )
    )
    bf16_top1 = int(bf16_eager.first_token_logits.argmax().item())
    fp8_top1 = int(fp8_eager.first_token_logits.argmax().item())
    graph_exact_match = fp8_graph.generated_tokens == fp8_eager.generated_tokens
    weight_saved_gib = bf16_eager.weight_gib - fp8_eager.weight_gib
    weight_saved_pct = (weight_saved_gib / bf16_eager.weight_gib) * 100.0

    print("\n=== Final Comparison Summary (BF16 vs W8A8 FP8 vs FP8+FP8KV) ===")
    print(
        f"{'Profile':<18} {'Weights(GiB)':>12} {'AvailKV(GiB)':>12} {'KV Blocks':>10} "
        f"{'TTFT(ms)':>10} {'Decode(tok/s)':>14} {'Batch(tok/s)':>13}"
    )
    print("-" * 95)
    for row in (bf16_eager, bf16_graph, fp8_eager, fp8_graph, fp8_kv_graph):
        print(
            f"{row.label:<18} {row.weight_gib:>12.2f} {row.available_kv_gib:>12.2f} "
            f"{row.kv_blocks:>10d} {row.single_ttft_ms:>10.1f} "
            f"{row.single_decode_tok_s:>14.1f} {row.batch_throughput_tok_s:>13.1f}"
        )

    kv_budget_gain_gib = fp8_eager.available_kv_gib - bf16_eager.available_kv_gib
    print("\n=== Verification Checks ===")
    print(f"  Weight memory saved: {weight_saved_gib:.2f} GiB ({weight_saved_pct:.1f}%)")
    print(
        f"  Available KV budget (Eager): {bf16_eager.available_kv_gib:.2f} -> "
        f"{fp8_eager.available_kv_gib:.2f} GiB (+{kv_budget_gain_gib:.2f} GiB)"
    )
    print(
        f"  First-token logits cosine (FP8 vs BF16): {logits_cos:.5f} "
        f"(top1 bf16={bf16_top1}, fp8={fp8_top1})"
    )
    print(f"  FP8 Graph vs FP8 Eager greedy token match: {graph_exact_match}")
    print(
        f"  FP8 Graph replays: decode={fp8_graph.decode_graph_replays}, "
        f"piecewise={fp8_graph.piecewise_graph_replays}"
    )
    print(
        f"  FP8+FP8KV Graph: storage={fp8_kv_graph.kv_storage_backend}, "
        f"replays(decode={fp8_kv_graph.decode_graph_replays}, "
        f"piecewise={fp8_kv_graph.piecewise_graph_replays})"
    )

    failures: list[str] = []
    if weight_saved_gib <= 0.0:
        failures.append(f"Expected FP8 to reduce weight memory, got delta={weight_saved_gib:.2f} GiB")
    if kv_budget_gain_gib <= 0.0:
        failures.append(
            f"Expected FP8 to increase available KV budget, got delta={kv_budget_gain_gib:.2f} GiB"
        )
    if logits_cos < 0.99:
        failures.append(f"First-token logits cosine {logits_cos:.5f} < 0.99")
    if not graph_exact_match:
        failures.append("FP8 CUDA Graph output tokens diverged from FP8 Eager")
    if fp8_graph.decode_graph_replays == 0 and fp8_graph.piecewise_graph_replays == 0:
        failures.append("Expected FP8 CUDA Graph profile to replay at least one captured graph")
    if fp8_kv_graph.decode_graph_replays == 0 and fp8_kv_graph.piecewise_graph_replays == 0:
        failures.append("Expected FP8+FP8KV CUDA Graph profile to replay at least one captured graph")

    if failures:
        print("\nFAILED:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nALL FP8 VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
