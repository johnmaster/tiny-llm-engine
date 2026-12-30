"""Run one inference request from the command line."""

from __future__ import annotations

import argparse

from tinyllm.config import KV_CACHE_DTYPES, SCHEDULING_POLICIES, EngineConfig
from tinyllm.engine import LLMEngine
from tinyllm.model_executor import ModelBackend
from tinyllm.quantization import SUPPORTED_QUANTIZATION_METHODS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tiny continuous-batching inference skeleton")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--scheduling-policy", choices=SCHEDULING_POLICIES, default=EngineConfig.scheduling_policy
    )
    parser.add_argument(
        "--priority",
        type=int,
        default=0,
        help="request priority, with smaller values scheduled first under the priority policy",
    )
    parser.add_argument("--max-num-seqs", type=int, default=EngineConfig.max_num_seqs)
    parser.add_argument("--max-model-len", type=int, default=EngineConfig.max_model_len)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=EngineConfig.max_num_batched_tokens,
        help="decode tokens plus prefill tokens allowed per scheduler iteration",
    )
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=EngineConfig.async_scheduling,
        help="overlap next-step scheduling and GPU launch with current step execution (default: enabled)",
    )
    parser.add_argument(
        "--cache-aware-admission-window",
        type=int,
        default=EngineConfig.cache_aware_admission_window,
        help="prefer prefix-cache hits within the first N waiting requests (0 keeps FCFS)",
    )
    parser.add_argument(
        "--cache-aware-admission-threshold",
        type=float,
        default=EngineConfig.cache_aware_admission_threshold,
        help="minimum KV pool usage fraction for cache-aware admission (default: %(default)s)",
    )
    parser.add_argument(
        "--kv-admission-watermark-blocks",
        type=int,
        default=EngineConfig.kv_admission_watermark_blocks,
        help="KV blocks to leave free for decode on concurrent admission (default: auto, "
        "1%% of the pool rounded up, capped at --max-num-seqs)",
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=EngineConfig.prefill_chunk_size,
        help="maximum prompt tokens processed per sequence per iteration",
    )
    prefix_caching = parser.add_mutually_exclusive_group()
    prefix_caching.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        help="reuse exact full KV blocks from earlier prompts (default)",
    )
    prefix_caching.add_argument(
        "--disable-prefix-caching",
        dest="enable_prefix_caching",
        action="store_false",
        help="disable KV prefix reuse",
    )
    parser.set_defaults(enable_prefix_caching=EngineConfig.enable_prefix_caching)
    parser.add_argument(
        "--max-prefix-cache-blocks", type=int, default=EngineConfig.max_prefix_cache_blocks
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model name or local model path for inference",
    )
    parser.add_argument("--device", default="cuda", help="device for --model (default: cuda)")
    parser.add_argument(
        "--cuda-graph-decode",
        action="store_true",
        help="enable CUDA Graph replay for native Qwen3 paged decode",
    )
    parser.add_argument(
        "--piecewise-cuda-graph",
        action="store_true",
        help="enable piecewise CUDA Graph replay for native Qwen3 mixed/packed batches",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=EngineConfig.gpu_memory_utilization,
        help="fraction of total GPU memory available for model, activations, and KV cache (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto"
    )
    parser.add_argument(
        "--quantization",
        choices=SUPPORTED_QUANTIZATION_METHODS,
        default=None,
        help="online weight quantization method for native Qwen3 (e.g., fp8)",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        choices=KV_CACHE_DTYPES,
        default="auto",
        help="KV cache storage dtype: auto (matches model dtype) or fp8 (float8_e4m3fn)",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"),
        default="sdpa",
        help="Dense attention implementation (RTX 5090: try flash_attention_4)",
    )
    return parser


def _engine_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        async_scheduling=args.async_scheduling,
        scheduling_policy=args.scheduling_policy,
        cache_aware_admission_window=args.cache_aware_admission_window,
        cache_aware_admission_threshold=args.cache_aware_admission_threshold,
        kv_admission_watermark_blocks=args.kv_admission_watermark_blocks,
        prefill_chunk_size=args.prefill_chunk_size,
        enable_prefix_caching=args.enable_prefix_caching,
        max_prefix_cache_blocks=args.max_prefix_cache_blocks,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )


def _create_backend(args: argparse.Namespace, config: EngineConfig) -> ModelBackend:
    from tinyllm.model_executor.torch_backend import TorchCausalLMBackend

    backend = TorchCausalLMBackend(
        args.model,
        dtype=args.dtype,
        device=args.device,
        attention_backend=args.attention_backend,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=config.max_num_seqs,
        max_model_len=config.max_model_len,
        max_num_batched_tokens=config.max_num_batched_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
        enable_cuda_graph_decode=args.cuda_graph_decode,
        enable_piecewise_cuda_graph=args.piecewise_cuda_graph,
    )
    model_class = type(backend.model)
    print(f"Model implementation: {model_class.__module__}.{model_class.__name__}")
    print(f"Attention backend: {backend.attention_backend}")
    if backend.quantization is not None:
        print(f"Quantization: {backend.quantization}")
    if backend.kv_cache_dtype != "auto":
        print(f"KV cache dtype: {backend.kv_cache_dtype} ({backend.kv_cache.dtype})")
    return backend


def _print_diagnostics(engine: LLMEngine) -> None:
    backend = engine.backend
    attention_summary = getattr(backend, "attention_summary", None)
    if attention_summary is not None:
        summary = attention_summary()
        if summary:
            print(summary)
    kv_cache_summary = getattr(backend, "kv_cache_summary", None)
    if kv_cache_summary is not None:
        print(kv_cache_summary())

    stats = engine.stats()
    scheduler_keys = ("max_num_batched_tokens", "prefill_chunk_size")
    print("Scheduler:", {key: stats[key] for key in scheduler_keys})
    prefix_stats = stats.get("prefix_cache")
    if prefix_stats is not None:
        print(f"Prefix cache: {prefix_stats}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.priority != 0 and args.scheduling_policy != "priority":
        parser.error("nonzero --priority requires --scheduling-policy priority")

    config = _engine_config(args)
    backend = _create_backend(args, config)
    engine = LLMEngine(backend, config=config)
    try:
        req = engine.generate(args.prompt, args.max_tokens, priority=args.priority)
        _print_diagnostics(engine)
        print(backend.decode(req.output_tokens))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
