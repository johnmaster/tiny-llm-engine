from __future__ import annotations

import argparse

from .model_executor.mock import MockBackend
from .engine import Engine
from .config import EngineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny continuous-batching inference skeleton")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--scheduling-policy", choices=("fcfs", "priority"),
                        default=EngineConfig.scheduling_policy)
    parser.add_argument("--priority", type=int, default=0,
                        help="request priority, with smaller values scheduled first under the priority policy")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512,
                        help="decode tokens plus prefill tokens allowed per scheduler iteration")
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction,
                        default=EngineConfig.async_scheduling,
                        help="plan next-step token quotas while the backend executes (default: enabled)")
    parser.add_argument("--cache-aware-admission-window", type=int, default=EngineConfig.cache_aware_admission_window,
                        help="prefer prefix-cache hits within the first N waiting requests (0 keeps FCFS)")
    parser.add_argument("--cache-aware-admission-threshold", type=float,
                        default=EngineConfig.cache_aware_admission_threshold,
                        help="minimum KV pool usage fraction for cache-aware admission (default: 0.5)")
    parser.add_argument("--kv-admission-watermark-blocks", type=int,
                        default=EngineConfig.kv_admission_watermark_blocks,
                        help="KV blocks to leave free for decode on concurrent admission (default: auto, "
                             "1%% of the pool rounded up, capped at --max-num-seqs)")
    parser.add_argument("--prefill-chunk-size", type=int, default=128,
                        help="maximum prompt tokens processed per sequence per iteration")
    parser.add_argument("--prefill-backend", choices=("packed", "hf", "triton_paged"),
                        default=EngineConfig.prefill_backend,
                        help="use packed native Qwen3, HF dense, or padded Triton paged prefill")
    prefix_caching = parser.add_mutually_exclusive_group()
    prefix_caching.add_argument("--enable-prefix-caching", action="store_true",
                                help="reuse exact full KV blocks from earlier prompts (default)")
    prefix_caching.add_argument("--disable-prefix-caching", dest="enable_prefix_caching",
                                action="store_false", help="disable KV prefix reuse")
    parser.set_defaults(enable_prefix_caching=EngineConfig.enable_prefix_caching)
    parser.add_argument("--max-prefix-cache-blocks", type=int, default=256)
    parser.add_argument("--model", help="Hugging Face model name or local model path; enables CUDA inference")
    parser.add_argument("--device", default="cuda", help="device for --model (default: cuda)")
    parser.add_argument("--cuda-graph-decode", action="store_true",
                        help="enable CUDA Graph replay for native Qwen3 paged decode")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument(
        "--attention-backend",
        choices=("sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"),
        default="sdpa",
        help="Dense attention implementation (RTX 5090: try flash_attention_4)",
    )
    args = parser.parse_args()
    if args.priority != 0 and args.scheduling_policy != "priority":
        parser.error("nonzero --priority requires --scheduling-policy priority")

    if args.model:
        from .model_executor.torch_backend import TorchCausalLMBackend

        backend = TorchCausalLMBackend(
            args.model, dtype=args.dtype, device=args.device,
            attention_backend=args.attention_backend,
            max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
            enable_cuda_graph_decode=args.cuda_graph_decode,
        )
        model_class = type(backend.model)
        print(f"Model implementation: {model_class.__module__}.{model_class.__name__}")
        print(f"Attention backend: {backend.attention_backend}")
    else:
        backend = MockBackend()
        print("Using MockBackend; pass --model <path> on the GPU server for real inference.")
    engine = Engine(backend, config=EngineConfig(max_num_seqs=args.max_num_seqs,
                                                  max_model_len=args.max_model_len,
                                                  max_num_batched_tokens=args.max_num_batched_tokens,
                                                  async_scheduling=args.async_scheduling,
                                                  scheduling_policy=args.scheduling_policy,
                                                  cache_aware_admission_window=args.cache_aware_admission_window,
                                                  cache_aware_admission_threshold=args.cache_aware_admission_threshold,
                                                  kv_admission_watermark_blocks=args.kv_admission_watermark_blocks,
                                                  prefill_chunk_size=args.prefill_chunk_size,
                                                  prefill_backend=args.prefill_backend,
                                                  enable_prefix_caching=args.enable_prefix_caching,
                                                  max_prefix_cache_blocks=args.max_prefix_cache_blocks))
    try:
        req = engine.generate(args.prompt, args.max_tokens, priority=args.priority)
        attention_summary = getattr(backend, "attention_summary", None)
        if attention_summary is not None:
            summary = attention_summary()
            if summary:
                print(summary)
        kv_cache_summary = getattr(backend, "kv_cache_summary", None)
        if kv_cache_summary is not None:
            print(kv_cache_summary())
        scheduler_stats = engine.stats()
        print("Scheduler:", {
            "max_num_batched_tokens": scheduler_stats["max_num_batched_tokens"],
            "prefill_chunk_size": scheduler_stats["prefill_chunk_size"],
            "prefill_backend": scheduler_stats["prefill_backend"],
        })
        prefix_stats = engine.stats().get("prefix_cache")
        if prefix_stats is not None:
            print(f"Prefix cache: {prefix_stats}")
        print(engine.backend.decode(req.output_tokens))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
