# tiny-llm-engine

A lightweight LLM inference engine with continuous batching, paged KV storage, and prefix caching.

## Quick start

Run inference against a local checkpoint or Hugging Face model ID, or list all CLI options.

```bash
python -m tinyllm --model /path/to/model --prompt "Hello" --max-tokens 32
python -m tinyllm --help
```

## Run on a GPU server

Activate the CUDA PyTorch environment you will use for inference. Install the CUDA toolkit
(`nvcc`) and Ninja, then run from the repository root.

```bash
bash scripts/prepare_gpu.sh
bash scripts/prepare_gpu.sh --test -- --model /path/to/model --prompt "Hello" --max-tokens 32
```

The first command builds the CUDA extension. The second also tests the kernels on a
visible GPU and runs inference. `--model` accepts a Hugging Face model ID or a local
checkpoint path.

For an offline build, set `TORCH_CUDA_ARCH_LIST` to the target GPU's compute capability.
Rebuild when the CUDA sources, target architecture, or PyTorch environment changes.

With native Qwen3, default RoPE, and Triton, add `--cuda-graph-decode` to enable CUDA Graph
replay. The attention summary reports the replay count.

## Scheduling and cache settings

Each iteration schedules ready decode tokens first, then uses the remaining budget for prefill.

| Setting | Default and controls |
| --- | --- |
| Admission order | FCFS. Use `--scheduling-policy priority` and `--priority` to schedule smaller priority values first. |
| Cache-aware admission | Use `--cache-aware-admission-window N` to favor prefix hits within the first N waiting requests under FCFS. The default KV usage threshold is 50%. |
| Prefix caching | Enabled for paged KV backends. `--disable-prefix-caching` turns it off. `--max-prefix-cache-blocks` caps the index at 256 blocks by default. |
| Async scheduling | Enabled. Use `--no-async-scheduling` to disable planning during backend execution. |
| Prefill | `packed` for native Qwen3 and dense prefill for other models. Use `--prefill-backend hf` or `--prefill-backend triton_paged` to choose explicitly. |
| Full-input admission | Python's `EngineConfig.scheduler_reserve_full_isl` checks whether all known input tokens fit before admission. Set it to `False` to admit by current chunk size. |

## Tests and benchmarks

```bash
python -m unittest discover -s tests -t . -v
python -m benchmarks.benchmark_prefill --model /path/to/model
```

See [model-based validation scripts](tests/e2e/) for chunked prefill, prefix reuse, and
scheduler churn, and [GPU attention checks](tests/kernels/attention/) for prefill and decode.
