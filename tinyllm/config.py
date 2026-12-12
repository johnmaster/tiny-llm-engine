"""Engine settings and validation shared by Python callers and the CLI."""

from dataclasses import dataclass


SCHEDULING_POLICIES = ("fcfs", "priority")
PREFILL_BACKENDS = ("packed", "hf", "triton_paged")


@dataclass(frozen=True)
class EngineConfig:
    """Batch limits, scheduling policy, and KV cache admission settings."""

    max_num_seqs: int = 8
    max_model_len: int = 8192
    max_num_batched_tokens: int = 512
    prefill_chunk_size: int = 128
    prefill_backend: str = "packed"
    enable_prefix_caching: bool = True
    max_prefix_cache_blocks: int = 256
    cache_aware_admission_window: int = 0
    kv_admission_watermark_blocks: int | None = None
    scheduler_reserve_full_isl: bool = True
    cache_aware_admission_threshold: float = 0.5
    async_scheduling: bool = True
    scheduling_policy: str = "fcfs"
    gpu_memory_utilization: float = 0.85

    def __post_init__(self) -> None:
        if self.scheduling_policy not in SCHEDULING_POLICIES:
            raise ValueError("scheduling_policy must be 'fcfs' or 'priority'")
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs must be at least 1")
        if self.max_model_len < 1:
            raise ValueError("max_model_len must be at least 1")
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be at least 1")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must fit one decode token per sequence")
        if self.prefill_chunk_size < 1:
            raise ValueError("prefill_chunk_size must be at least 1")
        if self.prefill_backend not in PREFILL_BACKENDS:
            raise ValueError("prefill_backend must be 'packed', 'hf', or 'triton_paged'")
        if self.max_prefix_cache_blocks < 1:
            raise ValueError("max_prefix_cache_blocks must be at least 1")
        if self.cache_aware_admission_window < 0:
            raise ValueError("cache_aware_admission_window cannot be negative")
        if not 0 <= self.cache_aware_admission_threshold <= 1:
            raise ValueError("cache_aware_admission_threshold must be between 0 and 1")
        watermark = self.kv_admission_watermark_blocks
        if watermark is not None and watermark < 0:
            raise ValueError("kv_admission_watermark_blocks cannot be negative")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
