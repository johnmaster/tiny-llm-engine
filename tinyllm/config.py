"""Configuration for currently supported engine and scheduler settings."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    max_num_seqs: int = 8
    max_model_len: int = 8192
    max_num_batched_tokens: int = 512
    prefill_chunk_size: int = 128
    prefill_backend: str = "hf"
    enable_prefix_caching: bool = True
    max_prefix_cache_blocks: int = 256
    admission_scan_limit: int = 16
    kv_admission_watermark_blocks: int | None = None

    def __post_init__(self) -> None:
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
        if self.prefill_backend not in ("hf", "triton_paged"):
            raise ValueError("prefill_backend must be 'hf' or 'triton_paged'")
        if self.max_prefix_cache_blocks < 1:
            raise ValueError("max_prefix_cache_blocks must be at least 1")
        if self.admission_scan_limit < 1:
            raise ValueError("admission_scan_limit must be at least 1")
        if self.kv_admission_watermark_blocks is not None and self.kv_admission_watermark_blocks < 0:
            raise ValueError("kv_admission_watermark_blocks cannot be negative")
