"""Dense and unpadded attention using the FlashAttention 4 CuTe interface."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def load_flash_attention4():
    try:
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
    except ImportError as exc:
        raise ImportError(
            "flash_attention_4 requires flash_attn.cute in this Python environment"
        ) from exc
    return flash_attn_func, flash_attn_varlen_func


@dataclass(frozen=True)
class FlashAttention4Layout:
    query_indices: torch.Tensor
    key_indices: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor

    @classmethod
    def from_mask(cls, attention_mask: torch.Tensor, query_length: int) -> FlashAttention4Layout:
        key_mask = attention_mask.bool()
        key_indices = key_mask.flatten().nonzero(as_tuple=True)[0]
        cu_seqlens_k = F.pad(key_mask.sum(-1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
        if query_length == key_mask.size(1):
            return cls(key_indices, key_indices, cu_seqlens_k, cu_seqlens_k)

        # Queries occupy the final physical columns after the padded KV history.
        query_mask = key_mask[:, -query_length:]
        query_indices = query_mask.flatten().nonzero(as_tuple=True)[0]
        cu_seqlens_q = F.pad(query_mask.sum(-1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
        return cls(query_indices, key_indices, cu_seqlens_q, cu_seqlens_k)


def flash_attention4(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    layout: FlashAttention4Layout | None, *, scale: float,
) -> torch.Tensor:
    """Accept batch/head/sequence/dim and return batch/sequence/head/dim."""
    dense, varlen = load_flash_attention4()
    query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
    if layout is None:
        output, _ = dense(query, key, value, softmax_scale=scale, causal=True)
        return output

    query_tokens = query.flatten(0, 1).index_select(0, layout.query_indices)
    key_tokens = key.flatten(0, 1).index_select(0, layout.key_indices)
    value_tokens = value.flatten(0, 1).index_select(0, layout.key_indices)
    output, _ = varlen(
        query_tokens, key_tokens, value_tokens,
        cu_seqlens_q=layout.cu_seqlens_q, cu_seqlens_k=layout.cu_seqlens_k,
        max_seqlen_q=query.size(1), max_seqlen_k=key.size(1),
        softmax_scale=scale, causal=True,
    )
    padded = output.new_zeros((query.size(0) * query.size(1), *output.shape[1:]))
    padded.index_copy_(0, layout.query_indices, output)
    return padded.unflatten(0, query.shape[:2])
