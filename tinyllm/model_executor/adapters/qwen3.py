"""Qwen3 projections shared by dense and paged KV attention."""
from __future__ import annotations

from typing import Any

from .base import ModelAdapter


def project_qwen3_qkv(
    module: Any, hidden_states: Any, position_embeddings: tuple[Any, Any],
) -> tuple[Any, Any, Any]:
    import torch

    batch_size, query_length, _ = hidden_states.shape
    hidden_shape = (batch_size, query_length, -1, module.head_dim)
    if hasattr(module, "qkv_proj"):
        query, key, value = module.qkv_proj(hidden_states).split(module.qkv_sizes, dim=-1)
    else:
        query = module.q_proj(hidden_states)
        key = module.k_proj(hidden_states)
        value = module.v_proj(hidden_states)
    query = module.q_norm(query.view(hidden_shape)).transpose(1, 2)
    key = module.k_norm(key.view(hidden_shape)).transpose(1, 2)
    value = value.view(hidden_shape).transpose(1, 2)
    cos, sin = (embedding.unsqueeze(1) for embedding in position_embeddings)

    def rotate(states: Any) -> Any:
        first, second = states.chunk(2, dim=-1)
        return states * cos + torch.cat((-second, first), dim=-1) * sin

    return rotate(query), rotate(key), value


class Qwen3Adapter(ModelAdapter):
    architectures = ("Qwen3ForCausalLM",)
    model_types = ("qwen3",)
    name = "qwen3"

    def find_attention_modules(self, model: Any) -> list[tuple[str, Any]]:
        modules = [
            (name, module)
            for name, module in model.named_modules()
            if name.endswith(".self_attn")
            and module.__class__.__name__ == "Qwen3Attention"
            and hasattr(module, "config")
        ]
        if not modules:
            raise RuntimeError(
                "Qwen3 config was detected, but no compatible Qwen3Attention layers were found"
            )
        return modules

    def project_qkv(self, backend: Any, module: Any, hidden_states: Any,
                    kwargs: dict[str, Any]) -> tuple[Any, Any, Any]:
        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None:
            raise RuntimeError("Qwen3 did not provide rotary position embeddings")
        return project_qwen3_qkv(module, hidden_states, position_embeddings)

    def layer_index(self, module: Any) -> int:
        return int(module.layer_idx)

    def attention_scale(self, module: Any) -> float:
        return float(module.scaling)

    def project_output(self, module: Any, attention_output: Any) -> Any:
        return module.o_proj(attention_output)

    def format_attention_output(self, module: Any, attention_output: Any) -> Any:
        return attention_output, None
