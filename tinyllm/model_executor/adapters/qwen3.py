"""Paged KV attention adapter for native and Transformers Qwen3."""
from __future__ import annotations

from typing import Any

from .base import ModelAdapter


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
        from ..models.qwen3 import Qwen3Attention, prepare_qwen3_qkv

        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None:
            raise RuntimeError("Qwen3 did not provide rotary position embeddings")
        if isinstance(module, Qwen3Attention):
            return module.project_qkv(hidden_states, position_embeddings)
        return prepare_qwen3_qkv(
            module,
            module.q_proj(hidden_states),
            module.k_proj(hidden_states),
            module.v_proj(hidden_states),
            position_embeddings,
        )
