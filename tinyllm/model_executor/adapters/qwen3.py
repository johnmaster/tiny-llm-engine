"""Paged KV attention adapter for native and Transformers Qwen3."""

from __future__ import annotations

from typing import Any

from tinyllm.model_executor.adapters.base import ModelAdapter


class Qwen3Adapter(ModelAdapter):
    architectures = ("Qwen3ForCausalLM",)
    model_types = ("qwen3",)
    name = "qwen3"

    def find_attention_modules(self, model: Any) -> list[tuple[str, Any]]:
        modules = self._find_attention_by_class(model, "Qwen3Attention")
        if not modules:
            raise RuntimeError(
                "Qwen3 config was detected, but no compatible Qwen3Attention layers were found"
            )
        return modules

    def project_qkv(
        self, backend: Any, module: Any, hidden_states: Any, kwargs: dict[str, Any]
    ) -> tuple[Any, Any, Any]:
        from tinyllm.model_executor.models.qwen3 import Qwen3Attention, prepare_qwen3_qkv

        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None:
            raise RuntimeError("Qwen3 did not provide rotary position embeddings")
        if isinstance(module, Qwen3Attention):
            return module.project_qkv(
                hidden_states,
                position_embeddings,
                fp8_scale=kwargs.get("fp8_scale"),
                out_dtype=kwargs.get("fp8_out_dtype"),
            )
        return prepare_qwen3_qkv(
            module,
            module.q_proj(hidden_states),
            module.k_proj(hidden_states),
            module.v_proj(hidden_states),
            position_embeddings,
        )
