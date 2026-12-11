"""Interfaces between model architectures and shared inference components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ModelAdapter(ABC):
    """Model-family implementation used by the shared paged attention path."""

    architectures: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    name: str

    @abstractmethod
    def find_attention_modules(self, model: Any) -> list[tuple[str, Any]]:
        """Find the attention layers that use this adapter's forward contract."""

    @abstractmethod
    def project_qkv(
        self, backend: Any, module: Any, hidden_states: Any, kwargs: dict[str, Any]
    ) -> tuple[Any, Any, Any]:
        """Project and position-encode Q/K/V as ``[batch, heads, seq, dim]``."""

    def layer_index(self, module: Any) -> int:
        """Return the model layer index used to address the KV cache."""
        return int(module.layer_idx)

    def attention_scale(self, module: Any) -> float:
        """Return the scale applied to QK scores."""
        return float(module.scaling)

    def project_output(self, module: Any, attention_output: Any) -> Any:
        """Apply the model family's output projection."""
        return module.o_proj(attention_output)

    def format_attention_output(self, module: Any, attention_output: Any) -> Any:
        """Return the projected hidden states and optional attention weights."""
        return attention_output, None

    @staticmethod
    def _find_attention_by_class(model: Any, class_name: str) -> list[tuple[str, Any]]:
        return [
            (name, module)
            for name, module in model.named_modules()
            if name.endswith(".self_attn")
            and module.__class__.__name__ == class_name
            and hasattr(module, "config")
        ]
