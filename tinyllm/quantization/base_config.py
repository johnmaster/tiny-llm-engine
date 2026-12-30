"""Base interfaces for weight quantization configs and layer methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class QuantizeMethodBase(ABC):
    """Per-layer quantization lifecycle hook (weight creation, post-load, forward)."""

    @abstractmethod
    def create_weights(
        self,
        layer: Any,
        input_size: int,
        output_size: int,
        params_dtype: Any,
    ) -> None:
        """Register weight and auxiliary parameters on ``layer``."""

    def process_weights_after_loading(self, layer: Any) -> None:
        """Transform or pack weights after checkpoint tensors have been loaded."""

    @abstractmethod
    def apply(
        self,
        layer: Any,
        x: Any,
        bias: Any | None = None,
    ) -> Any:
        """Run the linear projection on ``x``."""


class QuantizationConfig(ABC):
    """Model-level quantization policy resolving per-layer quantization methods."""

    @abstractmethod
    def get_name(self) -> str:
        """Return the canonical quantization method name (e.g., ``'fp8'``)."""

    @abstractmethod
    def get_quant_method(
        self,
        layer: Any,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        """Return the quantization method for ``layer`` at ``prefix``, or ``None``."""
