"""Registry resolving CLI / backend quantization options into QuantizationConfig."""

from __future__ import annotations

from typing import Any

from tinyllm.quantization.base_config import QuantizationConfig
from tinyllm.quantization.fp8 import Fp8Config

SUPPORTED_QUANTIZATION_METHODS = ("fp8",)


def resolve_quantization_config(
    quantization: str | None,
    model_config: Any = None,
) -> QuantizationConfig | None:
    """Resolve an explicit quantization method name into a ``QuantizationConfig``."""
    if quantization is None:
        return None

    if quantization not in SUPPORTED_QUANTIZATION_METHODS:
        choices = ", ".join(SUPPORTED_QUANTIZATION_METHODS)
        raise ValueError(
            f"Unsupported quantization method {quantization!r}; supported: {choices}"
        )

    if model_config is not None and getattr(model_config, "quantization_config", None):
        raise ValueError(
            "Pre-quantized checkpoints with quantization_config are not supported yet; "
            "use an unquantized BF16/FP16 checkpoint with --quantization fp8"
        )

    if quantization == "fp8":
        return Fp8Config(is_checkpoint_fp8_serialized=False)

    raise ValueError(f"Unsupported quantization method {quantization!r}")
