"""Online FP8 weight quantization config and linear layer method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tinyllm.quantization.base_config import QuantizationConfig, QuantizeMethodBase

FP8_WEIGHT_QUANT_SCHEMES = ("per_channel", "per_tensor")
FP8_SCALE_EPS = 1e-12


@dataclass(frozen=True)
class Fp8Config(QuantizationConfig):
    """Configuration for FP8 linear layer quantization."""

    is_checkpoint_fp8_serialized: bool = False
    weight_quant_scheme: str = "per_channel"
    use_fast_accum: bool = True
    ignored_layers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.weight_quant_scheme not in FP8_WEIGHT_QUANT_SCHEMES:
            choices = ", ".join(FP8_WEIGHT_QUANT_SCHEMES)
            raise ValueError(
                f"weight_quant_scheme must be one of: {choices}; "
                f"got {self.weight_quant_scheme!r}"
            )

    def get_name(self) -> str:
        return "fp8"

    def get_quant_method(
        self,
        layer: Any,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if prefix in self.ignored_layers:
            return None
        return Fp8LinearMethod(self)


class Fp8LinearMethod(QuantizeMethodBase):
    """FP8 linear method with online post-load weight quantization."""

    def __init__(self, quant_config: Fp8Config) -> None:
        self.quant_config = quant_config
        self._fp8_scaled_mm: Any = None
        self._fp8_scaled_mm_prequant: Any = None

    @property
    def supports_prequant_fp8_input(self) -> bool:
        return self.quant_config.weight_quant_scheme == "per_channel"

    def create_weights(
        self,
        layer: Any,
        input_size: int,
        output_size: int,
        params_dtype: Any,
    ) -> None:
        if self.quant_config.is_checkpoint_fp8_serialized:
            raise NotImplementedError(
                "Pre-quantized FP8 checkpoints are not supported yet; "
                "use online --quantization fp8 with BF16/FP16 checkpoints"
            )

        import torch
        from torch import nn

        weight = nn.Parameter(
            torch.empty((output_size, input_size), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: Any) -> None:
        import torch
        from torch import nn

        if layer.weight.is_meta:
            raise RuntimeError(
                f"Cannot quantize meta weight for layer {getattr(layer, 'prefix', '')!r}"
            )

        fp8_dtype = torch.float8_e4m3fn
        fp8_max = float(torch.finfo(fp8_dtype).max)
        weight_fp32 = layer.weight.data.to(torch.float32)

        if self.quant_config.weight_quant_scheme == "per_channel":
            # Weight layout is [out_features, in_features]; quantize each output channel (row).
            amax = weight_fp32.abs().amax(dim=1, keepdim=True).clamp(min=FP8_SCALE_EPS)
            weight_scale = amax / fp8_max
            stored_scale = weight_scale.t().contiguous()
        else:
            amax = weight_fp32.abs().amax().clamp(min=FP8_SCALE_EPS)
            weight_scale = amax / fp8_max
            stored_scale = weight_scale.reshape(1).contiguous()

        weight_fp8 = (weight_fp32 / weight_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
        del weight_fp32

        # Keep [in_features, out_features] column-major layout required by torch._scaled_mm
        # without copying the contiguous [out_features, in_features] FP8 buffer.
        layer.weight = nn.Parameter(weight_fp8.t(), requires_grad=False)
        layer.register_parameter(
            "weight_scale",
            nn.Parameter(stored_scale, requires_grad=False),
        )

        from tinyllm.ops.quantization.fp8 import fp8_scaled_mm, fp8_scaled_mm_prequant

        self._fp8_scaled_mm = fp8_scaled_mm
        self._fp8_scaled_mm_prequant = fp8_scaled_mm_prequant

    def apply(
        self,
        layer: Any,
        x: Any,
        bias: Any | None = None,
    ) -> Any:
        fp8_scaled_mm = self._fp8_scaled_mm
        if fp8_scaled_mm is None:
            from tinyllm.ops.quantization.fp8 import fp8_scaled_mm

            self._fp8_scaled_mm = fp8_scaled_mm
        return fp8_scaled_mm(
            x,
            layer.weight,
            layer.weight_scale,
            bias,
            use_fast_accum=self.quant_config.use_fast_accum,
        )

    def apply_prequant(
        self,
        layer: Any,
        x_fp8: Any,
        x_scale: Any,
        out_dtype: Any,
        bias: Any | None = None,
    ) -> Any:
        fp8_scaled_mm_prequant = self._fp8_scaled_mm_prequant
        if fp8_scaled_mm_prequant is None:
            from tinyllm.ops.quantization.fp8 import fp8_scaled_mm_prequant

            self._fp8_scaled_mm_prequant = fp8_scaled_mm_prequant
        return fp8_scaled_mm_prequant(
            x_fp8,
            x_scale,
            layer.weight,
            layer.weight_scale,
            out_dtype,
            bias,
            use_fast_accum=self.quant_config.use_fast_accum,
        )
