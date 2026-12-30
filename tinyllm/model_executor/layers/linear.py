"""Linear layer abstraction with pluggable quantization methods."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from tinyllm.quantization.base_config import QuantizationConfig, QuantizeMethodBase


class UnquantizedLinearMethod(QuantizeMethodBase):
    """Default dense linear method backed directly by ``F.linear``."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype | None,
    ) -> None:
        weight = nn.Parameter(
            torch.empty((output_size, input_size), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)


class LinearBase(nn.Module):
    """Linear layer delegating parameter layout and execution to ``quant_method``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prefix = prefix

        quant_method: QuantizeMethodBase | None = None
        if quant_config is not None:
            quant_method = quant_config.get_quant_method(self, prefix)
        self.quant_method: QuantizeMethodBase = (
            quant_method if quant_method is not None else UnquantizedLinearMethod()
        )

        self.quant_method.create_weights(
            self,
            input_size=in_features,
            output_size=out_features,
            params_dtype=params_dtype,
        )

        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=params_dtype),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    @property
    def supports_prequant_fp8_input(self) -> bool:
        return bool(getattr(self.quant_method, "supports_prequant_fp8_input", False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x, self.bias)

    def forward_fp8(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        return self.quant_method.apply_prequant(self, x_fp8, x_scale, out_dtype, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"quant_method={type(self.quant_method).__name__}"
        )
