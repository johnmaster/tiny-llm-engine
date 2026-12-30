"""Unit tests for quantization base contracts and LinearBase."""

from __future__ import annotations

from unittest import TestCase, skipUnless

from tinyllm.quantization import QuantizationConfig, QuantizeMethodBase

try:
    import torch
    from torch import nn

    from tinyllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
except ImportError:
    torch = None
    nn = None
    LinearBase = None
    UnquantizedLinearMethod = None


class _DummyQuantMethod(QuantizeMethodBase):
    def __init__(self) -> None:
        self.created: list[tuple[int, int, object]] = []
        self.processed_layers: list[object] = []

    def create_weights(self, layer, input_size, output_size, params_dtype) -> None:
        self.created.append((input_size, output_size, params_dtype))
        if torch is not None and isinstance(layer, nn.Module):
            layer.register_parameter(
                "weight",
                nn.Parameter(torch.zeros((output_size, input_size), dtype=params_dtype), requires_grad=False),
            )

    def process_weights_after_loading(self, layer) -> None:
        self.processed_layers.append(layer)

    def apply(self, layer, x, bias=None):
        return x


class _DummyQuantConfig(QuantizationConfig):
    def __init__(self, method: QuantizeMethodBase | None, *, skip_prefix: str = "") -> None:
        self.method = method
        self.skip_prefix = skip_prefix
        self.seen_prefixes: list[str] = []

    def get_name(self) -> str:
        return "dummy"

    def get_quant_method(self, layer, prefix: str) -> QuantizeMethodBase | None:
        self.seen_prefixes.append(prefix)
        if self.skip_prefix and prefix == self.skip_prefix:
            return None
        return self.method


class QuantizationBaseContractTest(TestCase):
    def test_abstract_bases_cannot_be_instantiated_directly(self):
        with self.assertRaises(TypeError):
            QuantizeMethodBase()
        with self.assertRaises(TypeError):
            QuantizationConfig()

    def test_default_process_weights_after_loading_is_noop(self):
        class MinimalMethod(QuantizeMethodBase):
            def create_weights(self, layer, input_size, output_size, params_dtype) -> None:
                pass

            def apply(self, layer, x, bias=None):
                return x

        method = MinimalMethod()
        self.assertIsNone(method.process_weights_after_loading(object()))

    def test_quant_config_dispatches_by_prefix(self):
        method = _DummyQuantMethod()
        config = _DummyQuantConfig(method, skip_prefix="model.layers.0.mlp.down_proj")

        self.assertEqual(config.get_name(), "dummy")
        self.assertIs(config.get_quant_method(object(), "model.layers.0.self_attn.qkv_proj"), method)
        self.assertIsNone(config.get_quant_method(object(), "model.layers.0.mlp.down_proj"))
        self.assertEqual(
            config.seen_prefixes,
            ["model.layers.0.self_attn.qkv_proj", "model.layers.0.mlp.down_proj"],
        )


@skipUnless(torch is not None, "LinearBase tests require PyTorch")
class LinearBaseTest(TestCase):
    def test_unquantized_linear_base_matches_nn_linear_with_and_without_bias(self):
        torch.manual_seed(0)
        x = torch.randn(3, 8)
        for use_bias in (False, True):
            ref = nn.Linear(8, 12, bias=use_bias)
            layer = LinearBase(8, 12, bias=use_bias, prefix="model.layers.0.self_attn.o_proj")

            self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)
            self.assertEqual(layer.in_features, 8)
            self.assertEqual(layer.out_features, 12)
            self.assertEqual(set(layer.state_dict().keys()), set(ref.state_dict().keys()))

            layer.weight.data.copy_(ref.weight.data)
            if use_bias:
                layer.bias.data.copy_(ref.bias.data)
            else:
                self.assertIsNone(layer.bias)

            torch.testing.assert_close(layer(x), ref(x), rtol=0, atol=0)

    def test_linear_base_falls_back_to_unquantized_when_config_returns_none(self):
        method = _DummyQuantMethod()
        config = _DummyQuantConfig(method, skip_prefix="skip.me")

        quantized = LinearBase(4, 6, quant_config=config, prefix="use.me")
        skipped = LinearBase(4, 6, quant_config=config, prefix="skip.me")

        self.assertIs(quantized.quant_method, method)
        self.assertIsInstance(skipped.quant_method, UnquantizedLinearMethod)
        self.assertEqual(config.seen_prefixes, ["use.me", "skip.me"])
        self.assertEqual(method.created, [(4, 6, None)])
