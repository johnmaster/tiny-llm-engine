"""Unit tests for quantization base contracts and LinearBase."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase, skipUnless

from tinyllm.__main__ import _build_parser
from tinyllm.kv_cache import cuda_vmm
from tinyllm.model_executor.torch_backend.backend import _validate_backend_options
from tinyllm.quantization import (
    Fp8Config,
    Fp8LinearMethod,
    QuantizationConfig,
    QuantizeMethodBase,
    resolve_quantization_config,
)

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


class Fp8ConfigAndRegistryTest(TestCase):
    def test_fp8_config_defaults_and_ignored_layers(self):
        config = Fp8Config(ignored_layers=("model.layers.0.mlp.down_proj",))
        self.assertEqual(config.get_name(), "fp8")
        self.assertFalse(config.is_checkpoint_fp8_serialized)
        self.assertEqual(config.weight_quant_scheme, "per_channel")

        method = config.get_quant_method(object(), "model.layers.0.self_attn.qkv_proj")
        self.assertIsInstance(method, Fp8LinearMethod)
        self.assertIs(method.quant_config, config)
        self.assertTrue(method.supports_prequant_fp8_input)
        self.assertIsNone(config.get_quant_method(object(), "model.layers.0.mlp.down_proj"))

        per_tensor_method = Fp8Config(weight_quant_scheme="per_tensor").get_quant_method(
            object(), "model.layers.0.self_attn.qkv_proj"
        )
        self.assertFalse(per_tensor_method.supports_prequant_fp8_input)

    def test_fp8_config_rejects_unknown_weight_quant_scheme(self):
        with self.assertRaisesRegex(ValueError, "weight_quant_scheme"):
            Fp8Config(weight_quant_scheme="block_128")

    def test_resolve_quantization_config(self):
        self.assertIsNone(resolve_quantization_config(None))

        resolved = resolve_quantization_config("fp8")
        self.assertIsInstance(resolved, Fp8Config)
        self.assertFalse(resolved.is_checkpoint_fp8_serialized)

        with self.assertRaisesRegex(ValueError, "Unsupported quantization method"):
            resolve_quantization_config("int4")

        prequant_model_config = SimpleNamespace(quantization_config={"quant_method": "fp8"})
        with self.assertRaisesRegex(ValueError, "Pre-quantized checkpoints"):
            resolve_quantization_config("fp8", prequant_model_config)

    def test_cli_parser_and_backend_validation_for_quantization(self):
        parser = _build_parser()
        default_args = parser.parse_args(["--model", "/tmp/qwen3"])
        self.assertIsNone(default_args.quantization)

        fp8_args = parser.parse_args(
            ["--model", "/tmp/qwen3", "--quantization", "fp8", "--kv-cache-dtype", "fp8"]
        )
        self.assertEqual(fp8_args.quantization, "fp8")
        self.assertEqual(fp8_args.kv_cache_dtype, "fp8")
        self.assertEqual(default_args.kv_cache_dtype, "auto")
        self.assertEqual(
            cuda_vmm._DLPACK_DTYPES["torch.float8_e4m3fn"],
            (cuda_vmm._DL_DATA_TYPE_UINT, 8, True),
        )

        fake_torch = SimpleNamespace(
            float16="fp16",
            bfloat16="bf16",
            float32="fp32",
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        dtype = _validate_backend_options(
            fake_torch,
            dtype="auto",
            device="cpu",
            attention_backend="sdpa",
            quantization="fp8",
            max_num_seqs=2,
            max_model_len=16,
            max_num_batched_tokens=16,
            kv_block_size=4,
            paged_prefill_block_m=16,
            paged_prefill_block_n=64,
            gpu_memory_utilization=0.85,
        )
        self.assertEqual(dtype, "auto")

        with self.assertRaisesRegex(ValueError, "quantization must be one of"):
            _validate_backend_options(
                fake_torch,
                dtype="auto",
                device="cpu",
                attention_backend="sdpa",
                quantization="awq",
                max_num_seqs=2,
                max_model_len=16,
                max_num_batched_tokens=16,
                kv_block_size=4,
                paged_prefill_block_m=16,
                paged_prefill_block_n=64,
                gpu_memory_utilization=0.85,
            )

        with self.assertRaisesRegex(ValueError, "FP8 quantization requires"):
            _validate_backend_options(
                fake_torch,
                dtype="float32",
                device="cpu",
                attention_backend="sdpa",
                quantization="fp8",
                max_num_seqs=2,
                max_model_len=16,
                max_num_batched_tokens=16,
                kv_block_size=4,
                paged_prefill_block_m=16,
                paged_prefill_block_n=64,
                gpu_memory_utilization=0.85,
            )

        with self.assertRaisesRegex(ValueError, "kv_cache_dtype must be one of"):
            _validate_backend_options(
                fake_torch,
                dtype="auto",
                device="cpu",
                attention_backend="sdpa",
                quantization=None,
                kv_cache_dtype="int8",
                max_num_seqs=2,
                max_model_len=16,
                max_num_batched_tokens=16,
                kv_block_size=4,
                paged_prefill_block_m=16,
                paged_prefill_block_n=64,
                gpu_memory_utilization=0.85,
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

    def test_fp8_linear_method_online_weight_quantization_per_channel_and_per_tensor(self):
        torch.manual_seed(7)
        source_weight = torch.randn(16, 32, dtype=torch.bfloat16)
        # Include an all-zero channel to verify scale clamping avoids NaN.
        source_weight[3].zero_()

        for scheme, expected_scale_shape in (("per_channel", (1, 16)), ("per_tensor", (1,))):
            config = Fp8Config(weight_quant_scheme=scheme)
            layer = LinearBase(32, 16, quant_config=config, prefix="model.layers.0.self_attn.o_proj")
            self.assertIsInstance(layer.quant_method, Fp8LinearMethod)

            layer.weight = nn.Parameter(source_weight.clone(), requires_grad=False)
            layer.quant_method.process_weights_after_loading(layer)

            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(layer.weight.shape), (32, 16))
            self.assertEqual(layer.weight.stride(), (1, 32))
            self.assertTrue(layer.weight.t().is_contiguous())

            self.assertEqual(layer.weight_scale.dtype, torch.float32)
            self.assertEqual(tuple(layer.weight_scale.shape), expected_scale_shape)
            self.assertFalse(torch.isnan(layer.weight.float()).any())

            reconstructed = (layer.weight.float() * layer.weight_scale).t()
            cosine = torch.nn.functional.cosine_similarity(
                reconstructed.flatten(), source_weight.float().flatten(), dim=0
            )
            self.assertGreater(float(cosine), 0.995)

    def test_fp8_serialized_checkpoint_mode_raises_not_implemented(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=True)
        with self.assertRaises(NotImplementedError):
            LinearBase(16, 16, quant_config=config, prefix="model.layers.0.self_attn.o_proj")
