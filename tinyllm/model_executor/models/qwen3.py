"""TinyLLM's Qwen3 decoder and checkpoint loading entry point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import DynamicCache
from transformers.activations import ACT2FN
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from tinyllm.attention.flash_attention4 import (
    FlashAttention4Layout,
    flash_attention4,
    load_flash_attention4,
)
from tinyllm.ops.activation.silu_and_mul import silu_and_mul
from tinyllm.ops.cuda_kernels import load_cuda_kernels
from tinyllm.ops.normalization.rms_norm import fused_add_rms_norm, rms_norm
from tinyllm.ops.position_encoding.rotary import apply_rotary, rotary_cos_sin
from tinyllm.ops.quantization.fp8 import fused_add_rms_norm_quant_fp8, rms_norm_quant_fp8
from tinyllm.model_executor.layers.linear import LinearBase
from tinyllm.quantization.base_config import QuantizationConfig
from tinyllm.model_executor.safetensors_checkpoint import SafetensorsCheckpoint


def _join_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            return fused_add_rms_norm(hidden_states, residual, self.weight, self.eps)
        return rms_norm(hidden_states, self.weight, self.eps)

    def forward_quant_fp8(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if residual is not None:
            return fused_add_rms_norm_quant_fp8(hidden_states, residual, self.weight, self.eps)
        x_fp8, x_scale = rms_norm_quant_fp8(hidden_states, self.weight, self.eps)
        return x_fp8, x_scale, hidden_states


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float, device: torch.device) -> None:
        super().__init__()
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
        self.register_buffer("inv_freq", 1.0 / (theta**exponents), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return rotary_cos_sin(position_ids, self.inv_freq, hidden_states.dtype)


def rotary_embedding(config: Any, device: torch.device) -> nn.Module:
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if rope.get("rope_type", rope.get("type", "default")) == "default":
        theta = rope.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        return RotaryEmbedding(config.head_dim, theta, device)

    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    with torch.device(device):
        return Qwen3RotaryEmbedding(config).to(device)


def prepare_qwen3_qkv(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Qwen3 Q/K normalization and RoPE to the projected heads."""
    hidden_shape = (*query.shape[:2], -1, module.head_dim)
    query = module.q_norm(query.view(hidden_shape)).transpose(1, 2)
    key = module.k_norm(key.view(hidden_shape)).transpose(1, 2)
    value = value.view(hidden_shape).transpose(1, 2)
    query, key = apply_rotary(query, key, *position_embeddings)
    return query, key, value


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        config: Any,
        layer_idx: int,
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = True
        query_size = config.num_attention_heads * self.head_dim
        kv_size = config.num_key_value_heads * self.head_dim
        self.qkv_sizes = (query_size, kv_size, kv_size)
        self.qkv_proj = LinearBase(
            config.hidden_size,
            sum(self.qkv_sizes),
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "qkv_proj"),
        )
        self.o_proj = LinearBase(
            query_size,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "o_proj"),
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        fp8_scale: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if fp8_scale is not None:
            assert out_dtype is not None
            qkv = self.qkv_proj.forward_fp8(hidden_states, fp8_scale, out_dtype)
        else:
            qkv = self.qkv_proj(hidden_states)
        query, key, value = qkv.split(self.qkv_sizes, dim=-1)
        packed = hidden_states.ndim == 2
        if packed:
            query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
        query, key, value = prepare_qwen3_qkv(self, query, key, value, position_embeddings)
        if packed:
            # The paged kernels expect [tokens, heads, dim] for packed input.
            return query[0].transpose(0, 1), key[0].transpose(0, 1), value[0].transpose(0, 1)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: DynamicCache | None,
        is_causal: bool,
        flash_attention4_layout: FlashAttention4Layout | None = None,
    ) -> tuple[torch.Tensor, None]:
        if hidden_states.ndim == 2:
            raise RuntimeError("packed Qwen3 input requires paged attention")

        query, key, value = self.project_qkv(hidden_states, position_embeddings)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx)

        implementation = self.config._attn_implementation
        if implementation == "flash_attention_4":
            output = flash_attention4(
                query, key, value, flash_attention4_layout, scale=self.scaling
            )
        elif implementation == "eager":
            key = key.repeat_interleave(self.num_key_value_groups, dim=1)
            value = value.repeat_interleave(self.num_key_value_groups, dim=1)
            scores = (query @ key.transpose(-1, -2)) * self.scaling
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
            probabilities = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
            output = (probabilities @ value).transpose(1, 2)
        else:
            output, _ = ALL_ATTENTION_FUNCTIONS[implementation](
                self,
                query,
                key,
                value,
                attention_mask,
                dropout=0.0,
                scaling=self.scaling,
                is_causal=is_causal,
            )

        return self.o_proj(output.reshape(*hidden_states.shape[:2], -1)), None


class Qwen3MLP(nn.Module):
    def __init__(
        self,
        config: Any,
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = LinearBase(
            config.hidden_size,
            2 * config.intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "gate_up_proj"),
        )
        self.down_proj = LinearBase(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "down_proj"),
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self._use_silu_and_mul = config.hidden_act == "silu"

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        if self._use_silu_and_mul:
            return self.down_proj(silu_and_mul(gate_up))
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)

    def forward_fp8(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward_fp8(x_fp8, x_scale, out_dtype)
        if self._use_silu_and_mul:
            return self.down_proj(silu_and_mul(gate_up))
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Any,
        layer_idx: int,
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            config,
            layer_idx,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "self_attn"),
        )
        self.mlp = Qwen3MLP(
            config,
            quant_config=quant_config,
            prefix=_join_prefix(prefix, "mlp"),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        **attention_inputs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 2
            and self.self_attn.qkv_proj.supports_prequant_fp8_input
        ):
            out_dtype = hidden_states.dtype
            qkv_fp8, qkv_scale, residual = self.input_layernorm.forward_quant_fp8(
                hidden_states, residual
            )
            attention_output, _ = self.self_attn(
                qkv_fp8,
                fp8_scale=qkv_scale,
                fp8_out_dtype=out_dtype,
                **attention_inputs,
            )
        else:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            attention_output, _ = self.self_attn(hidden_states, **attention_inputs)

        if (
            attention_output.is_cuda
            and attention_output.ndim == 2
            and self.mlp.gate_up_proj.supports_prequant_fp8_input
        ):
            out_dtype = attention_output.dtype
            mlp_fp8, mlp_scale, residual = self.post_attention_layernorm.forward_quant_fp8(
                attention_output, residual
            )
            return self.mlp.forward_fp8(mlp_fp8, mlp_scale, out_dtype), residual

        hidden_states, residual = self.post_attention_layernorm(attention_output, residual)
        return self.mlp(hidden_states), residual


class Qwen3Model(nn.Module):
    def __init__(
        self,
        config: Any,
        device: torch.device,
        *,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(
                config,
                idx,
                quant_config=quant_config,
                prefix=f"model.layers.{idx}",
            )
            for idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = rotary_embedding(config, device)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        **attention_inputs: Any,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        if input_ids.ndim == 1:
            position_embeddings = self.rotary_emb(
                hidden_states.unsqueeze(0), position_ids.unsqueeze(0)
            )
        else:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states,
                residual=residual,
                position_embeddings=position_embeddings,
                **attention_inputs,
            )

        if residual is not None:
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states
        return self.norm(hidden_states)


@dataclass
class Qwen3Output:
    logits: torch.Tensor
    past_key_values: DynamicCache | None


class Qwen3ForCausalLM(nn.Module):
    def __init__(
        self,
        config: Any,
        device: torch.device,
        *,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config, device, quant_config=quant_config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: DynamicCache | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        logits_indices: torch.Tensor | None = None,
    ) -> Qwen3Output | tuple[torch.Tensor, DynamicCache | None]:
        if input_ids.ndim == 1:
            if position_ids is None or position_ids.shape != input_ids.shape:
                raise ValueError("packed input requires one position per token")
            if use_cache or past_key_values is not None or attention_mask is not None:
                raise ValueError(
                    "packed input uses paged KV metadata instead of a dense cache or mask"
                )

            hidden_states = self.model(
                input_ids,
                position_ids,
                attention_mask=None,
                past_key_values=None,
                is_causal=True,
            )
            if logits_indices is not None:
                hidden_states = hidden_states.index_select(0, logits_indices)
            logits = self.lm_head(hidden_states)
            return Qwen3Output(logits, None) if return_dict else (logits, None)

        if logits_indices is not None:
            raise ValueError("flat logits indices require packed input")

        cache = past_key_values
        if use_cache and cache is None:
            cache = DynamicCache()
        past_length = cache.get_seq_length() if cache is not None else 0
        query_length = input_ids.size(1)
        if position_ids is None:
            position_ids = torch.arange(
                past_length,
                past_length + query_length,
                device=input_ids.device,
            ).unsqueeze(0)

        attention_mask, is_causal, flash_layout = self._prepare_dense_attention(
            attention_mask,
            past_length,
            query_length,
            input_ids.device,
        )
        hidden_states = self.model(
            input_ids,
            position_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            is_causal=is_causal,
            flash_attention4_layout=flash_layout,
        )

        logits = self.lm_head(hidden_states)
        output_cache = cache if use_cache else None
        return Qwen3Output(logits, output_cache) if return_dict else (logits, output_cache)

    def _prepare_dense_attention(
        self,
        attention_mask: torch.Tensor | None,
        past_length: int,
        query_length: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, bool, FlashAttention4Layout | None]:
        """Choose the mask and layout expected by the configured dense attention backend."""
        implementation = self.config._attn_implementation
        is_flash = implementation.startswith("flash_attention")
        is_causal = is_flash or (implementation == "sdpa" and past_length == 0 and query_length > 1)
        if attention_mask is not None and attention_mask.all().item():
            attention_mask = None

        flash_layout = None
        if implementation == "flash_attention_4" and attention_mask is not None:
            flash_layout = FlashAttention4Layout.from_mask(attention_mask, query_length)

        if not is_flash and (
            attention_mask is not None
            or implementation == "eager"
            or (past_length and query_length > 1)
        ):
            key_positions = torch.arange(past_length + query_length, device=device)
            allowed = key_positions <= key_positions[past_length:, None]
            allowed = allowed[None, None, :, :]
            if attention_mask is not None:
                allowed = allowed & attention_mask[:, None, None, :].bool()
            attention_mask = allowed
            is_causal = False

        return attention_mask, is_causal, flash_layout


def packed_checkpoint_slices(model: Qwen3ForCausalLM) -> dict[str, tuple[str, slice]]:
    """Map original checkpoint projection names to rows in packed parameters."""
    slices: dict[str, tuple[str, slice]] = {}
    for idx, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        attention_path = f"model.layers.{idx}.self_attn"
        mlp_path = f"model.layers.{idx}.mlp"
        intermediate_size = layer.mlp.down_proj.in_features
        projections = (
            (
                attention_path,
                "qkv_proj",
                ("q_proj", "k_proj", "v_proj"),
                attention.qkv_sizes,
                attention.qkv_proj.bias is not None,
            ),
            (
                mlp_path,
                "gate_up_proj",
                ("gate_proj", "up_proj"),
                (intermediate_size, intermediate_size),
                False,
            ),
        )
        for prefix, target, sources, sizes, has_bias in projections:
            offset = 0
            for source, size in zip(sources, sizes):
                rows = slice(offset, offset + size)
                slices[f"{prefix}.{source}.weight"] = (f"{prefix}.{target}.weight", rows)
                if has_bias:
                    slices[f"{prefix}.{source}.bias"] = (f"{prefix}.{target}.bias", rows)
                offset += size

    return slices


def load_qwen3(
    config: Any,
    checkpoint: SafetensorsCheckpoint,
    device: torch.device,
    dtype: torch.dtype | str,
    attention_backend: str,
    *,
    quant_config: QuantizationConfig | None = None,
) -> Qwen3ForCausalLM:
    _check_attention_backend(attention_backend)
    if device.type == "cuda":
        load_cuda_kernels()
    config._attn_implementation = attention_backend
    # Meta parameters preserve names and shapes without allocating a second copy of the weights.
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config, device, quant_config=quant_config)
    _load_checkpoint_weights(model, checkpoint, device, dtype)
    _process_weights_after_loading(model)
    return model


def _process_weights_after_loading(model: nn.Module) -> None:
    """Invoke post-load weight processing on all LinearBase layers."""
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)


def _check_attention_backend(attention_backend: str) -> None:
    if attention_backend == "flash_attention_4":
        load_flash_attention4()
    elif attention_backend not in ALL_ATTENTION_FUNCTIONS:
        raise ValueError(f"This Transformers version does not provide {attention_backend}")
    elif attention_backend.startswith("flash_attention"):
        from transformers import utils

        version = attention_backend.rsplit("_", 1)[1]
        is_available = getattr(utils, f"is_flash_attn_{version}_available", None)
        if is_available is not None and not is_available():
            raise ImportError(
                f"{attention_backend} is unavailable in this PyTorch/CUDA environment"
            )


def _load_checkpoint_weights(
    model: Qwen3ForCausalLM,
    checkpoint: SafetensorsCheckpoint,
    device: torch.device,
    dtype: torch.dtype | str,
) -> None:
    config = model.config
    expected = model.state_dict()
    packed_slices = packed_checkpoint_slices(model)
    packed_parameters = {target for target, _ in packed_slices.values()}
    missing = (expected.keys() - packed_parameters) | packed_slices.keys()
    weight_dtype = dtype if dtype != "auto" else getattr(config, "dtype", None)
    if weight_dtype is None and dtype == "auto":
        weight_dtype = getattr(config, "torch_dtype", None)

    for name, tensor in checkpoint.tensors():
        if name not in missing:
            raise ValueError(f"Unexpected or duplicate Qwen3 weight: {name}")

        target, rows = packed_slices.get(name, (name, None))
        metadata = expected[target]
        expected_shape = metadata.shape if rows is None else metadata[rows].shape
        if tensor.shape != expected_shape or not tensor.is_floating_point():
            raise ValueError(
                f"Invalid Qwen3 weight {name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
            )
        if weight_dtype is None:
            weight_dtype = tensor.dtype

        parent, _, parameter_name = target.rpartition(".")
        module = model.get_submodule(parent)
        if rows is None:
            parameter = nn.Parameter(
                tensor.to(device=device, dtype=weight_dtype, copy=True), requires_grad=False
            )
            setattr(module, parameter_name, parameter)
        else:
            parameter = getattr(module, parameter_name)
            if parameter.is_meta:
                # Allocate once even if the source projections arrive in different shards.
                parameter = nn.Parameter(
                    torch.empty_like(metadata, device=device, dtype=weight_dtype),
                    requires_grad=False,
                )
                setattr(module, parameter_name, parameter)
            parameter[rows].copy_(tensor)
        missing.remove(name)

    if config.tie_word_embeddings:
        embeddings, head = "model.embed_tokens.weight", "lm_head.weight"
        if embeddings not in missing or head not in missing:
            if embeddings in missing:
                model.model.embed_tokens.weight = model.lm_head.weight
            model.lm_head.weight = model.model.embed_tokens.weight
            missing.difference_update((embeddings, head))

    if missing:
        raise ValueError(f"Missing Qwen3 checkpoint weights: {', '.join(sorted(missing))}")
