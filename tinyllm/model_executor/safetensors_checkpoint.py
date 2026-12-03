"""Read local or Hugging Face Safetensors checkpoints into engine models."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

import torch
from safetensors import safe_open
from transformers.utils.hub import cached_file


@dataclass(frozen=True)
class SafetensorsCheckpoint:
    model_name_or_path: str
    revision: str | None
    weight_map: dict[str, str] | None
    single_file: str | None = None

    @classmethod
    def find(cls, model_name_or_path: str, revision: str | None) -> SafetensorsCheckpoint | None:
        single_file = cached_file(
            model_name_or_path, "model.safetensors", revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if single_file is not None:
            return cls(model_name_or_path, revision, None, single_file)
        index_file = cached_file(
            model_name_or_path, "model.safetensors.index.json", revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if index_file is None:
            return None
        with open(index_file, encoding="utf-8") as index:
            weight_map = json.load(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or not all(
            isinstance(name, str) and isinstance(shard, str)
            and PurePosixPath(shard).name == shard and shard.endswith(".safetensors")
            for name, shard in weight_map.items()
        ):
            raise ValueError(f"Invalid Safetensors weight map in {index_file}")
        return cls(model_name_or_path, revision, weight_map)

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        if self.single_file is not None:
            with safe_open(self.single_file, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    yield name, shard.get_tensor(name)
            return

        assert self.weight_map is not None
        parameters_by_shard: dict[str, set[str]] = {}
        for name, filename in self.weight_map.items():
            parameters_by_shard.setdefault(filename, set()).add(name)
        for filename, expected in parameters_by_shard.items():
            path = cached_file(self.model_name_or_path, filename, revision=self.revision)
            with safe_open(path, framework="pt", device="cpu") as shard:
                names = set(shard.keys())
                if names != expected:
                    raise ValueError(f"Safetensors shard does not match its index: {filename}")
                for name in sorted(names):
                    yield name, shard.get_tensor(name)
