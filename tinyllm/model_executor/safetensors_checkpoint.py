"""Read local or Hugging Face Safetensors checkpoints into engine models."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
from safetensors import safe_open
from transformers.utils.hub import cached_file


@dataclass(frozen=True)
class SafetensorsCheckpoint:
    """Resolve a single checkpoint file or the shards named by its index."""

    model_name_or_path: str
    revision: str | None
    weight_map: dict[str, str] | None
    single_file: str | None = None

    @classmethod
    def find(cls, model_name_or_path: str, revision: str | None) -> SafetensorsCheckpoint | None:
        single_file = cached_file(
            model_name_or_path,
            "model.safetensors",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if single_file is not None:
            return cls(model_name_or_path, revision, None, single_file)

        index_file = cached_file(
            model_name_or_path,
            "model.safetensors.index.json",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if index_file is None:
            return None

        with Path(index_file).open(encoding="utf-8") as index:
            index_data = json.load(index)
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if (
            not isinstance(weight_map, dict)
            or not weight_map
            or not all(
                isinstance(name, str)
                and isinstance(shard, str)
                and PurePosixPath(shard).name == shard
                and shard.endswith(".safetensors")
                for name, shard in weight_map.items()
            )
        ):
            raise ValueError(f"Invalid Safetensors weight map in {index_file}")

        return cls(model_name_or_path, revision, weight_map)

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream tensors from each shard after validating its indexed keys."""
        if self.single_file is not None:
            yield from _read_tensors(self.single_file)
            return

        assert self.weight_map is not None
        parameters_by_shard: dict[str, set[str]] = {}
        for name, filename in self.weight_map.items():
            parameters_by_shard.setdefault(filename, set()).add(name)

        for filename, expected in parameters_by_shard.items():
            path = cached_file(self.model_name_or_path, filename, revision=self.revision)
            yield from _read_tensors(path, expected_names=expected, shard_name=filename)


def _read_tensors(
    path: str,
    *,
    expected_names: set[str] | None = None,
    shard_name: str | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    with safe_open(path, framework="pt", device="cpu") as shard:
        names = shard.keys()
        if expected_names is not None:
            if set(names) != expected_names:
                raise ValueError(f"Safetensors shard does not match its index: {shard_name}")
            names = sorted(names)
        for name in names:
            yield name, shard.get_tensor(name)
