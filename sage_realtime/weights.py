"""Loading weights. Safetensors only — a format that holds numbers and
nothing else. No pickle, no code from the model download is ever imported."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    """A sharded safetensors checkpoint (model.safetensors.index.json + shards)."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.weight_map: dict[str, str] = json.loads((self.directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.config: dict = json.loads((self.directory / "config.json").read_text())

    def keys(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self.weight_map if k.startswith(prefix))

    def load(self, prefix: str, device: str | torch.device = "cuda", dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """All tensors under `prefix`, with the prefix removed from the names.
        Tensors keep the type they were stored in unless `dtype` is given."""
        by_shard: dict[str, list[str]] = {}
        for key in self.keys(prefix):
            by_shard.setdefault(self.weight_map[key], []).append(key)
        out: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(self.directory / shard), framework="pt", device=str(device)) as handle:
                for key in keys:
                    tensor = handle.get_tensor(key)
                    if dtype is not None and tensor.is_floating_point():
                        tensor = tensor.to(dtype)
                    out[key[len(prefix):]] = tensor
        return out
