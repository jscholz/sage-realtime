"""Seeing: one camera frame -> 64 embeddings for the language model.

Three stages, each written to match the original bit for bit:

  ImagePrep   resize the frame to about 448x448 pixels' worth of area with
              sides that are multiples of 14 (bicubic), scale to [-1, 1], and
              lay the 14x14 patches out side by side.
  encoder     SigLIP vision transformer: 27 layers, width 1152, 16 heads,
              patches of 14 pixels, learned position table (70x70) indexed by
              where each patch sits in the frame.
  resampler   one cross-attention layer: 64 learned queries attend over the
              patch features (with a 2-D sine/cosine position code) and are
              projected to the language model's width.

One frame at a time (no padding, no slicing into sub-images): that is how the
conversation loop uses it — the "max_slice_nums = 1" mode of the original.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VisionConfig:
    hidden: int = 1152
    layers: int = 27
    heads: int = 16
    patch: int = 14
    positions_per_side: int = 70          # 980 / 14
    eps: float = 1e-6
    scale_resolution: int = 448
    queries: int = 64
    out_dim: int = 4096
    resampler_heads: int = 32
    max_grid: int = 70

    @classmethod
    def from_checkpoint(cls, config: dict) -> "VisionConfig":
        v = config["vision_config"]
        assert v["hidden_act"] == "gelu_pytorch_tanh" and not config.get("drop_vision_last_layer", False)
        return cls(hidden=v["hidden_size"], layers=v["num_hidden_layers"], heads=v["num_attention_heads"], patch=v["patch_size"],
                   positions_per_side=v["image_size"] // v["patch_size"], eps=v["layer_norm_eps"],
                   scale_resolution=config["slice_config"]["scale_resolution"], queries=config["query_num"],
                   out_dim=config["hidden_size"], resampler_heads=config["hidden_size"] // 128)


class ImagePrep:
    """PIL image -> (pixels [3, 14, 14 * patches] float32, (rows, columns) of patches)."""

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg

    def best_size(self, width: int, height: int) -> tuple[int, int]:
        p, s = self.cfg.patch, self.cfg.scale_resolution
        r = width / height
        height = int(s / math.sqrt(r))
        width = int(height * r)
        return max(round(width / p) * p, p), max(round(height / p) * p, p)

    def __call__(self, image) -> tuple[torch.Tensor, tuple[int, int]]:
        from PIL import Image

        p = self.cfg.patch
        image = image.convert("RGB")
        image = image.resize(self.best_size(*image.size), resample=Image.Resampling.BICUBIC)
        x = np.asarray(image).astype(np.float32) / 255                      # [H, W, 3]
        x = (x - np.array([0.5, 0.5, 0.5], dtype=np.float32)) / np.array([0.5, 0.5, 0.5], dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))    # [3, H, W]
        rows, columns = x.shape[1] // p, x.shape[2] // p
        patches = F.unfold(x, (p, p), stride=(p, p)).reshape(3, p, p, -1)
        return patches.permute(0, 1, 3, 2).reshape(3, p, -1), (rows, columns)


def sincos_2d(dim: int, rows: int, columns: int) -> np.ndarray:
    """2-D sine/cosine position code [rows, columns, dim] (first half of the
    channels encodes the column, second half the row), float32 like the reference."""
    def one(d, pos):
        omega = np.arange(d // 2, dtype=np.float32)
        omega /= d / 2.0
        omega = 1.0 / 10000**omega
        out = np.einsum("hw,d->hwd", pos, omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=-1)

    grid = np.stack(np.meshgrid(np.arange(columns, dtype=np.float32), np.arange(rows, dtype=np.float32)), axis=0)
    return np.concatenate([one(dim // 2, grid[0]), one(dim // 2, grid[1])], axis=-1)


class VisionEncoder:
    def __init__(self, vpm: dict[str, torch.Tensor], resampler: dict[str, torch.Tensor], cfg: VisionConfig):
        """`vpm` / `resampler`: tensors under those checkpoint prefixes, on the GPU."""
        self.cfg = cfg
        self.w, self.r = vpm, resampler
        self.device = vpm["post_layernorm.weight"].device
        self.dtype = vpm["post_layernorm.weight"].dtype
        self.prep = ImagePrep(cfg)
        self.scale = (cfg.hidden // cfg.heads) ** -0.5
        self.pos_2d = torch.from_numpy(sincos_2d(cfg.out_dim, cfg.max_grid, cfg.max_grid)).float().to(self.device)

    def _position_ids(self, rows: int, columns: int) -> torch.Tensor:
        n = self.cfg.positions_per_side
        boundaries = torch.arange(1 / n, 1.0, 1 / n)
        h = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / torch.tensor(rows, dtype=torch.int32)), boundaries, right=True)
        w = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / torch.tensor(columns, dtype=torch.int32)), boundaries, right=True)
        return (h[:, None] * n + w).flatten().to(self.device)

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """pixels [3, 14, 14 * patches] -> patch features [1, patches, hidden]."""
        cfg, w = self.cfg, self.w
        rows, columns = grid
        n = rows * columns
        x = pixels.to(self.device).unsqueeze(0).type(self.dtype)                       # [1, 3, 14, 14 n]
        h = F.conv2d(x, w["embeddings.patch_embedding.weight"], w["embeddings.patch_embedding.bias"], stride=cfg.patch)
        h = h.flatten(2).transpose(1, 2)                                              # [1, n, hidden]
        h = h + w["embeddings.position_embedding.weight"][self._position_ids(rows, columns)].unsqueeze(0)
        head_dim = cfg.hidden // cfg.heads
        for i in range(cfg.layers):
            pre = f"encoder.layers.{i}."
            y = F.layer_norm(h, (cfg.hidden,), w[pre + "layer_norm1.weight"], w[pre + "layer_norm1.bias"], cfg.eps)
            q = F.linear(y, w[pre + "self_attn.q_proj.weight"], w[pre + "self_attn.q_proj.bias"]).view(1, n, cfg.heads, head_dim).transpose(1, 2)
            k = F.linear(y, w[pre + "self_attn.k_proj.weight"], w[pre + "self_attn.k_proj.bias"]).view(1, n, cfg.heads, head_dim).transpose(1, 2)
            v = F.linear(y, w[pre + "self_attn.v_proj.weight"], w[pre + "self_attn.v_proj.bias"]).view(1, n, cfg.heads, head_dim).transpose(1, 2)
            a = torch.matmul(q, k.transpose(2, 3)) * self.scale
            a = F.softmax(a, dim=-1, dtype=torch.float32).to(q.dtype)
            y = torch.matmul(a, v).transpose(1, 2).contiguous().reshape(1, n, cfg.hidden)
            h = h + F.linear(y, w[pre + "self_attn.out_proj.weight"], w[pre + "self_attn.out_proj.bias"])
            y = F.layer_norm(h, (cfg.hidden,), w[pre + "layer_norm2.weight"], w[pre + "layer_norm2.bias"], cfg.eps)
            y = F.gelu(F.linear(y, w[pre + "mlp.fc1.weight"], w[pre + "mlp.fc1.bias"]), approximate="tanh")
            h = h + F.linear(y, w[pre + "mlp.fc2.weight"], w[pre + "mlp.fc2.bias"])
        return F.layer_norm(h, (cfg.hidden,), w["post_layernorm.weight"], w["post_layernorm.bias"], cfg.eps)

    @torch.inference_mode()
    def resample(self, features: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """patch features [1, patches, hidden] -> [queries, language-model width]."""
        cfg, r = self.cfg, self.r
        rows, columns = grid
        n = rows * columns
        pos = self.pos_2d[:rows, :columns, :].reshape(n, -1).to(self.dtype).unsqueeze(1)          # [n, 1, D]
        x = F.linear(features, r["kv_proj.weight"])
        x = F.layer_norm(x, (cfg.out_dim,), r["ln_kv.weight"], r["ln_kv.bias"], cfg.eps).permute(1, 0, 2)   # [n, 1, D]
        q = F.layer_norm(r["query"], (cfg.out_dim,), r["ln_q.weight"], r["ln_q.bias"], cfg.eps)
        padding = torch.zeros((1, n), dtype=torch.bool, device=self.device)
        out = F.multi_head_attention_forward(
            q.unsqueeze(1).repeat(1, 1, 1), x + pos, x, cfg.out_dim, cfg.resampler_heads,
            r["attn.in_proj_weight"], r["attn.in_proj_bias"], None, None, False, 0.0,
            r["attn.out_proj.weight"], r["attn.out_proj.bias"], training=False, key_padding_mask=padding,
            need_weights=True, attn_mask=None, average_attn_weights=True)[0]
        x = F.layer_norm(out.permute(1, 0, 2), (cfg.out_dim,), r["ln_post.weight"], r["ln_post.bias"], cfg.eps)
        return (x @ r["proj"])[0]

    def see(self, image) -> torch.Tensor:
        """PIL image -> [queries, language-model width]."""
        pixels, grid = self.prep(image)
        return self.resample(self.encode(pixels, grid), grid)
