"""The language model: a 36-layer decoder-only transformer (Qwen3 layout).

Written from the published architecture, checked call-by-call against the
original runtime. It is fed embeddings, not token ids:
audio, video and text all arrive as vectors of the same width.

Layout, per layer (pre-norm):
    h = h + attention(rmsnorm(h))        grouped-query attention: 32 query heads
                                         share 8 key/value heads; RMSNorm on each
                                         head's query and key; rotary positions
    h = h + mlp(rmsnorm(h))              down(silu(gate(h)) * up(h))
then a final RMSNorm. Logits = lm_head(final hidden).

State is one key/value cache per session, preallocated and filled in place —
no per-call allocation, no tuple-of-tensors bookkeeping.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LLMConfig:
    hidden: int = 4096
    layers: int = 36
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_checkpoint(cls, config: dict) -> "LLMConfig":
        return cls(hidden=config["hidden_size"], layers=config["num_hidden_layers"], heads=config["num_attention_heads"],
                   kv_heads=config["num_key_value_heads"], head_dim=config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
                   eps=config["rms_norm_eps"], rope_theta=float(config["rope_theta"]))


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Normalise in float32 (as the reference does), scale in the working type.
    y = x.to(torch.float32)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


MATRICES = ("q", "k", "v", "o", "gate", "up", "down")


def lin(x: torch.Tensor, w) -> torch.Tensor:
    """x @ W^T for a full-precision matrix, or for an 8-bit one (int8, scale)
    through the fused kernel."""
    if isinstance(w, tuple):
        from .qkernels import qlinear

        return qlinear(x, w[0], w[1])
    return F.linear(x, w)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class KVCache:
    """Keys and values of every layer for one session, in two fixed tensors:
    [layers, kv_heads, capacity, head_dim]. `length` positions are valid."""

    def __init__(self, cfg: LLMConfig, capacity: int, device, dtype):
        shape = (cfg.layers, cfg.kv_heads, capacity, cfg.head_dim)
        with torch.inference_mode():      # everything that touches the cache runs in inference mode
            self.k = torch.empty(shape, device=device, dtype=dtype)
            self.v = torch.empty(shape, device=device, dtype=dtype)
        self.length = 0              # entries held
        self.position = 0            # rotary position the NEXT token gets (== length until something is dropped)
        self.capacity = capacity

    @torch.inference_mode()
    def ensure(self, extra: int) -> None:
        need = self.length + extra
        if need <= self.capacity:
            return
        capacity = max(need, self.capacity * 2)
        for name in ("k", "v"):
            old = getattr(self, name)
            new = torch.empty((*old.shape[:2], capacity, old.shape[3]), device=old.device, dtype=old.dtype)
            new[:, :, : self.length] = old[:, :, : self.length]
            setattr(self, name, new)
        self.capacity = capacity

    @torch.inference_mode()
    def drop(self, start: int, end: int) -> None:
        """Forget entries [start, end) and close the gap. The entries after the
        gap keep the rotary position they were written with."""
        n = end - start
        if n <= 0:
            return
        tail = self.length - end
        # Move the tail down in blocks, front to back, so the temporary copy is
        # one block (tens of MB), not the whole tail (over a GiB on long
        # sessions — which showed up as creeping GPU memory in a 14-minute run).
        block = 512
        for offset in range(0, tail, block):
            size = min(block, tail - offset)
            self.k[:, :, start + offset : start + offset + size] = self.k[:, :, end + offset : end + offset + size].clone()
            self.v[:, :, start + offset : start + offset + size] = self.v[:, :, end + offset : end + offset + size].clone()
        self.length -= n

    def bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class LanguageModel:
    def __init__(self, weights: dict[str, torch.Tensor], cfg: LLMConfig, prequantized: dict | None = None):
        """`weights`: tensors under the checkpoint's `llm.` prefix, on the GPU."""
        self.cfg = cfg
        self.w = weights
        self.device = weights["model.norm.weight"].device
        self.dtype = weights["model.norm.weight"].dtype
        self.embed = weights["model.embed_tokens.weight"]
        self.lm_head = weights["lm_head.weight"]
        # `prequantized[(layer, name)] = (int8, scale)` supplies 8-bit matrices
        # directly, so the full-precision ones never need to be on the GPU.
        pre = prequantized or {}
        names = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                     gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")

        def matrix(i, m):
            return pre[(i, m)] if (i, m) in pre else weights[f"model.layers.{i}.{names[m]}.weight"]

        self.layers = [
            dict(
                q=matrix(i, "q"), k=matrix(i, "k"), v=matrix(i, "v"), o=matrix(i, "o"),
                q_norm=weights[f"model.layers.{i}.self_attn.q_norm.weight"], k_norm=weights[f"model.layers.{i}.self_attn.k_norm.weight"],
                gate=matrix(i, "gate"), up=matrix(i, "up"), down=matrix(i, "down"),
                norm1=weights[f"model.layers.{i}.input_layernorm.weight"], norm2=weights[f"model.layers.{i}.post_attention_layernorm.weight"],
            )
            for i in range(cfg.layers)
        ]
        self.quantized = bool(pre)
        self.final_norm = weights["model.norm.weight"]
        # Rotary frequencies, computed on the CPU and then moved, exactly as the
        # reference does. Computing the power on the GPU differs in the last
        # bit for a few frequencies; after rounding to bfloat16 that flips a
        # single position now and then (found 2026-12-19 at position 459).
        self.inv_freq = (1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.int64).to(torch.float32) / cfg.head_dim))).to(self.device)
        self.groups = cfg.heads // cfg.kv_heads
        self.attention = "expand"                    # "expand" (as the reference: bit-identical) or "gqa"
        self.batch = True                            # forward_many batches (False: one at a time, for comparisons)

    def quantize_8bit(self) -> dict:
        """Replace the big matrices by 8-bit integers (one scale per output
        row), in place, one matrix at a time. Lossy — measured separately.
        Returns a small report. The full-precision tensors are released as
        long as nobody else holds them."""
        from .qkernels import quantize_rows

        before = sum(w[m].numel() * w[m].element_size() for w in self.layers for m in MATRICES if not isinstance(w[m], tuple))
        worst = 0.0
        for i, w in enumerate(self.layers):
            for m in MATRICES:
                if isinstance(w[m], tuple):
                    continue
                full = w[m]
                q, scale = quantize_rows(full)
                if i % 12 == 0 and m == "gate":
                    worst = max(worst, float(((q.float() * scale[:, None]) - full.float()).norm() / full.float().norm()))
                w[m] = (q, scale)
                del full
        self.w = {k: v for k, v in self.w.items() if not any(k.endswith(suffix) for suffix in
                  ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight"))}
        after = sum(w[m][0].numel() + w[m][1].numel() * 4 for w in self.layers for m in MATRICES)
        torch.cuda.empty_cache()
        self.quantized = True
        return dict(matrices=len(self.layers) * len(MATRICES), gib_before=round(before / 2**30, 2), gib_after=round(after / 2**30, 2), sample_weight_error=round(worst, 4))

    def new_cache(self, capacity: int = 4096) -> KVCache:
        return KVCache(self.cfg, capacity, self.device, self.dtype)

    def embed_tokens(self, ids) -> torch.Tensor:
        return self.embed[torch.as_tensor(ids, device=self.device, dtype=torch.long)]

    def _rope(self, start: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(start, start + count, device=self.device).to(torch.float32)
        freqs = (self.inv_freq[None, :, None] @ positions[None, None, :]).transpose(1, 2)[0]
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)      # [count, head_dim]

    @torch.inference_mode()
    def forward(self, embeds: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Append `embeds` [L, hidden] to the session and return the final
        hidden states [L, hidden] (after the last norm)."""
        cfg = self.cfg
        L = embeds.shape[0]
        past = cache.length
        cache.ensure(L)
        cos, sin = self._rope(cache.position, L)
        mask = None
        if L > 1 and past > 0:
            # New position i may see everything cached plus new positions <= i.
            mask = torch.zeros((L, past + L), device=self.device, dtype=self.dtype)
            mask[:, past:] = torch.full((L, L), torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype).triu(1)
        h = embeds.unsqueeze(0)                                              # [1, L, hidden]
        for i, w in enumerate(self.layers):
            x = rmsnorm(h, w["norm1"], cfg.eps)
            q = rmsnorm(lin(x, w["q"]).view(1, L, cfg.heads, cfg.head_dim), w["q_norm"], cfg.eps).transpose(1, 2)
            k = rmsnorm(lin(x, w["k"]).view(1, L, cfg.kv_heads, cfg.head_dim), w["k_norm"], cfg.eps).transpose(1, 2)
            v = lin(x, w["v"]).view(1, L, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            cache.k[i, :, past : past + L] = k[0]
            cache.v[i, :, past : past + L] = v[0]
            keys = cache.k[i, :, : past + L]                                 # [kv_heads, S, head_dim]
            values = cache.v[i, :, : past + L]
            S = past + L
            attn = self._attend(q, keys, values, mask, L)
            attn = attn.transpose(1, 2).reshape(1, L, cfg.heads * cfg.head_dim)
            h = h + lin(attn, w["o"])
            x = rmsnorm(h, w["norm2"], cfg.eps)
            h = h + lin(F.silu(lin(x, w["gate"])) * lin(x, w["up"]), w["down"])
        cache.length = past + L
        cache.position += L
        return rmsnorm(h, self.final_norm, cfg.eps)[0]

    def _attend(self, q, keys, values, mask, L):
        """q [1, heads, L, d]; keys/values [kv_heads, S, d] (this session's cache)."""
        cfg = self.cfg
        S = keys.shape[1]
        if self.attention == "gqa":
            # Grouped heads without copying the cache out to every query head (less memory
            # traffic, no large temporaries); a different kernel, so not bit-identical.
            return F.scaled_dot_product_attention(q, keys.unsqueeze(0), values.unsqueeze(0), attn_mask=mask,
                                                  is_causal=(L > 1 and mask is None), enable_gqa=True)
        keys = keys[:, None].expand(cfg.kv_heads, self.groups, S, cfg.head_dim).reshape(1, cfg.heads, S, cfg.head_dim)
        values = values[:, None].expand(cfg.kv_heads, self.groups, S, cfg.head_dim).reshape(1, cfg.heads, S, cfg.head_dim)
        return F.scaled_dot_product_attention(q.contiguous(), keys.contiguous(), values.contiguous(), attn_mask=mask,
                                              is_causal=(L > 1 and mask is None))

    @torch.inference_mode()
    def forward_many(self, items: list) -> list[torch.Tensor]:
        """Several sessions' new embeddings at once: [(embeds [L_i, hidden], cache_i), ...]
        -> [hidden_i [L_i, hidden]]. The weight multiplications run once over all
        sessions' tokens (one read of the weights); attention runs per session against
        its own cache. One item = exactly forward() (bit-identical)."""
        if len(items) == 1 or not self.batch:
            return [self.forward(*item) for item in items]
        cfg = self.cfg
        lengths, pasts, masks, coss, sins = [], [], [], [], []
        for embeds, cache in items:
            L = embeds.shape[0]
            past = cache.length
            cache.ensure(L)
            cos, sin = self._rope(cache.position, L)
            mask = None
            if L > 1 and past > 0:
                mask = torch.zeros((L, past + L), device=self.device, dtype=self.dtype)
                mask[:, past:] = torch.full((L, L), torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype).triu(1)
            lengths.append(L)
            pasts.append(past)
            masks.append(mask)
            coss.append(cos)
            sins.append(sin)
        T = sum(lengths)
        cos, sin = torch.cat(coss), torch.cat(sins)                          # [T, head_dim], each row its own position
        h = torch.cat([e for e, _ in items]).unsqueeze(0)                    # [1, T, hidden]
        for i, w in enumerate(self.layers):
            x = rmsnorm(h, w["norm1"], cfg.eps)
            q = rmsnorm(lin(x, w["q"]).view(1, T, cfg.heads, cfg.head_dim), w["q_norm"], cfg.eps).transpose(1, 2)
            k = rmsnorm(lin(x, w["k"]).view(1, T, cfg.kv_heads, cfg.head_dim), w["k_norm"], cfg.eps).transpose(1, 2)
            v = lin(x, w["v"]).view(1, T, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            outs, start = [], 0
            for (embeds, cache), L, past, mask in zip(items, lengths, pasts, masks):
                cache.k[i, :, past : past + L] = k[0, :, start : start + L]
                cache.v[i, :, past : past + L] = v[0, :, start : start + L]
                a = self._attend(q[:, :, start : start + L], cache.k[i, :, : past + L], cache.v[i, :, : past + L], mask, L)
                outs.append(a.transpose(1, 2).reshape(1, L, cfg.heads * cfg.head_dim))
                start += L
            h = h + lin(torch.cat(outs, dim=1), w["o"])
            x = rmsnorm(h, w["norm2"], cfg.eps)
            h = h + lin(F.silu(lin(x, w["gate"])) * lin(x, w["up"]), w["down"])
        result, start = [], 0
        for (embeds, cache), L, past in zip(items, lengths, pasts):
            cache.length = past + L
            cache.position += L
            result.append(rmsnorm(h[:, start : start + L], self.final_norm, cfg.eps)[0])
            start += L
        return result

    @torch.inference_mode()
    def rotate_range(self, cache: KVCache, start: int, end: int, delta: int) -> None:
        """Move the rotary position of cached keys [start, end) back by `delta`
        (the position counter is left alone)."""
        if delta == 0 or start >= end:
            return
        angles = torch.cat((self.inv_freq, self.inv_freq)) * float(-delta)
        cos, sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        for layer in range(cache.k.shape[0]):
            k = cache.k[layer, :, start:end]
            cache.k[layer, :, start:end] = k * cos + rotate_half(k) * sin

    @torch.inference_mode()
    def shift_positions(self, cache: KVCache, start: int, delta: int) -> None:
        """Move the rotary position of cached entries [start, length) back by
        `delta`, and the position counter with them. Used after dropping old
        entries so that what remains sits right behind what was kept in front
        of it (rotations compose: turning a key back by delta positions is one
        more rotation by -delta)."""
        if delta == 0 or start >= cache.length:
            cache.position -= delta
            return
        angles = torch.cat((self.inv_freq, self.inv_freq)) * float(-delta)
        cos, sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        for layer in range(cache.k.shape[0]):          # one layer at a time: small temporaries
            k = cache.k[layer, :, start : cache.length]
            cache.k[layer, :, start : cache.length] = k * cos + rotate_half(k) * sin
        cache.position -= delta

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Vocabulary scores for the LAST position of a call: hidden [L, hidden]
        -> [vocab]. Computed over all L positions and then sliced, as the
        reference does — the shape of the multiply changes the rounding."""
        if hidden.dim() == 1:
            hidden = hidden.unsqueeze(0)
        return F.linear(hidden.unsqueeze(0), self.lm_head)[0, -1]
