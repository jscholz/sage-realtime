"""The speech-token model: turns what the language model decided to say into
speech tokens (25 per second of audio), which the token-to-waveform stage then
renders.

A small decoder — 20 layers, width 768, 12 heads — in the plain Llama layout
(pre-norm, rotary positions with base 10000, SiLU gated MLP, no biases). Per
speaking turn it is fed, chunk by chunk:

    [ text-token embedding + normalised projection of the language model's
      hidden state ] per spoken text token, then one <audio bos> embedding,

and then generates speech tokens one at a time, each sampled from the model's
distribution (temperature 0.8, a repetition penalty over the last 16 tokens of
the chunk). Its attention cache lives for one turn.

Written to match the original (MiniCPMTTS.generate_chunk on a transformers
LlamaModel with "eager" attention) bit for bit: same operations, in the same
order, on the same shapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .llm import KVCache, RotaryPositions, rmsnorm, rotate_half


@dataclass(frozen=True)
class SpeechTokenConfig:
    hidden: int = 768
    layers: int = 20
    heads: int = 12
    kv_heads: int = 12
    head_dim: int = 64
    eps: float = 1e-6
    rope_theta: float = 10000.0
    audio_tokens: int = 6562          # the last one is "end of speech"
    audio_bos: int = 151687           # text-vocabulary id of <audio bos>
    attention: str = "eager"          # how the original computes attention here ("eager" | "sdpa")
    penalty_window: int = 16

    @classmethod
    def from_checkpoint(cls, config: dict, attention: str = "eager") -> "SpeechTokenConfig":
        t = config["tts_config"]
        assert t.get("num_vq", 1) == 1 and t.get("backbone_model", "llama") == "llama"
        return cls(hidden=t["hidden_size"], layers=t["num_hidden_layers"], heads=t["num_attention_heads"], kv_heads=t["num_key_value_heads"],
                   head_dim=t["hidden_size"] // t["num_attention_heads"], audio_tokens=t["num_audio_tokens"], audio_bos=t["audio_bos_token_id"], attention=attention)

    @property
    def eos(self) -> int:
        return self.audio_tokens - 1


@dataclass
class ChunkResult:
    tokens: list[int]                 # speech tokens to render (the last sampled one is never part of it)
    sampled_steps: int
    reached_eos: bool
    final_sampled: int
    max_new: int
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def _at_boundary(step: int) -> bool:
    start, stop = SpeechTokenModel.BOUNDARY
    return start <= step < stop


def eos_allowed(p: float, *, t: int, offset: int, closing: bool, end_floor: float, strong: float) -> bool:
    # Keep the original rounded floor check. Only the exception uses full precision.
    if round(p, 3) < end_floor:
        return False
    if closing and _at_boundary(offset + t):
        return strong > 0 and p >= strong
    return True


class SpeechTokenModel(RotaryPositions):
    BOUNDARY = (25, 28)        # samples of a chunk at which "end" is a habit, not a statement (see generate)

    def __init__(self, weights: dict[str, torch.Tensor], cfg: SpeechTokenConfig):
        """`weights`: tensors under the checkpoint's `tts.` prefix, on the GPU."""
        self.cfg = cfg
        self.device = weights["model.norm.weight"].device
        self.dtype = weights["model.norm.weight"].dtype
        self.emb_text = weights["emb_text.weight"]
        self.emb_code = weights["emb_code.0.weight"]
        self.batch = True                            # forward_many batches (False: one at a time, for comparisons)
        self.batch_single_tokens = True              # ... including one-token decoding steps (False: those run on their own)
        # The output matrix is stored as direction (v) and length (g) per row.
        self.head = torch._weight_norm(weights["head_code.0.parametrizations.weight.original1"],
                                       weights["head_code.0.parametrizations.weight.original0"], 0)
        self.proj = [weights[f"projector_semantic.{n}"] for n in ("linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias")]
        self.layers = [
            dict(
                q=weights[f"model.layers.{i}.self_attn.q_proj.weight"], k=weights[f"model.layers.{i}.self_attn.k_proj.weight"],
                v=weights[f"model.layers.{i}.self_attn.v_proj.weight"], o=weights[f"model.layers.{i}.self_attn.o_proj.weight"],
                gate=weights[f"model.layers.{i}.mlp.gate_proj.weight"], up=weights[f"model.layers.{i}.mlp.up_proj.weight"],
                down=weights[f"model.layers.{i}.mlp.down_proj.weight"],
                norm1=weights[f"model.layers.{i}.input_layernorm.weight"], norm2=weights[f"model.layers.{i}.post_attention_layernorm.weight"],
            )
            for i in range(cfg.layers)
        ]
        self.final_norm = weights["model.norm.weight"]
        # Computed on the CPU and moved, as the reference does (last-bit differences otherwise).
        self.inv_freq = (1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.int64).to(torch.float32) / cfg.head_dim))).to(self.device)
        self.scaling = cfg.head_dim ** -0.5

    # ---- state ------------------------------------------------------------
    def new_cache(self, capacity: int = 512) -> KVCache:
        return KVCache(self.cfg, capacity, self.device, self.dtype)

    # ---- conditioning -----------------------------------------------------
    @torch.inference_mode()
    def condition(self, token_ids: list[int], hiddens: list[torch.Tensor]) -> torch.Tensor:
        """Text tokens the language model just spoke, with its hidden state for
        each -> [n + 1, hidden]: one row per token, then <audio bos>."""
        bos = self.emb_text[torch.tensor([self.cfg.audio_bos], device=self.device, dtype=torch.long)]
        if not token_ids:
            return bos
        text = self.emb_text[torch.tensor(token_ids, device=self.device, dtype=torch.long)]
        w1, b1, w2, b2 = self.proj
        h = torch.cat([x.reshape(-1, w1.shape[1]) for x in hiddens], dim=0)          # [n, language-model width]
        h = F.linear(F.relu(F.linear(h, w1, b1)), w2, b2)
        h = F.normalize(h, p=2, dim=-1)
        return torch.cat([text + h, bos], dim=0)

    # ---- the network ------------------------------------------------------
    def _rope(self, start: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(start, start + count, device=self.device).to(torch.float32)
        freqs = (self.inv_freq[None, :, None] @ positions[None, None, :]).transpose(1, 2)[0]
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    @torch.inference_mode()
    def forward(self, embeds: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Append `embeds` [L, hidden] to the turn; return final hidden states [L, hidden]."""
        cfg = self.cfg
        L, past = embeds.shape[0], cache.length
        S = past + L
        cache.ensure(L)
        cos, sin = self._rope(cache.position, L)
        mask = None
        if cfg.attention == "eager" or (L > 1 and past > 0):
            mask = torch.zeros((L, S), device=self.device, dtype=self.dtype)
            if L > 1:
                mask[:, past:] = torch.full((L, L), torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype).triu(1)
        h = embeds.unsqueeze(0)
        for i, w in enumerate(self.layers):
            x = rmsnorm(h, w["norm1"], cfg.eps)
            q = F.linear(x, w["q"]).view(1, L, cfg.heads, cfg.head_dim).transpose(1, 2)
            k = F.linear(x, w["k"]).view(1, L, cfg.heads, cfg.head_dim).transpose(1, 2)
            v = F.linear(x, w["v"]).view(1, L, cfg.heads, cfg.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            cache.k[i, :, past:S] = k[0]
            cache.v[i, :, past:S] = v[0]
            keys = cache.k[i, :, :S].unsqueeze(0)
            values = cache.v[i, :, :S].unsqueeze(0)
            if cfg.attention == "eager":
                weights = torch.matmul(q, keys.transpose(2, 3)) * self.scaling
                weights = weights + mask
                weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
                attn = torch.matmul(weights, values)
            else:
                attn = F.scaled_dot_product_attention(q.contiguous(), keys.contiguous(), values.contiguous(), attn_mask=mask,
                                                      is_causal=(L > 1 and mask is None))
            attn = attn.transpose(1, 2).reshape(1, L, cfg.heads * cfg.head_dim)
            h = h + F.linear(attn, w["o"])
            x = rmsnorm(h, w["norm2"], cfg.eps)
            h = h + F.linear(F.silu(F.linear(x, w["gate"])) * F.linear(x, w["up"]), w["down"])
        cache.length = S
        cache.position += L
        return rmsnorm(h, self.final_norm, cfg.eps)[0]

    @torch.inference_mode()
    def forward_many(self, items: list) -> list[torch.Tensor]:
        """Several sessions at once (as LanguageModel.forward_many): weights once,
        attention per session. One item = forward() exactly."""
        if len(items) == 1 or not self.batch:
            return [self.forward(*item) for item in items]
        if not self.batch_single_tokens and any(e.shape[0] == 1 for e, _ in items):
            # one-token (decoding) steps on their own: exactly as without batching
            singles = {i for i, (e, _) in enumerate(items) if e.shape[0] == 1}
            rest = [it for i, it in enumerate(items) if i not in singles]
            batched = iter(self.forward_many(rest) if rest else [])
            return [self.forward(*it) if i in singles else next(batched) for i, it in enumerate(items)]
        cfg = self.cfg
        segs = []
        for embeds, cache in items:
            L, past = embeds.shape[0], cache.length
            S = past + L
            cache.ensure(L)
            cos, sin = self._rope(cache.position, L)
            mask = None
            if cfg.attention == "eager" or (L > 1 and past > 0):
                mask = torch.zeros((L, S), device=self.device, dtype=self.dtype)
                if L > 1:
                    mask[:, past:] = torch.full((L, L), torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype).triu(1)
            segs.append((L, past, S, mask, cos, sin))
        T = sum(sg[0] for sg in segs)
        cos = torch.cat([sg[4] for sg in segs])
        sin = torch.cat([sg[5] for sg in segs])
        h = torch.cat([e for e, _ in items]).unsqueeze(0)
        for i, w in enumerate(self.layers):
            x = rmsnorm(h, w["norm1"], cfg.eps)
            q = F.linear(x, w["q"]).view(1, T, cfg.heads, cfg.head_dim).transpose(1, 2)
            k = F.linear(x, w["k"]).view(1, T, cfg.heads, cfg.head_dim).transpose(1, 2)
            v = F.linear(x, w["v"]).view(1, T, cfg.heads, cfg.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            outs, start = [], 0
            for (embeds, cache), (L, past, S, mask, _, _) in zip(items, segs):
                cache.k[i, :, past:S] = k[0, :, start : start + L]
                cache.v[i, :, past:S] = v[0, :, start : start + L]
                qs = q[:, :, start : start + L]
                keys = cache.k[i, :, :S].unsqueeze(0)
                values = cache.v[i, :, :S].unsqueeze(0)
                if cfg.attention == "eager":
                    weights = torch.matmul(qs, keys.transpose(2, 3)) * self.scaling
                    weights = weights + mask
                    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(qs.dtype)
                    attn = torch.matmul(weights, values)
                else:
                    attn = F.scaled_dot_product_attention(qs.contiguous(), keys.contiguous(), values.contiguous(), attn_mask=mask,
                                                          is_causal=(L > 1 and mask is None))
                outs.append(attn.transpose(1, 2).reshape(1, L, cfg.heads * cfg.head_dim))
                start += L
            h = h + F.linear(torch.cat(outs, dim=1), w["o"])
            x = rmsnorm(h, w["norm2"], cfg.eps)
            h = h + F.linear(F.silu(F.linear(x, w["gate"])) * F.linear(x, w["up"]), w["down"])
        result, start = [], 0
        for (embeds, cache), (L, past, S, _, _, _) in zip(items, segs):
            cache.length = S
            cache.position += L
            result.append(rmsnorm(h[:, start : start + L], self.final_norm, cfg.eps)[0])
            start += L
        return result

    @torch.inference_mode()
    def scores(self, hidden: torch.Tensor, previous: torch.Tensor, *, forbid_eos: bool, temperature: float, repetition_penalty: float) -> torch.Tensor:
        """Probabilities of the next speech token: hidden [L, hidden] of the
        last call, `previous` = speech tokens of this chunk so far [n] (long)."""
        cfg = self.cfg
        logits = F.linear(hidden.unsqueeze(0), self.head)[:, -1].float()            # all positions, then the last (as the reference)
        logits = logits / torch.tensor([[temperature]], dtype=torch.float, device=self.device)
        if previous.numel() and repetition_penalty != 1:
            recent = previous[-cfg.penalty_window:].unsqueeze(0)
            freq = F.one_hot(recent, cfg.audio_tokens).sum(1)
            alpha = torch.pow(repetition_penalty, freq)
            logits = torch.where(logits < 0, logits.multiply(alpha), logits.divide(alpha))
        if forbid_eos:
            logits[:, cfg.eos] = -torch.inf
        return F.softmax(logits, dim=-1)

    def generate(self, *args, **kwargs) -> "ChunkResult":
        """One chunk, run directly (see generate_g)."""
        from .thinker import drive

        with torch.inference_mode():
            return drive(self.generate_g(*args, **kwargs))

    def generate_g(self, condition: torch.Tensor | None, cache: KVCache, *, max_new: int, min_new: int, temperature: float = 0.8,
                   repetition_penalty: float = 1.05, end_floor: float = 0.0, closing: bool = False, carry: list[int] | None = None,
                   offset: int = 0, allow_strong_boundary_eos: float = 0.0, on_step=None, generator: torch.Generator | None = None):
        """One chunk: feed the condition, then sample speech tokens until "end
        of speech" or `max_new` samples. As in the reference, the LAST sampled
        token is never returned (nor fed): an end marker is dropped, and an
        ordinary token at the budget limit is simply discarded.

        end_floor: "end" is only accepted when the model gives it at least
        this probability. 0 reproduces the original exactly.

        closing=True is OUR handling of a reply's last chunk. Measured: this
        model rates "end" highly right at the one-second boundary of a chunk
        (samples 26-28) whether or not the words are finished, and then again
        — reliably — when the last word is done. Stopping at the first cuts
        replies short. So in a closing chunk "end" is refused in that boundary
        window unless it reaches a positive allow_strong_boundary_eos threshold.
        No token is discarded at the budget limit, and the chunk can
        be carried on in a later call: pass condition=None, the tokens made so
        far as `carry` and their number as `offset`."""
        cfg = self.cfg
        new = torch.zeros(max_new, dtype=torch.long, device=self.device)
        history = torch.tensor(carry or [], dtype=torch.long, device=self.device)
        ended = False
        t = 0
        end_p = []                                   # the model's probability of "end of speech" at each step
        boundary_p = []
        boundary_eos_allowed = 0
        for t in range(max_new):
            if t == 0:
                inputs = condition if condition is not None else self.emb_code[history[-1:]]
            else:
                inputs = self.emb_code[new[t - 1 : t]]
            hidden = yield (self, inputs, cache)              # = self.forward(inputs, cache); batchable across sessions
            previous = torch.cat((history, new[:t])) if len(history) else new[:t]
            probs = self.scores(hidden, previous, forbid_eos=t < min_new, temperature=temperature, repetition_penalty=repetition_penalty)
            p = float(probs[0, cfg.eos])
            end_p.append(round(p, 3))
            allowed = eos_allowed(p, t=t, offset=offset, closing=closing, end_floor=end_floor, strong=allow_strong_boundary_eos)
            if closing and _at_boundary(offset + t):
                boundary_p.append(end_p[-1])
                boundary_eos_allowed += int(allowed)
            if not allowed:
                probs = probs.clone()
                probs[0, cfg.eos] = 0.0
            choice = torch.multinomial(probs, num_samples=1, generator=generator)
            if on_step is not None:
                on_step(t, inputs, hidden, probs, choice)
            new[t] = choice.view(())
            if int(new[t]) == cfg.eos:
                ended = True
                break
        tokens = new[: t if (ended or not closing) else t + 1].tolist()
        return ChunkResult(tokens=tokens, sampled_steps=t + 1, reached_eos=ended, final_sampled=int(new[t]), max_new=max_new,
                           extra=dict(min_new=min_new, closing=closing, offset=offset, end_probability_last=end_p[-1] if end_p else None,
                                      boundary_eos_allowed=boundary_eos_allowed, boundary_p=boundary_p,
                                      end_probability_max=max(end_p, default=None), steps_end_likely=sum(1 for x in end_p if x >= 0.15)))
