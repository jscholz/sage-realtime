"""Speech tokens -> sound, our own implementation (replaces stepaudio2's Token2wav).

Two models, both read from plain safetensors files (models/sage-converted/):

  Flow     speech tokens (25 per second) -> mel spectrogram (50 frames per
           second, 80 bands) in the voice of a reference clip. A conformer
           encoder with relative positions upsamples the tokens; a diffusion
           transformer (DiT, 16 blocks) turns noise into the mel in 10 Euler
           steps with classifier-free guidance. Streams: every call keeps
           caches for the encoder and for each of the 10 solver steps.
  Vocoder  mel -> 24 kHz samples (HiFT: an f0 predictor drives a harmonic
           source; upsampling convolutions + inverse STFT).

`Voice` = what a reference clip contributes (speech tokens of the clip, a
speaker embedding, the clip's mel). Making one needs the original speech
tokenizer and speaker model, so it is done ONCE, offline, by
tools/make_voice_pack.py; the service only loads the resulting file.

Everything here mirrors the original computation operation by operation, in
the same order and data types, so that the output is bit-identical given the
same starting noise and random numbers (tests/verify_sound.py). Some of the
original's choices look odd and are kept on purpose (marked ORIGINAL).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

SILENCE_TOKEN = 4218
RATE = 24000
STEPS = 10
CFG_RATE = 0.7


def _as_parameters(w: dict, device) -> dict:
    """Weights on the device, marked as requiring gradients like nn.Parameter.
    TRAP (found 20 Dec): for a non-contiguous 3-D input, F.linear takes a
    different (and differently rounding) path when the weight requires grad —
    even under inference_mode. The original's weights are Parameters, so ours
    must look the same for bit-identical output."""
    return {k: v.to(device).requires_grad_(v.is_floating_point()) for k, v in w.items()}


def _linear(x, w, p):
    return F.linear(x, w[p + ".weight"], w.get(p + ".bias"))


def _layer_norm(x, w, p, eps):
    return F.layer_norm(x, (x.shape[-1],), w[p + ".weight"], w[p + ".bias"], eps)


# ---------------------------------------------------------------------------
# Flow: encoder
# ---------------------------------------------------------------------------
class _RelPositions:
    """ESPnet relative positional encoding (max 5000 positions, float32)."""

    def __init__(self, d_model: int, device, max_len: int = 5000):
        pos = torch.zeros(max_len, d_model)
        neg = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
        pos[:, 0::2] = torch.sin(position * div)
        pos[:, 1::2] = torch.cos(position * div)
        neg[:, 0::2] = torch.sin(-1 * position * div)
        neg[:, 1::2] = torch.cos(-1 * position * div)
        pos = torch.flip(pos, [0]).unsqueeze(0)
        neg = neg[1:].unsqueeze(0)
        self.pe = torch.cat([pos, neg], dim=1).to(device=device, dtype=torch.float32)
        self.xscale = math.sqrt(d_model)

    def window(self, size: int) -> torch.Tensor:
        c = self.pe.size(1) // 2
        return self.pe[:, c - size + 1 : c + size]


def _rel_shift(x: torch.Tensor) -> torch.Tensor:
    zero_pad = torch.zeros((x.size()[0], x.size()[1], x.size()[2], 1), device=x.device, dtype=x.dtype)
    x_padded = torch.cat([zero_pad, x], dim=-1)
    x_padded = x_padded.view(x.size()[0], x.size()[1], x.size(3) + 1, x.size(2))
    return x_padded[:, :, 1:].view_as(x)[:, :, :, : x.size(-1) // 2 + 1]


def _rel_attention(x, w, p, pos_emb, cache, heads):
    """Relative-position multi-head self-attention with a key/value cache
    (cache: [b, heads, t, 2*d_k], keys then values; new entries appended)."""
    b = x.size(0)
    d_k = x.shape[-1] // heads
    q = _linear(x, w, p + ".linear_q").view(b, -1, heads, d_k).transpose(1, 2)
    k = _linear(x, w, p + ".linear_k").view(b, -1, heads, d_k).transpose(1, 2)
    v = _linear(x, w, p + ".linear_v").view(b, -1, heads, d_k).transpose(1, 2)
    q = q.transpose(1, 2)
    if cache is not None and cache.size(0) > 0:
        key_cache, value_cache = torch.split(cache, cache.size(-1) // 2, dim=-1)
        k = torch.cat([key_cache, k], dim=2)
        v = torch.cat([value_cache, v], dim=2)
    new_cache = torch.cat((k, v), dim=-1)
    pp = F.linear(pos_emb, w[p + ".linear_pos.weight"]).view(pos_emb.size(0), -1, heads, d_k).transpose(1, 2)
    q_u = (q + w[p + ".pos_bias_u"]).transpose(1, 2)
    q_v = (q + w[p + ".pos_bias_v"]).transpose(1, 2)
    ac = torch.matmul(q_u, k.transpose(-2, -1))
    bd = torch.matmul(q_v, pp.transpose(-2, -1))
    if ac.shape != bd.shape:
        bd = _rel_shift(bd)
    scores = (ac + bd) / math.sqrt(d_k)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    out = out.transpose(1, 2).contiguous().view(b, -1, heads * d_k)
    return _linear(out, w, p + ".linear_out"), new_cache


def _conformer_layer(x, w, p, pos_emb, cache, heads):
    residual = x
    x = _layer_norm(x, w, p + ".norm_mha", 1e-12)
    att, new_cache = _rel_attention(x, w, p + ".self_attn", pos_emb, cache, heads)
    x = residual + att
    residual = x
    x = _layer_norm(x, w, p + ".norm_ff", 1e-12)
    ff = _linear(F.silu(_linear(x, w, p + ".feed_forward.w_1")), w, p + ".feed_forward.w_2")
    return residual + 1.0 * ff, new_cache


class _Encoder:
    """UpsampleConformerEncoderV2, streaming path (forward_chunk)."""

    def __init__(self, w: dict, device, heads: int = 8, blocks: int = 6, up_blocks: int = 4, lookahead: int = 3, stride: int = 2):
        self.w, self.heads, self.blocks, self.up_blocks = w, heads, blocks, up_blocks
        self.lookahead, self.stride = lookahead, stride
        self.pos = _RelPositions(w["encoder.embed.out.0.weight"].shape[0], device)

    def _embed(self, x, p):
        x = _linear(x, self.w, p + ".out.0")
        x = _layer_norm(x, self.w, p + ".out.1", 1e-5)
        return x * self.pos.xscale

    def forward_chunk(self, xs, last_chunk: bool, cnn_cache, att_cache):
        w = self.w
        offset1 = att_cache.shape[3] // 2 if att_cache is not None else 0
        att_cache1 = att_cache[: self.blocks, :, :, :offset1] if att_cache is not None else [None] * self.blocks
        att_cache2 = att_cache[self.blocks :] if att_cache is not None else [None] * self.up_blocks
        cnn_cache1 = cnn_cache[:, :, :2] if cnn_cache is not None else None
        cnn_cache2 = cnn_cache[:, :, 2:] if cnn_cache is not None else None

        xs = self._embed(xs, "encoder.embed")
        if last_chunk:
            xs = F.pad(xs, (0, 0, 0, self.lookahead))
        # pre-lookahead layer
        out = xs.transpose(1, 2).contiguous()
        out = F.leaky_relu(F.conv1d(out, w["encoder.pre_lookahead_layer.conv1.weight"], w["encoder.pre_lookahead_layer.conv1.bias"]))
        if cnn_cache1 is None:
            cnn_cache1 = out.new_zeros(out.shape[0], out.shape[1], 2)
        new_cnn_cache1 = out[..., -2:]
        out = torch.cat([cnn_cache1, out], dim=2)
        out = F.conv1d(out, w["encoder.pre_lookahead_layer.conv2.weight"], w["encoder.pre_lookahead_layer.conv2.bias"])
        xs = out.transpose(1, 2).contiguous() + xs[:, : -self.lookahead]

        pos_emb = self.pos.window(offset1 + xs.shape[1])
        new1 = []
        for i in range(self.blocks):
            xs, c = _conformer_layer(xs, w, f"encoder.encoders.{i}", pos_emb, att_cache1[i], self.heads)
            new1.append(c)
        new1 = torch.stack(new1, dim=0)

        # upsample x2: nearest, then a 5-wide convolution over (cache + new)
        xs = xs.transpose(1, 2).contiguous()
        up = F.interpolate(xs, scale_factor=float(self.stride), mode="nearest")
        if cnn_cache2 is None:
            cnn_cache2 = xs.new_zeros(xs.shape[0], xs.shape[1], self.stride * 2)
        up = torch.cat([cnn_cache2, up], dim=2)
        new_cnn_cache2 = up[..., -self.stride * 2 :]
        xs = F.conv1d(up, w["encoder.up_layer.conv.weight"], w["encoder.up_layer.conv.bias"])
        xs = xs.transpose(1, 2).contiguous()
        xs = self._embed(xs, "encoder.up_embed")
        pos_emb = self.pos.window(offset1 * self.stride + xs.shape[1])
        new2 = []
        for i in range(self.up_blocks):
            xs, c = _conformer_layer(xs, w, f"encoder.up_encoders.{i}", pos_emb, att_cache2[i], self.heads)
            new2.append(c)
        new2 = torch.stack(new2, dim=0)
        xs = _layer_norm(xs, w, "encoder.after_norm", 1e-5)
        # ORIGINAL: the first stack's cache is stored twice along time so both
        # stacks share one tensor; only the first half is read back.
        new_att_cache = torch.cat([new1.repeat(1, 1, 1, 2, 1), new2], dim=0)
        new_cnn_cache = torch.cat([new_cnn_cache1, new_cnn_cache2], dim=2)
        return xs, new_cnn_cache, new_att_cache


# ---------------------------------------------------------------------------
# Flow: diffusion transformer (DiT) and the Euler solver
# ---------------------------------------------------------------------------
def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


class _DiT:
    def __init__(self, w: dict, depth: int = 16, heads: int = 8, head_dim: int = 64):
        self.w, self.depth, self.heads, self.head_dim = w, depth, heads, head_dim
        self.p = "decoder.estimator"

    def _t_embed(self, t):
        half = 128
        freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=half) / half).to(t)
        args = (t * 1000)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        p = self.p + ".t_embedder.mlp"
        return _linear(F.silu(_linear(emb, self.w, p + ".0")), self.w, p + ".2")

    def _attention(self, x, p, cache):
        b, t, c = x.shape
        w = self.w

        def heads(z):
            return z.reshape(b, t, self.heads, c // self.heads).transpose(1, 2)

        q = heads(_linear(x, w, p + ".to_q"))
        k = heads(_linear(x, w, p + ".to_k"))
        v = heads(_linear(x, w, p + ".to_v"))
        q = F.layer_norm(q, (self.head_dim,), w[p + ".q_norm.weight"], w[p + ".q_norm.bias"], 1e-5)
        k = F.layer_norm(k, (self.head_dim,), w[p + ".k_norm.weight"], w[p + ".k_norm.bias"], 1e-5)
        if cache is not None:
            k_cache, v_cache = cache.chunk(2, dim=3)
            # ORIGINAL: new entries go IN FRONT of the cached ones.
            k = torch.cat([k, k_cache], dim=2)
            v = torch.cat([v, v_cache], dim=2)
        new_cache = torch.cat([k, v], dim=3)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        out = out.transpose(1, 2).reshape(b, t, -1)
        return _linear(out, w, p + ".proj"), new_cache

    def _causal_conv(self, x, p, cache):
        weight, bias = self.w[p + ".weight"], self.w[p + ".bias"]
        if cache is None:
            cache = x.new_zeros((x.shape[0], weight.shape[1], weight.shape[2] - 1))
        x = torch.cat([cache, x], dim=2)
        new_cache = x[..., -(weight.shape[2] - 1) :]
        return F.conv1d(x, weight, bias), new_cache

    def _conv_block(self, x, p, cache):
        n = x.shape[-1]
        c1, c2 = cache.split((n, n), dim=1) if cache is not None else (None, None)
        x = x.transpose(1, 2)
        x, n1 = self._causal_conv(x, p + ".block.1", c1)
        x = x.transpose(1, 2)
        x = F.layer_norm(x, (n,), self.w[p + ".block.3.weight"], self.w[p + ".block.3.bias"], 1e-5)
        x = F.mish(x)
        x = x.transpose(1, 2)
        x, n2 = self._causal_conv(x, p + ".block.6", c2)
        x = x.transpose(1, 2)
        return x, torch.cat((n1, n2), dim=1)

    def forward_chunk(self, x, mu, t, spks, cond, cnn_cache, att_cache):
        """x, mu, cond: [b, 80, T]; spks [b, 80] -> (velocity [b, 80, T],
        new conv caches [depth, b, 1024, 2], new attention caches [depth, b, heads, L+T, 128])."""
        w = self.w
        t = self._t_embed(t).unsqueeze(1)
        x = torch.cat([x, mu], dim=1)
        x = torch.cat([x, spks.unsqueeze(-1).expand(-1, -1, x.shape[-1])], dim=1)
        x = torch.cat([x, cond], dim=1)
        x = x.transpose(1, 2)
        x = _linear(x, w, self.p + ".in_proj")
        n = x.shape[-1]
        cnn_out, att_out = [], []
        for i in range(self.depth):
            p = f"{self.p}.blocks.{i}"
            mod = _linear(F.silu(t), w, p + ".adaLN_modulation.1").chunk(9, dim=-1)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_conv, scale_conv, gate_conv = mod
            h = _modulate(F.layer_norm(x, (n,), eps=1e-6), shift_msa, scale_msa)
            att, new_att = self._attention(h, p + ".attn", att_cache[i] if att_cache is not None else None)
            x = x + gate_msa * att
            h = _modulate(F.layer_norm(x, (n,), eps=1e-6), shift_conv, scale_conv)
            conv, new_cnn = self._conv_block(h, p + ".conv", cnn_cache[i] if cnn_cache is not None else None)
            x = x + gate_conv * conv
            h = _modulate(F.layer_norm(x, (n,), eps=1e-6), shift_mlp, scale_mlp)
            h = _linear(h, w, p + ".mlp.fc1")
            h = F.gelu(h, approximate="tanh")
            h = _linear(h, w, p + ".mlp.fc2")
            x = x + gate_mlp * h
            cnn_out.append(new_cnn)
            att_out.append(new_att)
        p = self.p + ".final_layer"
        shift, scale = _linear(F.silu(t), w, p + ".adaLN_modulation.1").chunk(2, dim=-1)
        x = _modulate(F.layer_norm(x, (n,), eps=1e-6), shift, scale)
        x = _linear(x, w, p + ".linear")
        return x.transpose(1, 2), torch.stack(cnn_out), torch.stack(att_out)


class Flow:
    """Tokens -> mel, streaming. Caches are plain dicts of tensors."""

    def __init__(self, path: str, device: str = "cuda", noise_seed: int = 0, cache_dtype: torch.dtype = torch.float32):
        self.w = _as_parameters(load_file(path), device)
        self.device = torch.device(device)
        # The solver's attention caches (the bulk of a conversation's sound memory) can be
        # kept at half precision: about half the memory, no longer bit-identical.
        self.cache_dtype = cache_dtype
        self.encoder = _Encoder(self.w, self.device)
        self.dit = _DiT(self.w)
        self.look_ahead = self.encoder.lookahead
        self.up_rate = self.encoder.stride
        # Starting noise for every frame position (the original draws it from the
        # global generator when it is built; ours is fixed by a seed).
        self.noise = torch.randn([1, 80, 50 * 600], generator=torch.Generator().manual_seed(noise_seed)).to(self.device)

    def _speaker(self, spk):
        spk = F.normalize(spk, dim=1)
        return _linear(spk, self.w, "spk_embed_affine_layer")

    def _solve(self, mu, spks, cond, cnn_cache, att_cache):
        """10 Euler steps with classifier-free guidance; one cache per step."""
        offset = att_cache.shape[4] if att_cache is not None else 0
        x = self.noise[:, :, offset : offset + mu.size(2)] * 1.0
        t_span = torch.linspace(0, 1, STEPS + 1, device=mu.device, dtype=mu.dtype)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        t, dt = t_span[0], t_span[1] - t_span[0]
        t = t.unsqueeze(dim=0)
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spks, torch.zeros_like(spks)], dim=0)
        cond_in = torch.cat([cond, torch.zeros_like(cond)], dim=0)
        cnn_steps, att_steps = [], []
        for step in range(1, STEPS + 1):
            out, new_cnn, new_att = self.dit.forward_chunk(x.repeat(2, 1, 1), mu_in, t.repeat(2), spks_in, cond_in,
                                                           cnn_cache[step - 1] if cnn_cache is not None else None,
                                                           att_cache[step - 1].float() if att_cache is not None else None)
            d, cfg = out.chunk(2, dim=0)
            d = (1.0 + CFG_RATE) * d - CFG_RATE * cfg
            x = x + dt * d
            t = t + dt
            if step < STEPS:
                dt = t_span[step + 1] - t
            cnn_steps.append(new_cnn)
            att_steps.append(new_att)
        # (The original copies these into preallocated buffers of 16 steps x 1000
        # frames — 2 GB — and hands out views; the values are the same.)
        return x, torch.stack(cnn_steps), torch.stack(att_steps).to(self.cache_dtype)

    @torch.inference_mode()
    def start(self, tokens, mel, spk) -> dict:
        """Prime the caches with the reference clip (tokens incl. 3 look-ahead)."""
        assert (tokens.shape[1] - self.look_ahead) * self.up_rate == mel.shape[1]
        spk = self._speaker(spk)
        h, cnn, att = self.encoder.forward_chunk(F.embedding(tokens, self.w["input_embedding.weight"]), False, None, None)
        h = _linear(h, self.w, "encoder_proj")
        _, est_cnn, est_att = self._solve(h.transpose(1, 2).contiguous(), spk, mel.transpose(1, 2).contiguous(), None, None)
        return dict(conformer_cnn_cache=cnn, conformer_att_cache=att, estimator_cnn_cache=est_cnn, estimator_att_cache=est_att)

    @torch.inference_mode()
    def chunk(self, tokens, spk, cache: dict, last: bool) -> tuple[torch.Tensor, dict]:
        spk = self._speaker(spk)
        h, cnn, att = self.encoder.forward_chunk(F.embedding(tokens, self.w["input_embedding.weight"]), last,
                                                 cache["conformer_cnn_cache"], cache["conformer_att_cache"])
        h = _linear(h, self.w, "encoder_proj")
        cond = torch.zeros_like(h)
        mel, est_cnn, est_att = self._solve(h.transpose(1, 2).contiguous(), spk, cond.transpose(1, 2).contiguous(),
                                            cache["estimator_cnn_cache"], cache["estimator_att_cache"])
        return mel, dict(conformer_cnn_cache=cnn, conformer_att_cache=att, estimator_cnn_cache=est_cnn, estimator_att_cache=est_att)


# ---------------------------------------------------------------------------
# Vocoder (HiFT)
# ---------------------------------------------------------------------------
def _weight_norm(w: dict) -> dict:
    """Fold weight-norm parametrisations (g, v) into plain weights, with the
    same operation the original applies on every call — on the same device
    (a norm computed on the CPU rounds differently)."""
    out = {}
    for k, v in w.items():
        if k.endswith(".parametrizations.weight.original0"):
            base = k[: -len(".parametrizations.weight.original0")]
            out[base + ".weight"] = torch._weight_norm(w[base + ".parametrizations.weight.original1"], v, 0)
        elif not k.endswith(".parametrizations.weight.original1"):
            out[k] = v
    return out


def _snake(x, alpha):
    alpha = alpha.unsqueeze(0).unsqueeze(-1)
    return x + (1.0 / (alpha + 0.000000001)) * torch.pow(torch.sin(x * alpha), 2)


def _hann_periodic(n: int) -> torch.Tensor:
    # scipy.signal.get_window("hann", n, fftbins=True), computed the same way
    fac = np.linspace(-np.pi, np.pi, n + 1)
    w = np.zeros(n + 1)
    for k, a in enumerate([0.5, 0.5]):
        w += a * np.cos(k * fac)
    return torch.from_numpy(w[:-1].astype(np.float32))


class Vocoder:
    UPSAMPLE = [8, 5, 3]
    KERNELS = [16, 11, 7]
    RES_KERNELS = [3, 7, 11]
    SRC_KERNELS = [7, 7, 11]
    DILATIONS = [1, 3, 5]
    N_FFT, HOP = 16, 4

    def __init__(self, path: str, device: str = "cuda"):
        with torch.no_grad():
            folded = _weight_norm({k: v.to(device) for k, v in load_file(path).items()})
        self.w = _as_parameters(folded, device)
        self.device = torch.device(device)
        self.window = _hann_periodic(self.N_FFT).to(self.device)
        self.scale = int(np.prod(self.UPSAMPLE) * self.HOP)        # 480 samples per mel frame
        self.harmonics = torch.FloatTensor([[range(1, 10)]]).to(self.device)

    def _conv(self, x, p, **kw):
        return F.conv1d(x, self.w[p + ".weight"], self.w.get(p + ".bias"), **kw)

    def _resblock(self, x, p, kernel):
        for i, d in enumerate(self.DILATIONS):
            xt = _snake(x, self.w[f"{p}.activations1.{i}.alpha"])
            xt = self._conv(xt, f"{p}.convs1.{i}", dilation=d, padding=(kernel * d - d) // 2)
            xt = _snake(xt, self.w[f"{p}.activations2.{i}.alpha"])
            xt = self._conv(xt, f"{p}.convs2.{i}", padding=(kernel - 1) // 2)
            x = xt + x
        return x

    def _f0(self, mel):
        x = mel
        for i in (0, 2, 4, 6, 8):
            x = F.elu(self._conv(x, f"f0_predictor.condnet.{i}", padding=1))
        x = x.transpose(1, 2)
        return torch.abs(_linear(x, self.w, "f0_predictor.classifier").squeeze(-1))

    def _source(self, f0, generator=None):
        """Harmonic source from f0 [b, T, 1] (random: initial phases, noise)."""
        fn = torch.multiply(f0, self.harmonics)
        rad = (fn / RATE) % 1
        if generator is None:
            rand_ini = torch.rand(fn.shape[0], fn.shape[2], device=fn.device)
        else:
            rand_ini = torch.rand(fn.shape[0], fn.shape[2], device=fn.device, generator=generator)
        rand_ini[:, 0] = 0
        rad[:, 0, :] = rad[:, 0, :] + rand_ini
        rad = F.interpolate(rad.transpose(1, 2), scale_factor=1 / self.scale, mode="linear").transpose(1, 2)
        phase = torch.cumsum(rad, dim=1) * 2 * np.pi
        phase = F.interpolate(phase.transpose(1, 2) * self.scale, scale_factor=self.scale, mode="linear").transpose(1, 2)
        sines = torch.sin(phase) * 0.1
        uv = (f0 > 10).type(torch.float32)
        noise_amp = uv * 0.003 + (1 - uv) * 0.1 / 3
        if generator is None:                         # randn_like, as the original (torch.randn draws differently)
            noise = noise_amp * torch.randn_like(sines)
        else:
            noise = noise_amp * torch.randn(sines.shape, device=sines.device, generator=generator)
        sines = sines * uv + noise
        merged = torch.tanh(_linear(sines, self.w, "m_source.l_linear"))
        if generator is None:                         # ORIGINAL: a second noise is drawn and unused
            torch.randn_like(uv)
        else:
            torch.randn(uv.shape, device=uv.device, generator=generator)
        return merged

    def __call__(self, mel, cache_source, generator=None):
        f0 = self._f0(mel)
        s = F.interpolate(f0[:, None], scale_factor=float(self.scale)).transpose(1, 2)
        s = self._source(s, generator).transpose(1, 2)
        if cache_source.shape[2] != 0:
            s[:, :, : cache_source.shape[2]] = cache_source
        spec = torch.view_as_real(torch.stft(s.squeeze(1), self.N_FFT, self.HOP, self.N_FFT, window=self.window, return_complex=True))
        s_stft = torch.cat([spec[..., 0], spec[..., 1]], dim=1)
        x = self._conv(mel, "conv_pre", padding=3)
        for i in range(3):
            x = F.leaky_relu(x, 0.1)
            k, u = self.KERNELS[i], self.UPSAMPLE[i]
            x = F.conv_transpose1d(x, self.w[f"ups.{i}.weight"], self.w[f"ups.{i}.bias"], stride=u, padding=(k - u) // 2)
            if i == 2:
                x = F.pad(x, (1, 0), mode="reflect")
            down = [30, 6, 1][i]
            if down == 1:
                si = self._conv(s_stft, f"source_downs.{i}")
            else:
                stride = down // 2
                si = self._conv(s_stft, f"source_downs.{i}", stride=stride, padding=stride // 2)
            si = self._resblock(si, f"source_resblocks.{i}", self.SRC_KERNELS[i])
            x = x + si
            xs = None
            for j in range(3):
                r = self._resblock(x, f"resblocks.{i * 3 + j}", self.RES_KERNELS[j])
                xs = r if xs is None else xs + r
            x = xs / 3
        x = F.leaky_relu(x)
        x = self._conv(x, "conv_post", padding=3)
        magnitude = torch.exp(x[:, : self.N_FFT // 2 + 1, :])
        phase = torch.sin(x[:, self.N_FFT // 2 + 1 :, :])
        magnitude = torch.clip(magnitude, max=1e2)
        wave = torch.istft(torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase)), self.N_FFT, self.HOP, self.N_FFT, window=self.window)
        return torch.clamp(wave, -0.99, 0.99), s


# ---------------------------------------------------------------------------
# Voice + the streaming renderer (same interface as original_vocoder.OriginalVocoder)
# ---------------------------------------------------------------------------
class Voice:
    """A reference voice: speech tokens of the clip [1, n], speaker embedding
    [1, 192], the clip's mel [1, 2n, 80]. Made by tools/make_voice_pack.py."""

    def __init__(self, path: str, device: str = "cuda"):
        t = load_file(path)
        self.path = path
        self.tokens = t["prompt_tokens"].to(device=device, dtype=torch.int32)
        self.speaker = t["speaker"].to(device)
        self.mel = t["prompt_mel"].to(device)


def _fade(fade_in, fade_out, window):
    n = int(window.shape[0] / 2)
    fade_in = fade_in.clone()
    fade_in[..., :n] = fade_in[..., :n] * window[:n] + fade_out[..., -n:] * window[n:]
    return fade_in


class OwnVocoder:
    """Our token-to-waveform stage. One voice and one stream at a time per
    instance (an instance per conversation for several at once)."""

    MEL_CACHE = 8                                   # 160 ms
    SOURCE_CACHE = MEL_CACHE * 480

    def __init__(self, folder: str, device: str = "cuda", noise_seed: int = 0, generator: torch.Generator | None = None,
                 cache_dtype: torch.dtype = torch.float32):
        self.flow = Flow(f"{folder}/flow.safetensors", device, noise_seed, cache_dtype)
        self.vocoder = Vocoder(f"{folder}/hift.safetensors", device)
        self.device = torch.device(device)
        self.look_ahead = self.flow.look_ahead
        self.generator = generator                  # None = the global CUDA generator (as the original)
        self.window = torch.from_numpy(np.hamming(2 * self.SOURCE_CACHE)).to(self.device)
        self.voice = None
        self._voice = None
        self._base = None
        self._bases: dict[str, tuple] = {}          # voice file -> (Voice, starting caches): the default voice, prepared once
        self._shared = True                         # this instance may add to _bases (the runtime's own, not a fork)

    def fork(self) -> "OwnVocoder":
        """A stream for another conversation: same models, its own voice and caches."""
        other = object.__new__(OwnVocoder)
        other.__dict__.update(self.__dict__)
        other._bases = self._bases                  # prepared voices are shared (read-only)
        other._shared = False                       # another voice is prepared for this conversation only (freed with it):
                                                    # kept, each costs ~0.4 GB for the rest of the run (21 Dec, a 4090 refused callers)
        other.voice = other._voice = other._base = None
        return other

    def set_noise(self, noise: torch.Tensor) -> None:
        self._bases.clear()
        self.flow.noise = noise.to(device=self.device, dtype=torch.float32).reshape(self.flow.noise.shape)
        if self.voice is not None:
            self.set_voice(self.voice)

    def set_voice(self, path: str) -> None:
        prepared = self._bases.get(path)
        if prepared is None:
            v = Voice(path, str(self.device))
            pad = torch.full((1, 3), SILENCE_TOKEN, device=self.device, dtype=v.tokens.dtype)
            prepared = (v, self.flow.start(torch.cat([v.tokens, pad], dim=1), v.mel, v.speaker))
            if getattr(self, "_shared", True):
                self._bases[path] = prepared
        v, cache = prepared
        self._voice, self.voice = v, path
        self._base = (cache, dict(mel=torch.zeros(1, v.mel.shape[2], 0, device=self.device),
                                  source=torch.zeros(1, 1, 0, device=self.device), speech=torch.zeros(1, 0, device=self.device)))
        self.reset()

    def reset(self) -> None:
        self.cache = {k: v.clone() for k, v in self._base[0].items()}
        self.hift = {k: v.clone() for k, v in self._base[1].items()}

    @torch.inference_mode()
    def stream(self, tokens: list[int], last: bool = False) -> np.ndarray:
        v = self._voice
        t = torch.tensor([tokens], dtype=torch.int32, device=self.device)
        mel, self.cache = self.flow.chunk(t, v.speaker, self.cache, last)
        keep = v.mel.shape[1] + 100
        # ORIGINAL: both attention caches are cut back to (clip + 100 frames)
        # by keeping their first `clip` and last 100 frames.
        if self.cache["estimator_att_cache"].shape[4] > keep:
            c = self.cache["estimator_att_cache"]
            self.cache["estimator_att_cache"] = torch.cat([c[:, :, :, :, : v.mel.shape[1]], c[:, :, :, :, -100:]], dim=4)
        if self.cache["conformer_att_cache"].shape[3] > keep:
            c = self.cache["conformer_att_cache"]
            self.cache["conformer_att_cache"] = torch.cat([c[:, :, :, : v.mel.shape[1], :], c[:, :, :, -100:, :]], dim=3)
        h = self.hift
        mel = torch.concat([h["mel"], mel], dim=2)
        speech, source = self.vocoder(mel, h["source"], self.generator)
        if h["speech"].shape[-1] > 0:
            speech = _fade(speech, h["speech"], self.window)
        first = h["speech"].shape[-1] == 0
        self.hift = dict(mel=mel[..., -self.MEL_CACHE :].clone(), source=source[:, :, -self.SOURCE_CACHE :].clone(),
                         speech=speech[:, -self.SOURCE_CACHE :].clone())
        if not last:
            speech = speech[:, : -self.SOURCE_CACHE]
            if first:
                speech = torch.cat([speech.new_zeros(1, self.SOURCE_CACHE), speech], dim=1)
        return speech.cpu().numpy().reshape(-1).astype(np.float32)
