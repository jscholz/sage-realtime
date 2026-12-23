"""The listening side: one second of microphone audio in, ten embeddings out.

    waveform (16 kHz) -> log-mel spectrogram -> Whisper-style encoder (24
    layers, streaming, with its own key/value cache) -> projection -> average
    over 5 frames -> [10, 4096] vectors for the language model.

Written from the published architecture and checked stage by stage against
the original runtime. Three pieces:

  AudioBuffer   cuts the incoming stream into the chunks the model was trained
                on (the first one is 1.03 s, padded at the front)
  MelFrontEnd   streaming log-mel that only emits frames that can no longer
                change, with two extra frames of context on each side
  AudioEncoder  the encoder + projection + pooling
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160


class MelFrontEnd:
    """Mirrors the reference's "exact" streaming mel processor: keep a buffer of
    recent audio, recompute its spectrogram, emit the newly stable frames."""

    def __init__(self, mel_filters: torch.Tensor, *, chunk_ms: int = 1000, first_chunk_ms: int = 1035, redundancy_ms: int = 20,
                 slide_trigger_s: float = 30.0, slide_stride_s: float = 10.0, dynamic_range_db: float = 8.0, log_floor_db: float = -10.0):
        self.mel_filters = mel_filters.to(torch.float32).cpu()          # [201, 80]
        self.window = torch.hann_window(N_FFT)
        self.chunk_samples = int(round(chunk_ms * SAMPLE_RATE / 1000))
        self.chunk_frames = self.chunk_samples // HOP
        self.first_chunk_samples = max(HOP, (int(round(first_chunk_ms * SAMPLE_RATE / 1000)) // HOP) * HOP)
        self.redundancy_frames = max(0, int(redundancy_ms * SAMPLE_RATE / 1000) // HOP)
        self.trigger_samples = int(slide_trigger_s * SAMPLE_RATE)
        self.stride_samples = int(slide_stride_s * SAMPLE_RATE)
        self.dynamic_range_db = dynamic_range_db
        self.log_floor_db = log_floor_db
        self.reset()

    def reset(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float32)
        self.last_emitted = 0        # global frame index
        self.base = 0                # global index of the buffer's first frame
        self.is_first = True

    def chunk_size(self) -> int:
        return self.first_chunk_samples if self.is_first else self.chunk_samples

    def _log_mel(self) -> torch.Tensor:
        wave = torch.from_numpy(self.buffer).to(torch.float32).unsqueeze(0)
        stft = torch.stft(wave, n_fft=N_FFT, hop_length=HOP, window=self.window, return_complex=True)
        power = stft[..., :-1].abs() ** 2
        log_spec = torch.clamp(self.mel_filters.T @ power, min=1e-10).log10()
        if len(self.buffer) < 5 * SAMPLE_RATE:
            # Too little audio to trust its own loudest point: fixed floor.
            log_spec = torch.maximum(log_spec, torch.tensor(self.log_floor_db, dtype=log_spec.dtype))
        else:
            peak = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
            log_spec = torch.maximum(log_spec, peak - self.dynamic_range_db)
        return (log_spec + 4.0) / 4.0                                   # [1, 80, T]

    def _slide(self) -> None:
        length = len(self.buffer)
        if length < self.trigger_samples:
            return
        guard = min(SAMPLE_RATE, length - self.stride_samples)          # keep at least a second
        drop = min(self.stride_samples, max(0, length - guard))
        drop = (drop // HOP) * HOP
        if drop > 0:
            self.buffer = self.buffer[drop:]
            self.base += drop // HOP

    def process(self, chunk: np.ndarray) -> torch.Tensor:
        chunk = np.asarray(chunk, dtype=np.float32)
        self.buffer = chunk.copy() if len(self.buffer) == 0 else np.concatenate([self.buffer, chunk])
        self._slide()
        mel = self._log_mel()
        frames = mel.shape[-1]
        length = len(self.buffer)
        stable = 0 if length < N_FFT // 2 else (length - N_FFT // 2) // HOP + 1
        stable_global = self.base + min(frames, stable)
        core_start = self.last_emitted
        core_end = core_start + self.chunk_frames
        self.is_first = False
        if stable_global < core_end + self.redundancy_frames:
            return mel[:, :, 0:0]
        start = max(0, max(0, core_start - self.redundancy_frames) - self.base)
        end = core_end + self.redundancy_frames - self.base
        start = max(0, min(start, frames))
        end = max(start, min(end, frames))
        self.last_emitted = core_end
        return mel[:, :, start:end]


class AudioBuffer:
    """Turns arbitrary incoming audio into the chunks the front end expects."""

    def __init__(self, front_end: MelFrontEnd, first_chunk_ms: int = 1035):
        self.front_end = front_end
        self.first_required = int(first_chunk_ms * SAMPLE_RATE / 1000)
        self.reset()

    def reset(self) -> None:
        self.pending = np.zeros(0, dtype=np.float32)
        self.index = 0
        self.front_end.reset()

    def push(self, waveform: np.ndarray):
        """Add one second of audio; return (mel, prefix_frames, suffix_frames)
        or None when not enough audio has arrived."""
        self.pending = np.concatenate([self.pending, np.asarray(waveform, dtype=np.float32)])
        if self.index == 0 and len(self.pending) < self.first_required:
            self.pending = np.concatenate([np.zeros(self.first_required - len(self.pending), dtype=np.float32), self.pending])
        need = self.front_end.chunk_size()
        if len(self.pending) < need:
            return None
        mel = self.front_end.process(self.pending[:need])
        self.pending = self.pending[need:]
        prefix = 0 if self.index == 0 else 2
        self.index += 1
        return mel, prefix, 2


class AudioEncoder:
    MAX_POSITIONS = 1500

    def __init__(self, apm: dict[str, torch.Tensor], projector: dict[str, torch.Tensor], *, heads: int = 16, pool: int = 5, attention: str = "sdpa"):
        """`apm`: tensors under the checkpoint's `apm.` prefix; `projector`:
        under `audio_projection_layer.`. All on the GPU."""
        self.w = apm
        self.p = projector
        self.heads = heads
        self.pool = pool
        self.attention = attention
        self.device = apm["conv1.weight"].device
        self.dtype = apm["conv1.weight"].dtype
        self.dim = apm["conv1.weight"].shape[0]
        self.head_dim = self.dim // heads
        self.layers = len({k.split(".")[1] for k in apm if k.startswith("layers.")})
        self.reset()

    def reset(self) -> None:
        self.keys: list[torch.Tensor] | None = None       # per layer [1, heads, T, head_dim]
        self.values: list[torch.Tensor] | None = None

    def cached(self) -> int:
        return 0 if self.keys is None else self.keys[0].shape[2]

    def _heads(self, x: torch.Tensor, length: int) -> torch.Tensor:
        return x.view(1, length, self.heads, self.head_dim).transpose(1, 2).contiguous()

    @torch.inference_mode()
    def encode(self, mel: torch.Tensor, prefix_frames: int, suffix_frames: int) -> torch.Tensor:
        """mel [1, 80, T] -> embeddings [n, llm_hidden] for the language model."""
        w = self.w
        mel = mel.to(device=self.device, dtype=self.dtype)
        frames_after_conv = (mel.shape[2] - 1) // 2 + 1
        if self.keys is not None and self.cached() + frames_after_conv >= self.MAX_POSITIONS:
            self.reset()                                   # the encoder's own memory spans 30 s; start it over
        x = F.gelu(F.conv1d(mel, w["conv1.weight"], w["conv1.bias"], padding=1))
        x = F.gelu(F.conv1d(x, w["conv2.weight"], w["conv2.bias"], stride=2, padding=1))
        drop_front = (prefix_frames + 1) // 2 if prefix_frames > 0 else 0
        drop_back = (suffix_frames + 1) // 2 if suffix_frames > 0 else 0
        if drop_front:
            x = x[:, :, drop_front:]
        if 0 < drop_back < x.shape[2]:
            x = x[:, :, :-drop_back]
        x = x.permute(0, 2, 1)                             # [1, T', dim]
        length = x.shape[1]
        past = self.cached()
        h = x + w["embed_positions.weight"][past : past + length]
        mask = torch.zeros((1, 1, length, past + length), dtype=self.dtype, device=self.device)
        new_keys, new_values = [], []
        for i in range(self.layers):
            pre = f"layers.{i}."
            y = F.layer_norm(h, (self.dim,), w[pre + "self_attn_layer_norm.weight"], w[pre + "self_attn_layer_norm.bias"])
            q = F.linear(y, w[pre + "self_attn.q_proj.weight"], w[pre + "self_attn.q_proj.bias"])
            k = self._heads(F.linear(y, w[pre + "self_attn.k_proj.weight"]), length)
            v = self._heads(F.linear(y, w[pre + "self_attn.v_proj.weight"], w[pre + "self_attn.v_proj.bias"]), length)
            if self.keys is not None:
                k = torch.cat([self.keys[i], k], dim=2)
                v = torch.cat([self.values[i], v], dim=2)
            new_keys.append(k)
            new_values.append(v)
            if self.attention == "sdpa":
                a = F.scaled_dot_product_attention(self._heads(q, length), k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
            else:
                scores = torch.matmul(self._heads(q * self.head_dim**-0.5, length), k.transpose(2, 3)) + mask
                a = torch.matmul(F.softmax(scores, dim=-1), v)
            a = a.transpose(1, 2).reshape(1, length, self.dim)
            h = h + F.linear(a, w[pre + "self_attn.out_proj.weight"], w[pre + "self_attn.out_proj.bias"])
            y = F.layer_norm(h, (self.dim,), w[pre + "final_layer_norm.weight"], w[pre + "final_layer_norm.bias"])
            y = F.gelu(F.linear(y, w[pre + "fc1.weight"], w[pre + "fc1.bias"]))
            h = h + F.linear(y, w[pre + "fc2.weight"], w[pre + "fc2.bias"])
        self.keys, self.values = new_keys, new_values
        self.last_hidden = F.layer_norm(h, (self.dim,), w["layer_norm.weight"], w["layer_norm.bias"])
        p = self.p
        e = F.linear(F.relu(F.linear(self.last_hidden, p["linear1.weight"], p["linear1.bias"])), p["linear2.weight"], p["linear2.bias"])
        e = F.avg_pool1d(e.transpose(1, 2), self.pool, stride=self.pool).transpose(1, 2)
        after_conv = (mel.shape[2] - 1) // 2 + 1
        tokens = (after_conv - self.pool) // self.pool + 1
        return e[0, :tokens]


class Listener:
    """Audio in -> embeddings out, for one session."""

    def __init__(self, encoder: AudioEncoder, mel_filters: torch.Tensor):
        self.encoder = encoder
        self.mel_filters = mel_filters
        self.buffer = AudioBuffer(MelFrontEnd(mel_filters))

    def fork(self) -> "Listener":
        """A listener for another conversation: same weights, its own buffers and encoder memory."""
        import copy

        other = Listener(copy.copy(self.encoder), self.mel_filters)
        other.reset()
        return other

    def reset(self) -> None:
        self.buffer.reset()
        self.encoder.reset()

    def hear(self, waveform: np.ndarray) -> torch.Tensor | None:
        out = self.buffer.push(waveform)
        if out is None or out[0].shape[-1] == 0:
            return None
        mel, prefix, suffix = out
        return self.encoder.encode(mel, prefix, suffix)
