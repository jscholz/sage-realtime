"""The ORIGINAL token-to-waveform stage (stepaudio2's Token2wav), kept only for
comparison runs (tests/verify_sound.py) and for voice packs. It imports
untrusted code and must run inside the no-network sandbox. The service uses
sage_realtime.sound instead.
"""
from __future__ import annotations

import numpy as np
import torch


def _clone(obj):
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone(v) for v in obj)
    return obj


class OriginalVocoder:
    """ORIGINAL CODE INSIDE (stepaudio2.Token2wav). One voice, one stream at a time."""

    def __init__(self, model_dir: str, n_timesteps: int = 10, noise_seed: int = 0):
        from stepaudio2 import Token2wav            # untrusted: sandbox only

        self._t2w = Token2wav(str(model_dir), float16=False, n_timesteps=n_timesteps)
        self.voice = None
        # The flow model starts every utterance from a fixed block of noise that
        # the original draws from the global random generator at construction —
        # so its sound depends on whatever was loaded before it. Ours is fixed.
        self.set_noise(torch.randn(self._noise().shape, generator=torch.Generator().manual_seed(noise_seed)))
        self.look_ahead = int(self._t2w.flow.pre_lookahead_len)

    def _noise(self) -> torch.Tensor:
        found = [b for n, b in self._t2w.flow.named_buffers() if n.split(".")[-1] == "rand_noise"]
        if len(found) != 1:
            raise RuntimeError("token-to-waveform: expected exactly one noise buffer")
        return found[0]

    def set_noise(self, noise: torch.Tensor) -> None:
        """Replace the starting noise (before set_voice: the voice preparation uses it)."""
        target = self._noise()
        target.copy_(noise.to(device=target.device, dtype=target.dtype))
        if self.voice is not None:
            self.set_voice(self.voice)

    def set_voice(self, wav_path: str) -> None:
        """Prepare the reference voice (done once; ~0.4 s)."""
        self._t2w.cache = None
        flow, vocoder = self._t2w.set_stream_cache(str(wav_path))
        self._base = (_clone(flow), _clone(vocoder))
        self.voice = str(wav_path)
        self.reset()

    def reset(self) -> None:
        """Forget everything rendered so far: the next tokens start a new utterance."""
        self._t2w.stream_cache = _clone(self._base[0])
        self._t2w.hift_cache_dict = _clone(self._base[1])

    def stream(self, tokens: list[int], last: bool = False) -> np.ndarray:
        """Render the next piece of the utterance -> float32 samples at 24 kHz."""
        out = self._t2w.stream(list(tokens), prompt_wav=self.voice, last_chunk=last, return_waveform=True)
        return np.asarray(out, dtype=np.float32).reshape(-1)


