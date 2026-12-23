"""Speech tokens -> sound scheduling.

  SpeechRenderer   decides which speech tokens are rendered when: tokens
                   arrive a chunk at a time, are rendered 25 at a time (one
                   second of sound) with 3 tokens of look-ahead, and the rest
                   is flushed when the reply ends. The rendering itself is
                   sage_realtime.sound.OwnVocoder (or, for comparison only,
                   sage_realtime.original_vocoder.OriginalVocoder).
"""
from __future__ import annotations

import numpy as np

SILENCE_TOKEN = 4218
RATE = 24000


class SpeechRenderer:
    CHUNK = 25                       # tokens per second of sound

    def __init__(self, vocoder):
        self.vocoder = vocoder
        self.buffer: list[int] = []
        self.calls = 0

    def new_turn(self) -> None:
        self.vocoder.reset()
        self.buffer = [SILENCE_TOKEN] * 3           # a short lead-in, as in training

    def render(self, tokens: list[int], *, last: bool, flush: bool, pad: bool = True) -> np.ndarray | None:
        """Add `tokens` and render what can be rendered now.
        flush: render even a short piece (used for the first chunk of a reply,
               so speech starts without waiting for a full second of tokens);
        last:  the reply is over — render everything that is left;
        pad:   a non-final piece shorter than a second gets silence in FRONT,
               so pieces keep arriving one second apart without gaps."""
        self.buffer += list(tokens)
        ahead, pieces = self.vocoder.look_ahead, []
        if flush:
            while len(self.buffer) >= ahead + 5:
                n = min(self.CHUNK + ahead, len(self.buffer))
                pieces.append(self._piece(self.buffer[:n], False))
                self.buffer = self.buffer[min(self.CHUNK, n - ahead):]
        else:
            while len(self.buffer) >= self.CHUNK + ahead:
                pieces.append(self._piece(self.buffer[: self.CHUNK + ahead], False))
                self.buffer = self.buffer[self.CHUNK:]
        if last and self.buffer:
            pieces.append(self._piece(self.buffer, True))
            self.buffer = []
        if not pieces:
            return None
        wave = np.concatenate(pieces)
        if wave.size == 0:
            return None
        if pad and not last and wave.size < RATE:
            wave = np.concatenate([np.zeros(RATE - wave.size, dtype=np.float32), wave])
        return wave

    def _piece(self, tokens: list[int], last: bool) -> np.ndarray:
        self.calls += 1
        raw = self.vocoder.stream(tokens, last=last)
        # 16-bit resolution, as the reference delivers it.
        return (np.clip(raw, -1, 1) * 32767).astype("<i2").astype(np.float32) / 32768.0
