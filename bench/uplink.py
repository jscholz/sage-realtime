"""Seeded microphone impairments on the bench device clock."""
import math
import random

import numpy as np

from sage_bench.speech import RATE


class Uplink:
    def __init__(self, mode="clean", seed=0, always=False, room_noise=None):
        self.kind, *args = mode.split(":")
        self.always = always
        self.rng = random.Random(seed)
        self.noise = np.random.default_rng(seed)
        if room_noise is not None and not (math.isfinite(room_noise) and room_noise <= 0):
            raise ValueError("room noise must be finite dBFS <= 0")
        self.level = 0 if room_noise is None else 10 ** (room_noise / 20)
        self.release = 0
        self.phase = 0
        if mode == "clean":
            return
        if self.kind == "jitter" and len(args) == 1:
            self.hold = int(args[0]) / 1000
            if self.hold > 0:
                return
        if self.kind in ("loss", "conceal") and len(args) == 2:
            self.p = float(args[0])
            self.size = int(args[1]) * RATE // 1000
            if 0 <= self.p <= 1 and self.size > 0:
                self.previous = None
                return
        raise ValueError("expected clean, loss:P:MS, conceal:P:MS or jitter:MS")

    def process(self, block, playing, at):
        """Return float mic audio and earliest send time. playing counts rendered samples."""
        n = len(block) if self.always else playing
        out = block.copy()
        if n and self.level:
            out[:n] += self.noise.normal(0, self.level, n)
        if self.kind == "jitter":
            if n and at > self.release:
                self.release = at + self.rng.uniform(0, self.hold)
            return out, max(at, self.release)
        if self.kind == "clean":
            return out, at
        i = 0
        while i < n:
            if not self.phase:
                self.drop = self.rng.random() < self.p
                if self.kind == "conceal" and self.previous is None:
                    self.previous = np.zeros(self.size, block.dtype)
            count = min(n-i, self.size-self.phase)
            piece = out[i:i+count]
            if self.kind == "loss":
                if self.drop:
                    piece.fill(0)
            else:
                history = self.previous[self.phase:self.phase+count]
                if self.drop:
                    fade = 1 - .5 * (np.arange(count) + self.phase + 1) / self.size
                    piece[:] = history * fade
                history[:] = piece
            self.phase = (self.phase + count) % self.size
            i += count
        if n < len(block):
            self.phase = 0
            self.previous = None
        return out, at
