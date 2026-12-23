"""Local speech providers. Synthesis runs before the device clock starts."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np

from .speech import RATE, read


class TTS(Protocol):
    def synthesize(self, text: str, voice: str) -> np.ndarray:
        """Return mono float32 samples at RATE."""
        ...


class PiperCommand:
    def __init__(self, command=None, cache=None):
        self.command = command or os.getenv("SAGE_BENCH_TTS_COMMAND", "piper")
        self.cache = Path(cache or "~/.cache/sage_bench").expanduser()

    def synthesize(self, text, voice):
        if not voice:
            raise ValueError("Supply --tts-voice or SAGE_BENCH_TTS_VOICE for scripted speech")
        voice = os.path.expanduser(voice)
        key = hashlib.sha256(json.dumps([text, voice, self.command]).encode()).hexdigest()
        path = self.cache / (key + ".wav")
        if not path.exists():
            self.cache.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.cache) as folder:
                output = Path(folder) / "speech.wav"
                subprocess.run([*shlex.split(self.command), "-m", voice, "-f", str(output)],
                               input=text + "\n", text=True, check=True)
                audio = read(output)
                if not np.isfinite(audio).all() or not audio.any():
                    raise ValueError("TTS produced invalid or silent audio")
                output.replace(path)
                return audio
        return read(path)


class TestTone:
    """Deterministic one-second input for scripted CPU sessions only."""
    def synthesize(self, text, voice):
        return (.08 * np.sin(2 * np.pi * 220 * np.arange(RATE) / RATE)).astype(np.float32)
