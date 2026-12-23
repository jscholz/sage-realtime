"""Speech fixtures for standalone echo tests."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_bench.acoustics import microphone, rms
from sage_bench.speech import RATE, read


def speech(name, seconds=None, rate=RATE, *, offset=0):
    samples = Path(__file__).parent / "live"
    audio = read(samples / f"ask_{name}.wav", rate)
    # Align the onset of synthesized speech with the simulated playout clock.
    audio = audio[np.argmax(np.abs(audio) > .01):]
    if name == "bread":
        # Simulate a near-end phone mic with reduced bass for the second speaker.
        audio = sosfilt(butter(3, 300, "highpass", fs=rate, output="sos"), audio)
    if seconds is not None:
        start = round(offset * rate)
        audio = np.resize(audio, start + int(seconds * rate))[start:]
    return (audio * (.06 / np.sqrt(np.mean(audio**2)))).astype(np.float32)
