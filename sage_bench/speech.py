"""Mono samples at the device rate."""
import numpy as np
import soundfile as sf
from scipy import signal

RATE = 24000


def read(path, rate=RATE):
    wave, sr = sf.read(path, always_2d=True, dtype="float32")
    return signal.resample_poly(wave.mean(axis=1), rate, sr)
