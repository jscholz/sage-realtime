"""Deterministic speaker, room and microphone simulation (test dependency scipy)."""
from pathlib import Path

import numpy as np
from scipy import signal

from .speech import RATE, read


def rms(x):
    return np.sqrt(np.mean(x**2))


def _room(rng, rate, rt60):
    t = np.arange(int(rate * rt60)) / rate
    room = rng.normal(size=len(t)) * np.exp(-6.91 * t / rt60)
    room *= .45 / np.linalg.norm(room)
    room[0] = 1
    return room


def microphone(reply, near, rate=24000, delay=.16, db=-3, rt60=.42, seed=42, level=.06, gain=None):
    rng = np.random.default_rng(seed)
    speaker = signal.sosfilt(signal.butter(3, [300, 7000], 'bandpass', fs=rate, output='sos'), reply)
    speaker = .45 * np.tanh(speaker / .45)
    room = _room(rng, rate, rt60)
    reflected = signal.fftconvolve(speaker, room)
    i = np.arange(len(near))
    echo = np.interp(i - rate * delay - .00005 * i, np.arange(len(reflected)), reflected, left=0)
    echo *= gain if gain is not None else level * 10**(db/20) / max(1e-8, rms(echo))
    return (near + echo + rng.normal(0, .00015, len(i))).astype(np.float32)


class Microphone:
    """Overlap-add each played block. Keep the reflection tail across clears."""

    def __init__(self, mode, gain=1, delay=None, path=None, converge_s=3):
        self.rng = np.random.default_rng(42)
        self.decorrelated = mode == "decorrelated"
        self.synthetic = self.decorrelated or mode in ("synthetic", "converging")
        self.threshold = round(converge_s * RATE) if mode == "converging" or self.decorrelated else None
        if self.threshold is not None and converge_s < 0:
            raise ValueError("Negative convergence time")
        self.played = 0
        self.gain = gain
        if self.synthetic:
            self.ir = _room(self.rng, RATE, .42)
            self.filter = signal.butter(3, [300, 7000], "bandpass", fs=RATE, output="sos")
            self.state = np.zeros((len(self.filter), 2))
        elif mode == "measured":
            self.ir = np.load(path)
            if self.ir.ndim != 1 or not self.ir.size or not np.isfinite(self.ir).all():
                raise ValueError("Expected a finite, mono impulse response")
        elif mode == "none":
            self.ir = None
        else:
            raise ValueError(mode)
        if delay is None:
            delay = .16 if self.synthetic else 0
        if delay < 0:
            raise ValueError("Negative device delay")
        self.delay = delay * RATE
        self.tail = np.zeros(0)
        self.position = 0

    def restart(self):
        self.played = 0

    def mix(self, played, near, *, played_samples=None):
        n = len(near)
        noise = self.rng.normal(0, .00015, n)
        if self.ir is None:
            return near + noise
        if self.synthetic:
            played, self.state = signal.sosfilt(self.filter, played, zi=self.state)
            played = .45 * np.tanh(played / .45)
        reflection = signal.fftconvolve(played, self.ir)
        # Retain samples before the current block for device latency and clock drift.
        drift = .00005 if self.synthetic else 0
        offset = int(np.ceil(self.delay + drift * self.position))
        buf = np.pad(reflection, (offset, 0))
        buf[:len(self.tail)] += self.tail
        index = np.arange(n)
        echo = np.interp(index + offset - self.delay - drift*(index+self.position), np.arange(len(buf)), buf)
        self.position += n
        keep = int(np.ceil(self.delay + drift * self.position))
        self.tail = buf[n+offset-keep:]
        if self.decorrelated:
            # Vary the residual phase every 20 ms without changing its power.
            width = RATE // 50
            signs = self.rng.choice([-1, 1], size=(n + width - 1) // width)
            echo *= np.repeat(signs, width)[:n]
        if self.threshold is not None:
            # The device fills a contiguous prefix, including any rendered silence.
            count = n if played_samples is None else played_samples
            if self.played + count >= self.threshold:
                echo[max(0, self.threshold - self.played):] = 0
            self.played += count
        return near + self.gain * echo + noise


def estimate(mic, reference, start=0, stop=None, duration=.6):
    """Regularized least squares on aligned echo-only audio, including device lag."""
    from scipy.linalg import solve_toeplitz

    y, x = read(mic), read(reference)
    end = min(len(x), len(y), int(stop * RATE) if stop is not None else len(x))
    segment = slice(int(start * RATE), end)
    x, y = x[segment].astype(float), y[segment].astype(float)
    taps = int(duration * RATE)
    if taps < 1 or len(x) < 2 * taps or not np.any(x):
        raise ValueError("Need at least two IR lengths of non-silent reference")
    lags = slice(len(x)-1, len(x)-1+taps)
    auto = signal.correlate(x, x, method="fft")[lags]
    cross = signal.correlate(y, x, method="fft")[lags]
    auto[0] *= 1.001
    return solve_toeplitz(auto, cross).astype(np.float32)


def save_ir(path, *args, **kwargs):
    path = Path(path).resolve()
    if path.suffix != ".npy" or Path(__file__).resolve().parents[1] in path.parents or any(
            (parent / ".git").exists() for parent in path.parents):
        raise ValueError("Choose a .npy outside the repository")
    ir = estimate(*args, **kwargs)
    with path.open("xb") as out:
        np.save(out, ir)
