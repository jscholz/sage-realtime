"""Per-session capture, playback accounting and optional echo cancellation."""
import asyncio
import base64
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable

import numpy as np

from . import echo
from .config import Policy
from .interruption import PlaybackState

Levels = dict | Callable[[bool], dict]
AEC3_DELAY = 224  # native latency at 24 kHz


class Resampler:
    """24 kHz -> 16 kHz, streaming (up 2, low-pass FIR, down 3)."""

    def __init__(self, taps: int = 97):
        n = np.arange(taps) - (taps - 1) / 2
        cutoff = 7600 / 48000                          # cycles per sample at 48 kHz
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(taps, 8.0)
        self.h = (h / h.sum() * 2).astype(np.float64)   # x2: zero-stuffing halves the level
        self.history = np.zeros(taps - 1)
        self.phase = 0                                  # index (in 48 kHz samples) of the next output, relative to the next block

    def __call__(self, x: np.ndarray) -> np.ndarray:
        up = np.zeros(2 * len(x))
        up[::2] = x
        y = np.convolve(np.concatenate([self.history, up]), self.h, mode="valid")
        self.history = np.concatenate([self.history, up])[-(len(self.h) - 1):]
        out = y[self.phase :: 3]
        self.phase = (self.phase - len(y)) % 3
        return out.astype(np.float32)


class InputConditioner(ABC):
    """Append returns capture-rate audio for observers and labeled cleaned events.
    Drain seconds after each append. Raw evidence resolves at consumption time,
    when the driver knows whether the reply was actually playing.
    """

    def __init__(self, playback):
        self.lock = asyncio.Lock()
        self.playback = playback
        self.rate = playback.rate
        self.resample = Resampler() if self.rate == 24000 else None
        self.clean_mic = np.empty(0, np.float32)

    async def append(self, pcm: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        events = []
        async with self.lock:
            clean = self._capture(pcm, events)
            self.clean_mic = np.concatenate((self.clean_mic, clean))
        return clean, events

    @abstractmethod
    def _capture(self, pcm, events):
        """Advance capture and return samples aligned to the model clock."""

    async def seconds(self) -> AsyncIterator[tuple[np.ndarray, Levels]]:
        while self.clean_mic.size >= self.rate:
            async with self.lock:
                clean, self.clean_mic = self.clean_mic[:self.rate], self.clean_mic[self.rate:]
                levels = self._levels(clean)
            if self.resample:
                clean = np.clip(self.resample(clean), -1, 1)
            yield clean, levels

    @abstractmethod
    def _levels(self, clean):
        """Return evidence or a callable accepting the playback decision."""

    async def feed_reply(self, reply_id: str, samples: np.ndarray, rate=24000) -> None:
        async with self.lock:
            self.playback.feed_reference(reply_id, samples, rate)

    async def note_playback(self, report: dict) -> bool:
        async with self.lock:
            return self.playback.note_playback(report)

    async def snapshot(self) -> PlaybackState:
        async with self.lock:
            p = self.playback
            return PlaybackState(p.playing, p.remaining_s, p.offset_evidence(p.reply_id))

    async def flush(self) -> None:
        async with self.lock:
            self.playback.flush()

    async def close(self) -> list[dict]:
        return []


class PassthroughConditioner(InputConditioner):
    def __init__(self, rate):
        super().__init__(echo.Playback(rate))

    def _capture(self, pcm, events):
        start = self.playback.cursor
        return self.playback.process(pcm, (start, start + len(pcm)))

    def _levels(self, clean):
        return echo.levels(clean)


class ServerEchoConditioner(InputConditioner):
    def __init__(self, rate, cleaned_audio=None, policy=Policy()):
        super().__init__(echo.EchoCanceller(rate, policy=policy))
        self.cleaned_audio = cleaned_audio
        self.raw_mic = np.empty(0, np.float32)
        self.cleaned_until = 0
        self.linear = None
        self.aec_tail = np.empty(0, np.float32)

    def _capture(self, pcm, events):
        clean, original = self._cancel(pcm, events)
        self.raw_mic = np.concatenate((self.raw_mic, original))
        return clean

    def _levels(self, clean):
        original, self.raw_mic = self.raw_mic[:self.rate], self.raw_mic[self.rate:]
        return self.playback.prepare_levels(clean, original, self.clean_mic.size)

    async def close(self) -> list[dict]:
        events = []
        async with self.lock:
            if self.cleaned_audio == "aec3" and self.aec_tail.size:
                # Drain both the incomplete input frame and native output latency.
                pad = 2 * (self.rate // 100) - self.playback.pending.size
                self._cancel(np.zeros(pad, np.float32), events, pad)
            if self.cleaned_audio:
                self._gap_until(events, self.playback.client_cursor)
        return events

    def _gap_until(self, events, start):
        if start > self.cleaned_until:
            events.append(dict(client_samples=[self.cleaned_until, start], gap=True))
            self.cleaned_until = start

    def _emit_cleaned(self, events, start, samples, **flags):
        self._gap_until(events, start)
        if len(samples):
            end = start + len(samples)
            raw = (samples * 32768).astype("<i2").tobytes()
            events.append(dict(client_samples=[start, end], audio=base64.b64encode(raw).decode(), **flags))
            self.cleaned_until = end

    def _linear_output(self, playback, pcm):
        start = playback.client_cursor
        # Peek before AEC3 consumes its complete frames. The two paths have
        # different framing and share only the timestamped render samples.
        try:
            if self.linear is None:
                self.linear = echo.LinearEcho(self.rate)
            far = playback.sent.read(start, start + len(pcm), consume=False)
            samples = self.linear.process(pcm, far)
        except Exception:
            self.linear = None
            return pcm, {"aec": False}
        return samples, {}

    def _cancel(self, pcm, events, pad=0):
        playback = self.playback
        pending = playback.pending
        start = playback.client_cursor - len(pending)
        end = playback.client_cursor + len(pcm)
        mode = self.cleaned_audio
        if mode == "aec3":
            self.aec_tail = np.concatenate((self.aec_tail, pcm[:len(pcm)-pad]))
        elif mode:
            linear, flags = self._linear_output(playback, pcm)
        clean, original, failed = playback.process_capture(pcm, pad)
        if mode and mode != "aec3":
            self._emit_cleaned(events, end - len(pcm), linear, **flags)
            self._gap_until(events, end)
        elif mode == "aec3":
            # Native AEC3 buffers 224 samples at 24 kHz. Discard startup
            # latency and keep the corresponding raw tail for failure recovery.
            offset = max(0, self.cleaned_until + AEC3_DELAY - start)
            if failed:
                self._emit_cleaned(events, self.cleaned_until, self.aec_tail, aec=False)
                self.aec_tail = np.empty(0, np.float32)
            else:
                samples = clean[offset:offset + len(self.aec_tail)]
                self._emit_cleaned(events, self.cleaned_until, samples)
                # A short native result must not shift later client labels.
                expected = min(playback.client_cursor, end - len(playback.pending) - AEC3_DELAY)
                missing = max(0, expected - self.cleaned_until)
                self._gap_until(events, expected)
                self.aec_tail = self.aec_tail[len(samples) + missing:].copy()
        return clean, original


def supported_input(audio, *, realtime):
    if not isinstance(audio, dict) or audio.keys() - {"echo", "cleaned_audio", "echo_warmup_ms"}:
        return False
    duration = audio.get("echo_warmup_ms", 0)
    if type(duration) is not int or not 0 <= duration <= 60000:
        return False
    stream = audio.get("cleaned_audio", False)
    if not isinstance(stream, bool) and stream not in ("linear", "aec3"):
        return False
    if audio.get("echo") == "cancelled":
        return not stream
    return audio.get("echo") == "raw" and (not stream or realtime) and echo.available()


def input_conditioner(rate, mode, cleaned_audio=None, policy=Policy()) -> InputConditioner:
    if mode == "raw":
        return ServerEchoConditioner(rate, cleaned_audio, policy)
    if mode == "cancelled":
        return PassthroughConditioner(rate)
    raise ValueError("Unknown capture mode")
