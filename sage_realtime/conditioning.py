"""Per-session capture, playback accounting and optional echo cancellation."""
import asyncio
import base64
import logging
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Callable

import numpy as np

from sage_protocol.events import SAGE_INPUT_ECHO_CHANGED

from . import echo
from .config import Policy
from .interruption import PlaybackState

logger = logging.getLogger(__name__)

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
    Drain seconds after each append. Resolve evidence when the driver knows
    whether the reply was playing, then call take_events on the capture loop
    to apply any mode change and deliver the corresponding notifications.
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
                clean, levels = self._second(clean)
            if self.resample:
                clean = np.clip(self.resample(clean), -1, 1)
            yield clean, levels

    @abstractmethod
    def _second(self, clean):
        """Return model audio and evidence, possibly deferred until playback is known."""

    def take_events(self) -> list[dict]:
        """Drain notifications after the driver resolves evidence for a second."""
        return []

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

    def _second(self, clean):
        return clean, echo.levels(clean)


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

    def _second(self, clean):
        original, self.raw_mic = self.raw_mic[:self.rate], self.raw_mic[self.rate:]
        return clean, self.playback.prepare_levels(clean, original, self.clean_mic.size)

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


class VerifyingConditioner(ServerEchoConditioner):
    """Run the raw path in shadow. Only the consumer knows which seconds played."""

    def __init__(self, rate, policy=Policy()):
        super().__init__(rate, policy=policy)
        self.observing = True
        self.hits = deque()
        self.events = []
        self.observer_overlap = 0

    def _cancel(self, pcm, events, pad=0):
        if self.observing:
            clean, original, _ = self.playback.process_capture(pcm, preserve_length=True)
            return clean, original
        return super()._cancel(pcm, events, pad)

    async def append(self, pcm):
        clean, events = await super().append(pcm)
        # Observers must see even the partial frame immediately during verification.
        if self.observing:
            return pcm, events
        # A partial frame at handover already reached hosted observers.
        skip = min(self.observer_overlap, len(clean))
        self.observer_overlap -= skip
        return clean[skip:], events

    def _second(self, clean):
        if not self.observing:
            return super()._second(clean)
        original, self.raw_mic = self.raw_mic[:self.rate], self.raw_mic[self.rate:]
        remaining = self.clean_mic.size
        score = self.playback.prepare_levels(clean, original, remaining, observe=True)
        reply_id = self.playback.reply_id
        end = self.playback.cursor - self.playback.pending.size - remaining

        def resolve(playing):
            evidence = score(playing)
            p = self.playback.policy
            if evidence.get("near_end") is False and not (
                    evidence.get("echo_delay_confidence")
                    and evidence["estimated_echo_rms"] >= p.echo_verify_min_rms
                    and evidence["mic_margin_db"] <= p.echo_verify_margin_db):
                # No veto. Leave the cancelled-mode barge thresholds in force.
                del evidence["near_end"]
            if "estimated_echo_rms" in evidence:
                evidence["estimated_echo_rms"] = round(evidence["estimated_echo_rms"], 6)
                evidence["mic_margin_db"] = round(evidence["mic_margin_db"], 2)
            # Per session, the driver resolves one second at a time and drains
            # events before resolving the next, even with queued Realtime audio.
            if (self.observing and not self.events and reply_id and playing
                    and evidence.get("near_end") is False
                    and evidence["raw_rms"] >= p.echo_verify_rms
                    and evidence["coherence"] >= p.echo_verify_coherence):
                while self.hits and self.hits[0][0] <= end - p.echo_verify_window_s * self.rate:
                    self.hits.popleft()
                self.hits.append((end, reply_id))
                if (len(self.hits) >= p.echo_verify_hits
                        and len({rid for _, rid in self.hits}) >= p.echo_verify_replies):
                    summary = dict(evidence, hits=len(self.hits), window_s=p.echo_verify_window_s)
                    self.events.append({"type": SAGE_INPUT_ECHO_CHANGED, "from": "cancelled", "to": "raw",
                                        "reason": "claim_failed", "evidence": summary})
            return evidence

        return original, resolve

    def take_events(self):
        # Back on the capture event loop after deferred scoring on the model thread.
        events, self.events = self.events, []
        if events:
            self.observing = False
            self.observer_overlap = self.playback.pending.size
        return events


def supported_input(audio, *, realtime):
    """Validate the complete input setting before replacing a session's conditioner."""
    if not isinstance(audio, dict) or audio.keys() - {"echo", "cleaned_audio", "echo_verify"}:
        return False
    mode = audio.get("echo")
    verify = audio.get("echo_verify", True)
    stream = audio.get("cleaned_audio", False)
    if mode not in ("raw", "cancelled") or (mode == "cancelled" and not isinstance(verify, bool)):
        return False
    if not isinstance(stream, bool) and stream not in ("linear", "aec3"):
        return False
    if stream and (not realtime or mode != "raw"):
        return False
    return (mode == "cancelled" and not stream) or echo.available()


def input_conditioner(rate, mode, cleaned_audio=None, policy=Policy(), *, echo_verify=True) -> InputConditioner:
    if mode == "raw":
        return ServerEchoConditioner(rate, cleaned_audio, policy)
    if mode == "cancelled":
        if policy.echo_verify and echo_verify and echo.available():
            try:
                return VerifyingConditioner(rate, policy=policy)
            except Exception:
                logger.warning("Could not initialize echo verification, using passthrough", exc_info=True)
        return PassthroughConditioner(rate)
    raise ValueError("Unknown capture mode")
