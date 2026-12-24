"""Per-session capture, playback accounting and optional echo cancellation."""
import asyncio
import base64
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable

import numpy as np

from . import echo
from .config import Policy
from .interruption import PlaybackState, playback_deadline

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


class Warmup:
    """Track playout in ms, excluding idle gaps, queued audio and discarded tails."""

    def __init__(self, policy):
        # Mutations are serialized by InputConditioner.lock on the capture loop.
        self.duration = policy.echo_warmup_ms
        self.lead = policy.playback_lead_s
        self.report_time = None
        self.grace = policy.playback_grace_s * 1000
        self.before = 0   # played before the current reply, for relative reports
        self.sent = 0     # cumulative reference duration less flushed samples
        self.until = 0    # snapshot of Dialogue.play_until in ms
        self.previous = self.baseline = 0
        self.complete = False
        self.flushed_ms = None
        self.last_progress = None

    def played(self, playback, now):
        estimate = max(self.before, self.sent - max(0, self.until - now))
        if not playback.report:
            return estimate
        confirmed = min(self.sent, self.before + playback.report["played_ms"])
        if playback.playing is not None:
            return confirmed
        # A stalled client's queue may lag the send clock by many seconds.
        limit = confirmed + max(0, now - self.report_time)
        return max(confirmed, min(estimate, limit))

    def feed(self, playback, now, reply_id, duration, play_until):
        if reply_id != playback.reply_id:
            self.before = self.played(playback, now)
            if playback.report:
                self.sent = self.before
        self.until = play_until * 1000
        self.sent += duration

    def flush(self, playback, now):
        total = self.played(playback, now)
        if playback.reply_id:
            self.flushed_ms = total - self.before
        self.last_progress = None
        self.previous = self.before = self.sent = total
        self.until = 0

    def final_report(self, played_ms):
        # Playback accepts one final report for the discarded reply, even
        # after a new reply starts. Correct only that reply's contribution.
        if self.flushed_ms is not None:
            delta = played_ms - self.flushed_ms
            self.before += delta
            self.sent += delta
            self.previous = max(self.baseline, self.previous + delta)
            self.flushed_ms = None

    def reset(self, playback, now):
        self.last_progress = None
        self.flushed_ms = None
        self.baseline = self.previous = self.played(playback, now)
        self.complete = False

    def second(self, playback, now, end, levels):
        # Protect the entire second that crosses the threshold. A final report
        # can already say "drained" when that second reaches the model.
        if self.complete:
            return levels
        start = self.previous
        self.previous = self.played(playback, now)
        report = playback.report
        drained = bool(report and not report["queued_ms"]
                       and report["played_ms"] >= playback.length * 1000 / playback.rate)
        if not report:
            # A gap between capture seconds may contain the entire reply.
            start = max(start, self.played(playback, now - 1000))
        grace = False
        if playback.playing is not None:
            at = report["at_sample"]
            if self.previous > start:
                self.last_progress = at
            if at <= end - playback.rate or self.previous < start:
                start = self.previous
            # A confirmed drain needs only the overlapping second.
            grace = (not drained and self.last_progress is not None
                     and end - self.last_progress < self.grace * playback.rate / 1000)
        overlap = self.previous > start or grace
        elapsed = round(max(0, start - self.baseline), 3)
        self.complete = elapsed >= self.duration
        complete = self.complete

        # Only this second's snapshot crosses to the model worker.
        def resolve(playing):
            if complete:
                return dict(levels, warmup=False, warmup_played_ms=elapsed)
            if overlap or (playing and not drained):
                return dict(levels, warmup=True, warmup_played_ms=elapsed, near_end=False)
            return levels
        return resolve


class InputConditioner(ABC):
    """Append returns capture-rate audio for observers and labeled cleaned events.
    Drain seconds after each append. Raw evidence resolves at consumption time,
    when the driver knows whether the reply was actually playing.
    """

    @property
    def echo_warmup_ms(self):
        return self.warmup.duration if self.warmup else 0

    def _now(self, remaining=0):
        if self.clock:
            return self.clock() * 1000 - remaining * 1000 / self.rate
        return (self.playback.client_cursor - remaining) * 1000 / self.rate

    async def reset_input(self):
        async with self.lock:
            if self.warmup:
                self.warmup.reset(self.playback, self._now())

    def __init__(self, playback):
        self.warmup = None
        self.clock = None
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
                if self.echo_warmup_ms:
                    remaining = self.clean_mic.size
                    end = self.playback.client_cursor - remaining
                    levels = self.warmup.second(self.playback, self._now(remaining), end, levels)
            if self.resample:
                clean = np.clip(self.resample(clean), -1, 1)
            yield clean, levels

    @abstractmethod
    def _levels(self, clean):
        """Return evidence or a callable accepting the playback decision."""

    async def feed_reply(self, reply_id: str, samples: np.ndarray, rate=24000, *, play_until=None) -> None:
        async with self.lock:
            if self.echo_warmup_ms:
                now = self._now()
                duration = len(samples) / rate
                if play_until is None:
                    # Standalone conditioners have no Dialogue or output queue.
                    play_until = playback_deadline(self.warmup.until / 1000, now / 1000, self.warmup.lead, duration)
                self.warmup.feed(self.playback, now, reply_id, duration * 1000, play_until)
            self.playback.feed_reference(reply_id, samples, rate)

    async def note_playback(self, report: dict) -> bool:
        async with self.lock:
            accepted = self.playback.note_playback(report)
            if accepted and self.echo_warmup_ms:
                if report["reply_id"] == self.playback.reply_id:
                    self.warmup.report_time = self._now()
                else:
                    self.warmup.final_report(report["played_ms"])
            return accepted

    async def snapshot(self) -> PlaybackState:
        async with self.lock:
            p = self.playback
            return PlaybackState(p.playing, p.remaining_s, p.offset_evidence(p.reply_id))

    async def flush(self) -> None:
        async with self.lock:
            if self.echo_warmup_ms:
                self.warmup.flush(self.playback, self._now())
            self.playback.flush()

    async def close(self) -> list[dict]:
        return []


class PassthroughConditioner(InputConditioner):
    def __init__(self, rate, policy=Policy()):
        super().__init__(echo.Playback(rate))
        self.warmup = Warmup(policy)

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


def input_conditioner(rate, mode, cleaned_audio=None, policy=Policy(), *, echo_warmup_ms=None) -> InputConditioner:
    if mode == "raw":
        return ServerEchoConditioner(rate, cleaned_audio, policy)
    if mode == "cancelled":
        if echo_warmup_ms is not None:
            policy = Policy(**dict(policy.model_dump(), echo_warmup_ms=echo_warmup_ms))
        return PassthroughConditioner(rate, policy)
    raise ValueError("Unknown capture mode")
