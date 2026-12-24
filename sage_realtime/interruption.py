"""Per-session interruption decisions at the three stages of a model second."""
from dataclasses import dataclass, field

import numpy as np

from .config import Policy


@dataclass(frozen=True)
class PlaybackState:
    playing: bool | None = None
    remaining: float | None = None
    offsets: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    evidence: dict
    cause: str | None = None
    reason: str | None = None
    cut_tail: bool = False
    closing: bool = False


class InterruptionPolicy:
    def __init__(self, policy: Policy, *, tail_interrupt_rms=None, tail_min_remaining=None):
        self.policy = policy
        self.echo_warmup_ms = policy.echo_warmup_ms
        self.warm_units = 0
        self.was_playing = self.was_warming = False
        self.tail_interrupt_rms = policy.tail_interrupt_rms if tail_interrupt_rms is None else tail_interrupt_rms
        self.tail_min_remaining = policy.tail_min_remaining_s if tail_min_remaining is None else tail_min_remaining

    def playing(self, playback: PlaybackState, now, play_until) -> bool:
        if playback.playing is not None:
            return playback.playing
        return play_until > 0 and now < play_until + self.policy.playback_grace_s

    def prepare(self, samples, levels, playing):
        """Resolve deferred scoring once. Silence warm-up and confirmed residuals before VAD."""
        if callable(levels):
            levels = levels(playing)
        if self.echo_warmup_ms and levels and levels.get("aec") is False:
            elapsed = self.warm_units * 1000
            warming = elapsed < self.echo_warmup_ms
            protected = warming and (playing or self.was_playing)
            if self.was_warming and not warming:
                levels = dict(levels, warmup=False, warmup_played_ms=elapsed)
            self.was_playing, self.was_warming = playing, warming
            if playing:
                self.warm_units += 1
            if protected:
                levels = dict(levels, warmup=True, warmup_played_ms=elapsed, near_end=False)
                return np.zeros_like(samples), levels, False
        near_end = levels.get("near_end") if playing and levels else None
        if near_end is False:
            samples = np.zeros_like(samples)
        return samples, levels, near_end

    def gate(self, waveform, gated, *, playing, near_end, generating, barge_in, echo_guard_rms):
        evidence = {}
        if gated is not None:
            chunk = gated.audio
            evidence = dict(speech=gated.speech, probability=round(gated.probability, 3), longest_ms=round(gated.longest_ms),
                            plain_probability=round(gated.plain_probability, 3), plain_ms=round(gated.plain_ms),
                            rms=round(float(np.sqrt(np.mean(np.asarray(waveform, dtype=np.float32) ** 2))), 5))
            if playing and gated.speech and near_end is not True and evidence["rms"] < echo_guard_rms:
                chunk = np.zeros_like(chunk)
                evidence.update(speech=False, echo=True)
        else:
            chunk = np.asarray(waveform, dtype=np.float32)
        p = self.policy
        speaking = float(np.sqrt(np.mean(chunk**2))) > p.speaking_rms
        # A late onset may leave only a few unamplified VAD frames.
        # Require confirmed double talk and substantial surviving audio
        # before accepting less than the usual 200 ms.
        min_plain_ms = p.barge_plain_ms
        if playing and near_end is True and evidence.get("rms", 0) >= p.barge_near_rms:
            min_plain_ms = p.barge_strong_ms if evidence["plain_probability"] >= p.barge_strong_probability else p.barge_near_ms
        barged = (barge_in and bool(evidence.get("speech"))
                  and (near_end is True or (near_end is None and evidence["rms"] >= p.barge_rms))
                  and evidence["plain_probability"] >= p.barge_probability
                  and evidence["plain_ms"] >= min_plain_ms
                  and generating)
        return chunk, evidence, speaking, barged

    def decide(self, unit, samples, levels, *, near_end, playing, playback: PlaybackState,
               queued, replying, tail_enabled, cancel) -> Decision:
        """Choose a cause after generation. Tail disposal can coincide with a model yield."""
        barged = unit.forced == "barge-in"
        residual = near_end is False
        tail_playing = playback.playing
        rms = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2)))
        loud = rms > self.tail_interrupt_rms
        gate = unit.gate or {}
        if levels is None:
            levels = dict(raw_rms=round(rms, 6), clean_rms=round(rms, 6), aec=False)
        evidence = dict(**levels, **playback.offsets, speech_probability=gate.get("probability", 0),
                        plain_probability=gate.get("plain_probability", 0), plain_ms=gate.get("plain_ms", 0),
                        playing=bool(playing), playing_source="report" if playback.playing is not None else "estimate",
                        echo_guard=bool(residual or gate.get("echo")))
        if tail_playing is None:
            tail_playing = queued > self.policy.tail_queued_s
        remaining = playback.remaining if playback.remaining is not None else queued
        # A voice can start in the final generation step, too late to meet
        # the engine's duration threshold. Count the unsent final audio
        # before deciding how much playback a cut would save.
        closing = (replying and unit.action == "speak" and unit.end_of_turn
                   and unit.speech_done and near_end is True
                   and evidence["plain_probability"] >= self.policy.tail_closing_probability)
        if closing and unit.audio is not None:
            remaining += unit.audio.size / 24000
        clear = not levels.get("aec") or float(levels.get("clean_rms") or 0) >= self.policy.tail_min_clean
        # A sustained interruption may already have overlapped most of
        # the tail by the time this second is evaluated. Count that overlap
        # only for strong double talk with confirmed playback still pending.
        if (playback.remaining and unit.action == "listen" and near_end is True
                and evidence["plain_probability"] >= self.policy.tail_overlap_probability
                and evidence["plain_ms"] >= self.policy.tail_overlap_ms
                and (levels.get("clean_rms") or 0) >= self.policy.tail_overlap_rms):
            remaining += evidence["plain_ms"] / 1000
        over_tail = (tail_enabled and not residual and (unit.action == "listen" or closing) and clear
                     and tail_playing and unit.user_speaking and loud and remaining > self.tail_min_remaining)
        if not (unit.interrupted or over_tail or cancel):
            return Decision(evidence)
        if cancel:
            cause, reason = "response_cancel", "cancelled by the client"
        elif barged:
            cause, reason = "barge_in", "you started talking"
        elif unit.interrupted:
            cause, reason = "model_gave_way", "model gave way"
        else:
            cause, reason = "talked_over_tail", "talked over the end of a reply"
        return Decision(evidence, cause, reason, over_tail, closing)
