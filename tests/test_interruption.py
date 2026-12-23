"""Exercise suppression, barge and tail thresholds without a model or VAD."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.config import Policy
from sage_realtime.echo import DoubleTalk, _near_end
from sage_realtime.interruption import InterruptionPolicy, PlaybackState

policy = InterruptionPolicy(Policy(tail_min_remaining_s=.3))


def check_gate(clean, near, expected, ms=300, probability=1., generating=True):
    samples = np.full(16000, clean, np.float32)
    audio, _, resolved = policy.prepare(samples, lambda playing: dict(near_end=near), True)
    assert resolved is near and bool(audio.any()) == (near is not False)
    vad = SimpleNamespace(audio=audio, speech=True, probability=1., longest_ms=ms,
                          plain_probability=probability, plain_ms=ms)
    chunk, evidence, _, barge = policy.gate(audio, vad, playing=True, near_end=resolved,
                                            generating=generating, barge_in=True, echo_guard_rms=.015)
    assert barge == expected, (clean, near, ms, probability)
    if near is None and clean < .015:
        assert evidence["echo"] and not chunk.any()


def test_evidence():
    for cold in (True, False):
        for coherence in (.239, .343, .271, .333):
            for clean in (.086, .111):
                for margin in (4.7, 5.7):
                    check_gate(clean, _near_end(coherence, clean, margin, quiet=False, cold=cold), True)
        for coherence, clean, margin, quiet in [
            (.5335, .0124, 8.55, False), (.6187, .0118, 4.03, False),
            (.0093, .0129, 4.11, True), (.6614, .031177, 5.51, False),
        ]:
            check_gate(clean, _near_end(coherence, clean, margin, quiet=quiet, cold=cold), False)
    check_gate(.016, _near_end(.5773, .016, 5.28, quiet=False, cold=False), False)
    check_gate(.006725, _near_end(.0348, .006725, -12.68, quiet=False, cold=True,
                                   raw_rms=.057877, peak=.0503), True)

    detector = DoubleTalk()
    for coherence, render, clean, unknown in [(.08, .05, .0846, 0.), (.205, .0001, .0885, .05)]:
        score = detector.score(coherence, .07, np.full(3, .09**2), np.full(3, render**2),
                               np.full(3, clean**2), unknown**2)
        check_gate(clean, score["near_end"], True)
    for clean, near, ms, prob, expected in [
        (.012, None, 300, 1., False), (.019, None, 300, 1., False),
        (.020, None, 200, .9, True), (.03, True, 64, .98, True),
        (.03, True, 63, .98, False), (.03, True, 96, .97, True),
        (.03, True, 95, .97, False), (.09, False, 500, 1., False),
    ]:
        check_gate(clean, near, expected, ms, prob)
    check_gate(.09, True, False, generating=False)


def test_tail():
    for closing, clean, prob, ms, near, remaining, expected in [
        (True, .042672, .973, 72, True, .16, True),
        (True, .042672, .5, 72, True, .16, False),
        (False, .110251, 1., 552, True, .16, True),
        (False, .110251, 1., 552, False, .16, False),
        (False, .031177, 1., 552, True, .16, False),
        (False, .110251, .8, 552, True, .16, False),
        (False, .019, 1., 500, True, .5, False),
        (False, .02, 1., 200, True, .5, True),
    ]:
        unit = SimpleNamespace(action="speak" if closing else "listen", forced=None, interrupted=False,
                               end_of_turn=True, speech_done=True, audio=np.zeros(20160), user_speaking=True,
                               gate=dict(plain_probability=prob, plain_ms=ms))
        state = PlaybackState(True, remaining, dict(playout_offset_reports=2))
        decision = policy.decide(unit, np.full(16000, clean), dict(aec=True, clean_rms=clean),
                                 near_end=near, playing=True, playback=state, queued=0,
                                 replying=closing, tail_enabled=True, cancel=False)
        assert decision.cut_tail == expected
        assert decision.cause == ("talked_over_tail" if expected else None)
        assert decision.evidence["playout_offset_reports"] == 2
        assert decision.evidence["echo_guard"] == (not near)


if __name__ == "__main__":
    test_evidence()
    test_tail()
