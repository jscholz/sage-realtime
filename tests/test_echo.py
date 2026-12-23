import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import correlate, correlation_lags
from acoustics import microphone, rms, speech

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.echo import DoubleTalk, EchoCanceller, _measure, _near_end


def test_bench_evidence():
    # Only ranges were reported for the four true cuts. Exercise both
    # endpoints for each coherence without inventing per-run pairings.
    cases = [
        # coherence, clean RMS range, margin range, quiet render, expected
        (.239, (.086, .111), (4.7, 5.7), False, True),
        (.343, (.086, .111), (4.7, 5.7), False, True),
        (.271, (.086, .111), (4.7, 5.7), False, True),
        (.333, (.086, .111), (4.7, 5.7), False, True),
        (.5335, (.0124,), (8.55,), False, False),
        (.6187, (.0118,), (4.03,), False, False),
        (.0093, (.0129,), (4.11,), True, False),
        (.6614, (.031177,), (5.51,), False, False),   # GPU meeting run: unconverged echo on the agent's answer
    ]
    for coherence, levels, margins, quiet, expected in cases:
        for clean in levels:
            for margin in margins:
                for cold in (False, True):
                    assert _near_end(coherence, clean, margin, quiet=quiet, cold=cold) == expected, (
                        coherence, clean, margin, quiet, cold)
    # Integrator bridge run (iPhone path): residual echo near the end of the 3rd reply of a split answer. It barged
    # only because each reply restarted the detector cold; the learned loss now persists across replies, so
    # this must be rejected in the trained state.
    assert not _near_end(.5773, .016, 5.28, quiet=False, cold=False)


def test_cold_double_talk():
    # Raw RMS, cleaned RMS, coherence, phase peak, full-band margin.
    for raw, clean, coherence, peak, margin in [
        (.057877, .006725, .0348, .0503, -12.68),
        (.127933, .086744, .1403, .0417, 2.65),
        (.053290, .007074, .2973, .0458, -11.52),
    ]:
        def power(rms):
            return np.array([rms**2, 0., 0.])

        # Score independently so continuity cannot mask a missed second.
        score = DoubleTalk().score(coherence, peak, power(raw), power(.08), power(clean), power(0))
        assert score["near_end"] and abs(score["margin_db"] - margin) < .02, score
        assert not _near_end(coherence, clean, margin, quiet=False, cold=True,
                             raw_rms=raw, peak=peak, unknown=True)

    # Low coherence also occurs on echo alone. A weak mic, a strong
    # render correlation or too little surviving signal rules out rescue.
    for raw, clean, coherence, peak, margin in [
        (.035991, .006532, .1975, .0736, -8.8),
        (.035991, .006532, .1975, .05, -8.8),
        (.057877, .006725, .0348, .15, -12.68),
        (.057877, .004, .0348, .05, -12.68),
    ]:
        assert not _near_end(coherence, clean, margin, quiet=False, cold=True, raw_rms=raw, peak=peak)


def test_uncancelled_call_echo():
    # First reply, no listener. Both winning bands cleared 4 dB, and
    # the second row also meets the weak-phase startup criteria.
    # Render, raw, clean, coherence, phase peak, winning margin (dB).
    for render, raw, clean, coherence, peak, margin in [
        (.0511, .0365, .0314, .147, .104, 5.51),  # 365.7 ms, 800 ms plain speech
        (.0772, .0428, .0373, .368, .058, 4.83),  # 315.7 ms, 872 ms plain speech
    ]:
        for cold in (True, False):
            assert not _near_end(coherence, clean, margin, quiet=False, cold=cold,
                                 raw_rms=raw, peak=peak)
        # Exercise the full-band startup prior independently of the
        # reported winning band. Neither rejection needs a low margin.
        score = DoubleTalk().score(coherence, peak, np.full(3, raw**2), np.full(3, render**2),
                                   np.full(3, clean**2), 0.)
        assert score["margin_db"] > 4 and not score["near_end"], score

    # Real call onset also cleared 4 dB with little cancellation.
    assert _near_end(.2189, .042672, 4.65, quiet=False, cold=True, raw_rms=.052288, peak=.0431)


def test_room_tail():
    rate = 16000
    silence = np.zeros(rate)
    voice = np.full(rate, .03)
    for gap in (0, .2, .4):
        detector = DoubleTalk()
        ref = np.full(rate, .1)
        ref[round(rate * (1 - gap)):] = 0
        # Train a known 0.5 amplitude gain, independent of lag estimation.
        _, _, *powers = _measure(ref * .5, ref, ref, rate)
        detector.score(.9, 1., *powers)
        quiet = _measure(voice, voice, silence, rate)
        first = detector.score(*quiet)
        # Integrated linear power decay for the remaining part of 400 ms.
        expected = .05 * np.sqrt(.2) * (1 - gap / .4)
        assert abs(first["predicted_residual_rms"] - max(.002, expected)) < 1e-5
        assert first["near_end"] == (gap == .4)
        second = detector.score(*quiet)
        assert second["predicted_residual_rms"] == .002 and second["near_end"]
        weak = detector.score(*_measure(voice, voice, np.full(rate, .008), rate))
        assert weak["predicted_residual_rms"] == .004 and weak["near_end"]
    assert not _near_end(0., .03, 9., quiet=True, cold=False)
    assert _near_end(.95, .03, 11., quiet=True, cold=False)


def measure(rate, reports, delay, db, rt60):
    aec = EchoCanceller(rate)
    rng = np.random.default_rng(42)
    reply = speech("charcoal", 8, rate)
    near = speech("bread", 8, rate)
    near[:5*rate] = 0
    mic = microphone(reply, near, rate, delay, db, rt60)
    t = time.thread_time()
    output = []
    accepted = 0
    for i in range(0, len(mic), rate//4):
        end = i + rate//4
        aec.feed_reference("r", reply[i:end], rate)
        if reports:
            jitter = .35 if i % (2*rate) == rate else rng.uniform(-.1, .1)
            played = max(0, end/rate - delay - jitter) * 1000
            accepted += aec.note_playback(dict(reply_id="r", at_sample=end, played_ms=played))
            assert aec.origin == 0
        output.append(aec.process(mic[i:end], (i, end)))
    if reports:
        assert accepted > len(output) // 2
    clean = np.concatenate(output)
    cpu = (time.thread_time() - t) * 1000 / 8
    echo = slice(2*rate, 5*rate)
    erle = 20*np.log10(rms(mic[echo])/rms(clean[echo]))
    talk = slice(5*rate, None)
    x, y = clean[talk], near[talk]
    lags = correlation_lags(len(x), len(y))
    correlation = correlate(x,y)[abs(lags) < rate//50].max() / (len(x)*rms(x)*rms(y))
    print(rate, reports, delay, f"ERLE {erle:.1f} dB, double-talk correlation {correlation:.3f}, CPU {cpu:.2f} ms/s")
    return erle, correlation


def test_reference():
    aec = EchoCanceller()
    wave = np.linspace(-.1, .1, 2400, dtype=np.float32)
    aec.feed_reference("r", wave)
    assert aec.note_playback(dict(reply_id="r", played_ms=50, at_sample=13200))
    assert np.array_equal(aec._render(0, 2400), wave)
    aec.cursor = 2400
    aec.feed_reference("next", -wave)
    assert np.array_equal(aec._render(2400, 4800), -wave)
    aec = EchoCanceller()
    aec.feed_reference("r", np.ones(24000))
    aec.flush()
    assert np.array_equal(aec._render(0, 24000), np.r_[np.ones(12000), np.zeros(12000)])
    for _ in range(100):
        aec.feed_reference("long", np.ones(24000))
    assert sum(len(x) for _, x in aec.chunks) <= 30 * aec.rate
    aec = EchoCanceller()
    assert len(aec.process(wave[:101], (0, 101))) == 0
    assert len(aec.process(wave[101:], (101, len(wave)))) == len(wave)


def test_frame_remainder():
    for rate in (16000, 24000):
        aec = EchoCanceller(rate)
        raw = clean = 0
        for size in (rate // 100 - 1, rate, 1):
            clean += len(aec.process(np.zeros(size, np.float32), (raw, raw + size)))
            raw += size
            assert 0 <= raw - clean == len(aec.pending) < rate // 100
        assert raw == clean


def test_nonlinear_leak():
    for rate in (16000, 24000):
        ref = speech("charcoal", 5, rate)
        for ms in (30, 55, 80):
            aec = EchoCanceller(rate)
            delay = rate * ms // 1000
            clipped = .09 * np.tanh(ref / .09)
            raw = np.pad(clipped, (delay, 0))[:len(ref)]
            # Force a loud residual with additional timing error.
            leak = np.pad(raw, (delay, 0))[:len(raw)] * 10**(-5/20)
            scores = []
            for i in range(0, len(ref), rate):
                block = slice(i, i+rate)
                aec.feed_reference("r", ref[block], rate)
                aec.process(raw[block], (i, i+rate))
                scores.append(aec.levels(leak[block], raw[block]))
            print(rate, ms, [(s["coherence"], s["margin_db"]) for s in scores])
            assert all(not s["near_end"] for s in scores)


def test_acoustics():
    for rate in (16000, 24000):
        for reports in (False, True):
            for delay, db, rt in [(.08, -6, .3), (.16, -3, .42), (.3, 0, .6)]:
                erle, corr = measure(rate, reports, delay, db, rt)
                assert erle >= 15 and corr > .45


def test_near_end_continuity():
    # Integrator bench: a follow-up spoken over a reply that then finished. Second 1 near-end (clean .085); second 2 at
    # the same level fell under the quiet-render rule and was zeroed, splitting the question. It must stay near-end.
    import numpy as np
    d = DoubleTalk()
    first = d.score(.08, .07, np.full(3, .09**2), np.full(3, .05**2), np.full(3, .0846**2), 0.)
    assert first["near_end"], first
    second = d.score(.205, .07, np.full(3, .09**2), np.full(3, .0001**2), np.full(3, .0885**2), .05**2)
    assert second["near_end"], second
    d2 = DoubleTalk()      # without the preceding speech second, a quiet-render second is judged on its own
    alone = d2.score(.205, .07, np.full(3, .09**2), np.full(3, .0001**2), np.full(3, .012**2), .05**2)
    assert not alone["near_end"], alone


if __name__ == "__main__":
    test_bench_evidence()
    test_cold_double_talk()
    test_uncancelled_call_echo()
    test_room_tail()
    test_frame_remainder()
    test_reference()
    test_nonlinear_leak()
    test_acoustics()
    test_near_end_continuity()
