"""Synthetic mic upload lag, with independent speech between two replies."""
from time import thread_time

import numpy as np

from acoustics import microphone, rms, speech
from sage_realtime.echo import EchoCanceller, Playback

RATE = 24000


def test_report_evidence():
    # Use samples equal to milliseconds to check placement and signed offsets.
    clock = Playback(1000)
    pcm = np.zeros(2000)
    clock.feed_reference("short", pcm, 1000)
    for i, lag in enumerate([3000, 800, 960, 800, 800, 800, 4000, 4000, 4000]):
        rid = clock.reply_id
        sent = clock.cursor
        origin = clock.origin
        clock.cursor += 6000
        for played, jitter in zip((500, 1000, 1500), (150, -150, 0)):
            if not i and played == 1500:
                break
            assert clock.note_playback(dict(reply_id=rid, played_ms=played, at_sample=sent + lag + played + jitter))
        assert not clock.note_playback(dict(reply_id=rid, played_ms=0, at_sample=sent))
        assert clock.offset_evidence(rid) == dict(playout_offset_ms=sent + lag - origin,
                                                  playout_offset_reports=3 if i else 2)
        clock.feed_reference(rid, pcm, 1000)
        assert clock.origin == origin
        clock.feed_reference(str(i), pcm, 1000)
        assert not clock.offset_evidence(str(i))
        assert clock.origin == clock.cursor


def test_audio_delay():
    ref = speech("charcoal", 8)
    voice = speech("bread", 1, offset=1.9)
    for delay in (100, 300, 530, 800, 1200):
        aec = EchoCanceller(RATE)
        mic = microphone(ref, np.zeros_like(ref), delay=delay / 1000)
        lock = None
        reductions = []
        cpu = 0.
        for i, raw in enumerate(np.split(mic, 8)):
            if i >= 6:
                db = (0, -5)[i - 6]
                raw = raw + voice * (rms(raw) / rms(voice) * 10**(db / 20))
            aec.feed_reference("first", ref[i*RATE:(i+1)*RATE])
            assert aec.origin == 0
            clean = aec.process(raw, (i*RATE, (i+1)*RATE))
            start = thread_time()
            score = aec.levels(clean, raw)
            cpu += thread_time() - start
            if score["echo_delay_confidence"]:
                lock = lock or i + 1
                assert abs(score["echo_delay_ms"] - delay) < 1, score
            assert score["near_end"] == (i >= 6), (delay, i, score)
            if 3 <= i < 6:
                reductions.append(20*np.log10(rms(raw)/rms(clean)))
        assert lock and lock <= 3
        print(f"{delay} ms lock {lock}s, worst ERLE {min(reductions):.1f} dB, scoring {cpu*1000/8:.2f} ms/s")
        assert min(reductions) >= 15
        aec.feed_reference("next", ref)
        assert abs(aec.shift - max(0, delay-160)*24) < 24
        assert aec.note_playback(dict(reply_id="next", at_sample=aec.cursor+24*541, played_ms=500))
        assert aec.offset_evidence("next")["playout_offset_ms"] == 41


def test_stability():
    rng = np.random.default_rng(7)
    aec = EchoCanceller(RATE)
    ref = rng.normal(0, .06, 10*RATE).astype(np.float32)
    aec.feed_reference("first", ref)
    for i, jitter in enumerate([0, -20, 20, 10, -15, 300, 20, -20, 5, 0]):
        lag = (530+jitter)*24
        raw = np.pad(ref, (lag, 0))[i*RATE:(i+1)*RATE] * .5
        clean = aec.process(raw, (i*RATE, (i+1)*RATE))
        score = aec.levels(clean, raw)
        assert score["echo_delay_ms"] == 530, score
        assert aec.origin == 0 and aec.shift == 0

    # A route change can put the echo ahead of the placed AEC reference.
    # The measurement must still recover the absolute delay.
    adapted = aec.apm
    aec.feed_reference("second", ref[:4*RATE])
    assert aec.shift == 370*24 and aec.apm is adapted
    mic = np.pad(ref, (RATE//10, 0))[:4*RATE] * .5
    for raw in np.split(mic, 4):
        clean = aec.process(raw, (aec.cursor, aec.cursor + RATE))
        score = aec.levels(clean, raw)
    assert score["echo_delay_ms"] == 100 and aec.shift == 370*24
    aec.feed_reference("third", ref)
    assert aec.shift == 0 and aec.apm is not adapted


def test_first_reply_delay_step():
    # Moving the acoustic estimate across the 40 ms deadband does not
    # move the first reply or reset AEC3 below the long-path threshold.
    aec = EchoCanceller(RATE)
    ref = np.random.default_rng(12).normal(0, .06, 7*RATE).astype(np.float32)
    aec.feed_reference("first", ref)
    original = aec.apm
    for i, delay in enumerate([316]*4 + [366]*3):
        span = slice(i*RATE, (i+1)*RATE)
        raw = np.pad(ref, (delay*24, 0))[span] * .6
        clean = aec.process(raw, (span.start, span.stop))
        score = aec.levels(clean, raw)
        assert score["echo_delay_ms"] == (316 if i < 6 else 366)
        assert aec.apm is original and aec.tap == aec.shift == 0
        assert score["coherence"] > .99 and not score["near_end"], score


def test_search_bounds():
    # Several seconds may arrive in one append. Exclude future render
    # samples when scoring each second, including at either search limit.
    ref = np.random.default_rng(13).normal(0, .04, 3*RATE).astype(np.float32)
    for delay in (0, 1500):
        aec = EchoCanceller(RATE)
        aec.feed_reference("reply", ref)
        mic = np.pad(ref, (delay*24, 0))[:len(ref)]
        clean = aec.process(mic, (0, len(mic)))
        for i in range(3):
            span = slice(i*RATE, (i+1)*RATE)
            score = aec.levels(clean[span], mic[span], len(mic)-span.stop)
            assert not score["near_end"]
            assert score["echo_delay_ms"] == (None if delay and not i else delay)


def test_unknown():
    rng = np.random.default_rng(42)
    aec = EchoCanceller(RATE)
    for i in range(3):
        far, raw = rng.normal(0, .03, (2, RATE)).astype(np.float32)
        aec.feed_reference("first", far)
        aec.process(raw, (i*RATE, (i+1)*RATE))
        score = aec.levels(raw, raw)
        assert score["echo_delay_ms"] is None and score["echo_delay_confidence"] == 0
        assert score["margin_db"] > 4 and not score["near_end"], score


def run(lag, reports):
    aec = EchoCanceller(RATE)

    def capture(block):
        return aec.process(block, (aec.cursor, aec.cursor + len(block)))

    def reply(rid, name, seconds):
        ref = speech(name, seconds, RATE)
        aec.feed_reference(rid, ref)
        # 100 ms to playout plus 20 ms from speaker to capture.
        echo = microphone(ref, np.zeros_like(ref), delay=.12)
        return np.pad(echo, (lag * RATE // 1000, 0))

    first = reply("first", "charcoal", 5)
    blocks = []
    for i in range(0, len(first), RATE // 10):
        clean = capture(first[i:i + RATE // 10])
        blocks.append(clean)
        if len(blocks) == 10:
            aec.levels(np.concatenate(blocks), first[aec.cursor-RATE:aec.cursor])
            blocks.clear()
        played = aec.cursor * 1000 // RATE - lag - 100
        if reports and 0 <= played and played % 500 == 0:
            jitter = (150, -120, 30, -150, 80, -30, 100, -80, 20, -10)[played // 500]
            assert aec.note_playback(dict(reply_id="first", played_ms=played,
                                          at_sample=aec.cursor + jitter * RATE // 1000))

    for block in np.split(speech("plain", 20), 20):
        capture(block)

    result = reply("result", "charcoal", 8)
    start = lag * RATE // 1000
    capture(result[:start])
    output = []
    for i, raw in enumerate(np.split(result[start:], 8)):
        if i >= 6:
            voice = speech("bread", 1)
            db = (0, -5)[i - 6]
            raw = raw + voice * (rms(raw) / rms(voice) * 10**(db / 20))
        clean = capture(raw)
        score = aec.levels(clean, raw)
        if reports:
            assert score["near_end"] == (i >= 6), (lag, i, score)
        if i < 6:
            output.append(clean)
            if reports:
                erle = 20 * np.log10(rms(raw) / rms(clean))
                assert erle >= 15, (lag, i, erle)
    return 20 * np.log10(rms(result[start:start + 6 * RATE]) / rms(np.concatenate(output)))


def test_upload_lag():
    # The simulated path adds another 120 ms to the upload lag.
    for lag in (0, 300, 800, 1350):
        before = run(lag, False)
        after = run(lag, True)
        print(f"{lag} ms ERLE {before:.2f} -> {after:.2f} dB")
        assert after >= 15
        assert before == after


if __name__ == "__main__":
    test_report_evidence()
    test_audio_delay()
    test_stability()
    test_first_reply_delay_step()
    test_search_bounds()
    test_unknown()
    test_upload_lag()
