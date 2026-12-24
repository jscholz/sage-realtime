"""CPU-only capture, evidence and cost of checking a cancelled microphone."""
import asyncio
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from acoustics import microphone, rms, speech
from sage_realtime import echo
from sage_realtime.conditioning import input_conditioner, PassthroughConditioner
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy


async def clean(rate):
    ref = speech("charcoal", 4, rate)
    near = speech("bread", 4, rate)
    near[:rate] = ref[:rate] * .001
    with patch.object(echo, "available", return_value=False):
        assert isinstance(input_conditioner(rate, "cancelled"), PassthroughConditioner)
    plain = input_conditioner(rate, "cancelled", echo_verify=False)
    assert isinstance(plain, PassthroughConditioner)
    checked = input_conditioner(rate, "cancelled")
    for c in (checked, plain):
        await c.feed_reply("r", ref, rate)
    for part in np.split(near, [17, rate + 71, 2*rate - 1]):
        results = []
        for c in (checked, plain):
            observed, events = await c.append(part)
            assert not events and observed.tobytes() == part.tobytes()
            results.append([(x.tobytes(), f(True) if callable(f) else f) async for x, f in c.seconds()])
            assert not c.take_events()
        assert results[0] == results[1]


async def room(rate, delay, gain, reports):
    ref = speech("charcoal", 9, rate)
    mic = microphone(ref, np.zeros_like(ref), rate, delay=delay, gain=gain)
    c = input_conditioner(rate, "cancelled")
    interruption = InterruptionPolicy(Policy())
    await c.feed_reply("r", ref[:3*rate], rate)
    changes = []
    for i, part in enumerate(np.split(mic, 9)):
        if i == 3:
            assert not changes
            await c.feed_reply("next", ref[3*rate:], rate)
        if reports:
            assert await c.note_playback(dict(reply_id="r" if i < 3 else "next", at_sample=i*rate,
                                             played_ms=max(0, (i-(3 if i >= 3 else 0)-delay)*1000), queued_ms=(9-i)*1000))
        observed, _ = await c.append(part)
        x, levels = await anext(c.seconds())
        playing = interruption.playing(await c.snapshot(), i+1, 9)
        gated, evidence, near = interruption.prepare(x, levels, playing)
        assert near is False and not gated.any(), (rate, delay, gain, i, evidence)
        if not changes:
            assert observed.tobytes() == part.tobytes() and not evidence["aec"]
        else:
            assert evidence["aec"]
        changes.extend(c.take_events())
    change, = changes
    assert change["evidence"]["hits"] == 4 and change["to"] == "raw"
    assert rms(observed) < .3*rms(part)


async def reflected_startup():
    # A strong late reflection falls outside the detector's 40 ms windows.
    # The direct path is clear, but coherence is too low to train mic loss.
    rate = 24000
    step = rate // 10
    policy = Policy()
    c = input_conditioner(rate, "cancelled", policy=policy)
    rng = np.random.default_rng(42)
    ref = rng.normal(0, .08, 3 * rate).astype(np.float32)
    direct = np.pad(ref, (int(.316 * rate), 0))[:len(ref)]
    mic = .4 * direct + .32 * np.pad(direct, (int(.06 * rate), 0))[:len(ref)]
    changes = []
    bursts = {0: 0, 9: rate, 20: 2 * rate}
    for i, block in enumerate(np.split(mic, 30)):
        rid = "one" if i < 20 else "two"
        if i in bursts:
            start = bursts[i]
            await c.feed_reply(rid, ref[start:start + rate])
        assert await c.note_playback(dict(reply_id=rid, played_ms=(i % 20) * 100,
                                          at_sample=i * step + (-1)**i * 240, queued_ms=200))
        await c.append(block)
        async for samples, resolve in c.seconds():
            playing = (await c.snapshot()).playing
            audio, e, near = InterruptionPolicy(policy).prepare(samples, resolve, playing)
            assert .5 < e["coherence"] < policy.near_cold_train_coherence
            assert e["echo_delay_confidence"] and c.playback.detector.mic_loss is None
            assert abs(e["estimated_echo_rms"] - e["raw_rms"] * np.sqrt(e["coherence"])) < 1e-5
            assert near is False and not audio.any()
            changes.extend(c.take_events())
            assert bool(changes) == (rid == "two")
    change, = changes
    assert change["to"] == "raw" and change["evidence"]["hits"] == 3


async def verification_limits():
    rate = 16000
    ref = speech("charcoal", 2, rate)
    # A coherent level jump isolates the margin check even when the
    # double-talk detector continues to classify the signal as echo.
    for gain, policy, expected in (
        (.12, Policy(), (False, False)),
        (.12, Policy(echo_verify_min_rms=.005), (True, False)),
        (.3, Policy(), (True, False)),
        (.3, Policy(echo_verify_margin_db=9), (True, True)),
    ):
        c = input_conditioner(rate, "cancelled", policy=policy)
        await c.feed_reply("one", ref, rate)
        for part, scale, silence in zip(np.split(ref, 2), (gain, .7), expected):
            mic = part * scale
            await c.append(mic)
            x, levels = await anext(c.seconds())
            audio, evidence, near = InterruptionPolicy(policy).prepare(x, levels, True)
            assert abs(evidence["estimated_echo_rms"] - gain*rms(part)) < 1e-5
            assert abs(evidence["mic_margin_db"] - 20*np.log10(scale/gain)) < .01
            if silence:
                assert near is False and not audio.any()
            else:
                assert near is None
                np.testing.assert_array_equal(audio, mic)
        assert len(c.hits) == (sum(expected) if gain == .3 else 0)


async def window():
    rate = 24000
    policy = Policy(echo_verify_hits=2, echo_verify_window_s=3)
    c = input_conditioner(rate, "cancelled", policy=policy)
    ref = speech("charcoal", 6)
    for i, part in enumerate(np.split(ref, 6)):
        # The first reply expires at i=3. Two hits on the second reply
        # alone cannot switch modes, even though the count is met.
        await c.feed_reply("first" if i < 3 else "second" if i < 5 else "third", part)
        await c.append(part)
        _, resolve = await anext(c.seconds())
        evidence = resolve(i not in (1, 2))
        if i in (1, 2):
            assert evidence == echo.levels(part)
        assert bool(c.take_events()) == (i == 5)


async def fragmented_switch():
    rate = 24000
    ref = speech("charcoal", 3)
    c = input_conditioner(rate, "cancelled", policy=Policy(echo_verify_replies=1, echo_verify_hits=1))
    await c.feed_reply("r", ref)
    start = rate + 117
    first, events = await c.append(ref[:start])
    assert len(first) == start and not events
    _, resolve = await anext(c.seconds())
    assert resolve(True)["near_end"] is False
    assert len(c.take_events()) == 1
    second, events = await c.append(ref[start:])
    assert len(first) + len(second) == len(ref)
    assert not events and not await c.close()


async def converged(rate):
    ref = speech("charcoal", 5, rate)
    c = input_conditioner(rate, "cancelled")
    plain = input_conditioner(rate, "cancelled", echo_verify=False)
    policy = InterruptionPolicy(Policy())
    for path in (c, plain):
        await path.feed_reply("first", ref, rate)
    leak = microphone(ref, np.zeros(4*rate), rate)
    for part in np.split(leak, 4):
        for path in (c, plain):
            await path.append(part)
            x, levels = await anext(path.seconds())
            policy.prepare(x, levels, True)
            assert not path.take_events()
    assert c.playback.confidence and len(c.hits) == 4
    voice = speech("bread", 1, rate)
    outputs = []
    for path in (c, plain):
        observed, _ = await path.append(voice)
        np.testing.assert_array_equal(observed, voice)
        x, levels = await anext(path.seconds())
        audio, evidence, near = policy.prepare(x, levels, True)
        assert near is None and not path.take_events()
        if path is c:
            assert evidence["near_end"] is True
        outputs.append(audio)
        for level, ms, expected in ((.012, 300, False), (.019, 300, False),
                                    (.03, 199, False), (.03, 200, True)):
            wave = audio * (level / rms(audio))
            vad = SimpleNamespace(audio=wave, speech=True, probability=1., longest_ms=ms,
                                  plain_probability=1., plain_ms=ms)
            chunk, _, _, cut = policy.gate(wave, vad, playing=True, near_end=near,
                                          generating=True, barge_in=True, echo_guard_rms=.015)
            assert cut == expected and bool(chunk.any()) == (level >= .015)
    np.testing.assert_array_equal(*outputs)


async def cost(rate):
    # Include capture, render, resampling and deferred scoring in both timings.
    seconds = 60
    ref = speech("charcoal", seconds, rate)
    mic = microphone(ref, np.zeros_like(ref), rate, delay=.36)
    times = []
    for verify in (False, True):
        c = input_conditioner(rate, "cancelled", policy=Policy(echo_verify_hits=seconds+1,
                                                               echo_verify_window_s=seconds+1), echo_verify=verify)
        start = process_time()
        for i in range(0, len(ref), rate//10):
            block = slice(i, i+rate//10)
            await c.feed_reply("r", ref[block], rate)
            await c.append(mic[block])
            async for _, levels in c.seconds():
                if callable(levels):
                    levels(True)
                assert not c.take_events()
        times.append(1000*(process_time()-start)/seconds)
    print(f"{rate} Hz CPU ms/audio s: passthrough {times[0]:.2f}, verifying {times[1]:.2f}, extra {times[1]-times[0]:.2f}")


def test_verify():
    asyncio.run(reflected_startup())
    asyncio.run(verification_limits())
    asyncio.run(window())
    asyncio.run(fragmented_switch())
    for rate in (16000, 24000):
        asyncio.run(clean(rate))
        asyncio.run(converged(rate))
        for delay, gain in ((.1, .45), (.3, .75), (.5, 1.2)):
            for reports in (False, True):
                asyncio.run(room(rate, delay, gain, reports))


if __name__ == "__main__":
    test_verify()
    for rate in (16000, 24000):
        asyncio.run(cost(rate))
