"""CPU-only capture, evidence and cost of checking a cancelled microphone."""
import asyncio
from time import process_time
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
    await c.feed_reply("r", ref, rate)
    changes = []
    for i, part in enumerate(np.split(mic, 9)):
        if reports:
            assert await c.note_playback(dict(reply_id="r", at_sample=i*rate,
                                             played_ms=max(0, (i-delay)*1000), queued_ms=(9-i)*1000))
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
    assert change["evidence"]["hits"] == 3 and change["to"] == "raw"
    assert rms(observed) < .3*rms(part)


async def window():
    rate = 24000
    policy = Policy(echo_verify_hits=2, echo_verify_window_s=3)
    c = input_conditioner(rate, "cancelled", policy=policy)
    ref = speech("charcoal", 6)
    await c.feed_reply("r", ref)
    for i, part in enumerate(np.split(ref, 6)):
        await c.append(part)
        _, resolve = await anext(c.seconds())
        evidence = resolve(i not in (1, 2))
        if i in (1, 2):
            assert evidence == echo.levels(part)
        assert bool(c.take_events()) == (i == 4)


async def fragmented_switch():
    rate = 24000
    ref = speech("charcoal", 3)
    for stream in ("linear", "aec3"):
        c = input_conditioner(rate, "cancelled", stream, policy=Policy(echo_verify_hits=1))
        await c.feed_reply("r", ref)
        start = rate + 117
        first, events = await c.append(ref[:start])
        assert len(first) == start and not events
        _, resolve = await anext(c.seconds())
        assert resolve(True)["near_end"] is False
        assert len(c.take_events()) == 1
        second, events = await c.append(ref[start:])
        assert len(first) + len(second) == len(ref)
        events.extend(await c.close())
        for event in events:
            assert not event.get("gap") and event["client_samples"][0] == start
            start = event["client_samples"][1]
        assert start == len(ref)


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
    asyncio.run(window())
    asyncio.run(fragmented_switch())
    for rate in (16000, 24000):
        asyncio.run(clean(rate))
        for delay, gain in ((.1, .45), (.3, .75), (.5, 1.2)):
            for reports in (False, True):
                asyncio.run(room(rate, delay, gain, reports))


if __name__ == "__main__":
    test_verify()
    for rate in (16000, 24000):
        asyncio.run(cost(rate))
