"""CPU capture contracts at both negotiated rates and on both sockets."""
import asyncio
import base64
from unittest.mock import patch

import numpy as np

from trace_harness import Scenario, Second, replay
from sage_realtime import echo
from sage_realtime.conditioning import input_conditioner


async def fragmented(rate, mode, cleaned=None):
    conditioner = input_conditioner(rate, mode, cleaned)
    mic = np.linspace(-.05, .05, 2 * rate + 117, dtype=np.float32)
    await conditioner.feed_reply("r", np.zeros(72000, np.float32))
    report = dict(reply_id="r", at_sample=rate, played_ms=800)
    events, seconds, observed = [], [], []
    for part in np.split(mic, [1, 239, 491, rate - 1, rate, rate + 7]):
        samples, batch = await conditioner.append(part)
        events.extend(batch)
        observed.append(samples)
        async for second, levels in conditioner.seconds():
            assert second.shape == (16000,)
            seconds.append(levels(True) if callable(levels) else levels)
        if len(observed) == 5:
            assert await conditioner.note_playback(report)
            assert not await conditioner.note_playback(dict(report, at_sample=rate-1))
            assert not await conditioner.note_playback(dict(report, played_ms=700))
            state = await conditioner.snapshot()
            assert state.playing and state.remaining == 2.2
    assert len(seconds) == 2 and all(s["aec"] == (mode == "raw") for s in seconds)
    if mode == "cancelled":
        np.testing.assert_array_equal(np.concatenate(observed), mic)
    if not cleaned:
        await conditioner.append(np.zeros(rate, np.float32))
        assert (await conditioner.snapshot()).playing is None
        assert await conditioner.note_playback(dict(report, at_sample=3*rate, played_ms=400))
    await conditioner.flush()
    assert not (await conditioner.snapshot()).offsets
    events.extend(await conditioner.close())
    cursor = 0
    for event in events:
        start, end = event["client_samples"]
        assert start == cursor and end > start
        assert len(base64.b64decode(event["audio"])) == 2 * (end - start)
        cursor = end
    assert cursor == (len(mic) if cleaned else 0)


def test_contract():
    for rate in (16000, 24000):
        with patch.object(echo, "available", return_value=False), patch.object(echo, "EchoCanceller") as native:
            asyncio.run(fragmented(rate, "cancelled"))
            native.assert_not_called()
        asyncio.run(fragmented(rate, "cancelled"))
        asyncio.run(fragmented(rate, "raw"))
    for cleaned in (True, "linear", "aec3"):
        asyncio.run(fragmented(24000, "raw", cleaned))


def test_adapters():
    for path, rate in (("/ws", 16000), ("/v1/realtime", 24000)):
        for case in ("cancelled", "failure", "short"):
            mode = "cancelled" if case == "cancelled" else "raw"
            setting = dict(type="session.update", session=dict(sage=dict(input=dict(echo=mode, echo_verify=False))))
            mic = np.full(rate, .05, np.float32)
            steps = [Second(mic=mic, controls=(setting,)), Second(mic=mic), Second(mic=mic)]
            trailing = ()
            if case == "short":
                # One lost frame means the third append completes the second model unit.
                steps.pop()
                steps[1].delay = .1
                if path == "/ws":
                    extra = dict(type="audio", seq=3, data=base64.b64encode(mic.tobytes()).decode())
                else:
                    pcm = (mic * 32767).astype("<i2")
                    extra = dict(type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())
                trailing = (extra,)
            process = echo.EchoCanceller.process

            def capture(self, samples, span):
                clean = process(self, samples, span)
                if case == "failure":
                    raise RuntimeError("native processing failed")
                return clean[:-rate // 100] if span[0] == 0 else clean

            guard = (patch.object(echo.EchoCanceller, "__init__", side_effect=AssertionError)
                     if mode == "cancelled" else patch.object(echo.EchoCanceller, "process", capture))
            with guard as native:
                events = replay(Scenario(steps, assists="client", trailing=trailing), path)
                if mode == "cancelled":
                    native.assert_not_called()
            assert not any(e["type"] == "error" for e in events)
            units = [e for e in events if e["type"] in ("unit", "sage.unit")]
            assert len(units) == (2 if case == "short" else 3)
            for i, unit in enumerate(units):
                assert unit["client_samples"] == [rate*i, rate*(i+1)]
                evidence = unit["evidence"]
                assert evidence["aec"] == (mode == "raw")
                if case == "failure":
                    assert evidence["clean_rms"] == evidence["raw_rms"] > .049


def test_reported_tail():
    for path, rate in (("/ws", 16000), ("/v1/realtime", 24000)):
        for mode in ("cancelled", "raw"):
            setting = dict(type="session.update", session=dict(sage=dict(input=dict(echo=mode))))
            report = dict(type="sage.playback", reply_id="item_1", played_ms=500, at_sample=2*rate)
            steps = [Second("speak", "Done", end_of_turn=True, audio=(.1,) * 48000, controls=(setting,)),
                     Second(controls=(report, dict(report, at_sample=rate), dict(report, played_ms=400))),
                     Second(), Second(), Second(controls=(dict(report, at_sample=5*rate, played_ms=400),))]
            events = replay(Scenario(steps, assists="client"), path)
            units = [e for e in events if e["type"] in ("unit", "sage.unit")]
            done, = [e for e in events if e["type"] == "sage.reply.done"]
            assert done["last_seq"] == 1 and done["reason"] == "completed"
            tail = units[1]["evidence"]
            assert tail["playing"] and tail["playout_offset_reports"] == 1
            assert tail["playout_offset_ms"] == 500
            assert units[3]["evidence"]["playing_source"] == "estimate"
            assert units[4]["evidence"]["playout_offset_reports"] == 2


if __name__ == "__main__":
    test_contract()
    test_adapters()
    test_reported_tail()
