"""CPU playback, VAD and protocol regression tests for client AEC startup."""
import asyncio

import numpy as np

from acoustics import speech, rms
from sage_bench.acoustics import Microphone
from sage_realtime.conditioning import input_conditioner, supported_input
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy
from test_echo_protocol import cleaned_setting, speech_gate
from trace_harness import Scenario, Second, Service, replay

RATE = 24000


async def two_replies():
    policy = Policy()
    c = input_conditioner(RATE, "cancelled", policy=policy)
    interrupt = InterruptionPolicy(policy)
    gate = speech_gate()
    room = Microphone("converging", delay=.35)
    ref = speech("charcoal", 6)
    voice = speech("bread", 1)
    silence = np.zeros_like(voice)

    async def step(block, near, played=None):
        if played is not None:
            assert await c.note_playback(dict(reply_id=c.playback.reply_id, played_ms=played,
                                              at_sample=c.playback.cursor + RATE))
        mic = room.mix(block, near, played_samples=RATE if played is not None else 0)
        await c.append(mic.astype(np.float32))
        x, levels = await anext(c.seconds())
        playing = bool((await c.snapshot()).playing)
        audio, evidence, near_end = interrupt.prepare(x, levels, playing)
        chunk, _, _, cut = interrupt.gate(audio, gate(audio), playing=playing, near_end=near_end,
                                          generating=True, barge_in=True, echo_guard_rms=.015)
        if evidence.get("warmup"):
            assert not cut and not audio.any() and not chunk.any() and near_end is False
        return evidence, cut, audio, mic

    await c.feed_reply("short", ref[:RATE])
    e, _, _, leak = await step(ref[:RATE], silence, 1000)
    assert e["warmup"] and e["warmup_played_ms"] == 0 and rms(leak) > .02
    # A repeated final playhead is not fresh audio.
    assert await c.note_playback(dict(reply_id="short", played_ms=1000, at_sample=2*RATE))
    e, _, audio, _ = await step(silence, voice)
    assert "warmup" not in e and rms(audio) > .02
    await c.feed_reply("long", ref[RATE:])
    for i, block in enumerate(np.split(ref[RATE:5*RATE], 4)):
        e, cut, audio, mic = await step(block, voice if i in (1, 3) else silence, (i+1)*1000)
        if i < 2:
            assert e["warmup"] and e["warmup_played_ms"] == (i+1)*1000
        elif i == 2:
            assert e["warmup"] is False and not cut and rms(mic) < .001
        else:
            assert cut
            assert "warmup" not in e and rms(audio) > .02
    room.restart()
    assert rms(room.mix(ref[:RATE], silence)) > .02


async def passthrough():
    # Even an exact copy of the reply passes through after warm-up.
    block = speech("charcoal", 1)
    for duration in (0, 3000):
        c = input_conditioner(RATE, "cancelled", echo_warmup_ms=duration)
        await c.feed_reply("reply", np.tile(block, 6))
        for i in range(6):
            assert await c.note_playback(dict(reply_id="reply", played_ms=i*1000, at_sample=i*RATE))
            await c.append(block)
            samples, levels = await anext(c.seconds())
            audio, evidence, near = InterruptionPolicy(Policy()).prepare(samples, levels, True)
            if i*1000 >= duration:
                assert audio is samples and near is None and not evidence["aec"]
                if not duration:
                    assert "warmup" not in evidence and "warmup_played_ms" not in evidence
            else:
                assert not audio.any() and near is False


async def short_reply(reports):
    # Even an extended estimate grace must not mask speech after a confirmed drain.
    policy = Policy(playback_grace_s=2) if reports else Policy()
    c = input_conditioner(RATE, "cancelled", policy=policy)
    interrupt = InterruptionPolicy(policy)
    reply = speech("charcoal", 1)
    await c.feed_reply("short", reply, play_until=1.2)
    # Echo from 0.2 to 1.2 s. Speech starts at 1.1 s and continues.
    mic = np.zeros(4 * RATE, np.float32)
    mic[RATE//5:RATE+RATE//5] = reply
    mic[11*RATE//10:] += speech("bread", 2.9)
    heard = []
    for end, block in enumerate(np.split(mic, 4), 1):
        if reports and end <= 2:
            assert await c.note_playback(dict(reply_id="short", played_ms=min(1000, end*1000-200),
                                              at_sample=min(end*RATE, 6*RATE//5)))
        await c.append(block)
        x, levels = await anext(c.seconds())
        playing = interrupt.playing(await c.snapshot(), end, 1.2)
        audio, _, _ = interrupt.prepare(x, levels, playing)
        heard.append(rms(audio) > .01)
    assert heard == [False, False, True, True]


async def stalled_reports():
    c = input_conditioner(RATE, "cancelled")
    block = speech("charcoal", 1)
    await c.feed_reply("stall", np.tile(block, 5))
    for i in range(9):
        if i <= 5:
            assert await c.note_playback(dict(reply_id="stall", played_ms=0, queued_ms=5000, at_sample=i*RATE))
        await c.append(block)
        _, levels = await anext(c.seconds())
        evidence = levels(True)
        assert evidence["warmup"] == (i < 8)
        assert evidence["warmup_played_ms"] == (0 if i < 7 else (i-5)*1000)


def test_playback_timing():
    asyncio.run(stalled_reports())
    for reports in (False, True):
        asyncio.run(short_reply(reports))


def test_warmup():
    asyncio.run(two_replies())
    asyncio.run(passthrough())


async def reported_progress():
    c = input_conditioner(RATE, "cancelled")
    block = speech("charcoal", 1)
    await c.feed_reply("a", np.tile(block, 9))
    for i, played in enumerate((100, 250, 250, 400)):
        assert await c.note_playback(dict(reply_id="a", played_ms=played, at_sample=i*RATE))
        await c.append(block)
        _, levels = await anext(c.seconds())
        assert levels(True)["warmup_played_ms"] == played
    await c.flush()
    await c.feed_reply("b", np.tile(block, 6))
    assert await c.note_playback(dict(reply_id="a", played_ms=500, at_sample=4*RATE))
    for i, expected in enumerate((500, 1500, 0, 1000)):
        if i == 2:
            await c.reset_input()
        assert await c.note_playback(dict(reply_id="b", played_ms=(i+1)*1000, at_sample=(i+5)*RATE))
        await c.append(block)
        _, levels = await anext(c.seconds())
        assert levels(True)["warmup_played_ms"] == expected


def test_reset():
    asyncio.run(reported_progress())
    for endpoint in ("/ws", "/v1/realtime"):
        reset = dict(type="input.reset", event_id="route", reason="route change")
        steps = [Second("speak", "Reply", audio=speech("charcoal", 7), speech_done=False),
                 Second(), Second(), Second(controls=(reset,)),
                 Second(controls=(dict(reset, event_id="route-2"),)), Second(), Second()]
        events = replay(Scenario(steps, assists="client"), endpoint,
                        cfg=dict(Service.cfg, echo_warmup_ms=700))
        commands = [e["status"] for e in events if e["type"] == "sage.command"]
        assert commands == ["applied", "applied"]
        units = [e["evidence"] for e in events if e["type"] in ("unit", "sage.unit")]
        assert [e.get("warmup") for e in units] == [None, True, False, True, True, True, False]
        assert [u["warmup_played_ms"] for u in units[3:]] == [0, 0, 0, 1000]


def test_tail_and_cancel():
    for command, cause in ((None, None), (dict(type="response.cancel"), "response_cancel"),
                           (dict(type="cancel", target="item_1"), "sage_cancel"),
                           (dict(type="mute", on=True), "mute")):
        steps = [Second("speak", "Reply", audio=speech("charcoal", 4), end_of_turn=True, speech_done=False),
                 Second(user_speaking=True, plain_ms=800, controls=(command,) if command else ())]
        events = replay(Scenario(steps, assists="client"), "/v1/realtime")
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        assert done.get("cause") == cause
        if not command:
            assert done["reason"] == "completed"
            assert [e for e in events if e["type"] == "sage.unit"][-1]["evidence"]["warmup"]


def test_settings_and_raw():
    assert Policy(echo_warmup_ms=60000).echo_warmup_ms == 60000
    for invalid in (-1, 60001, 3.0, True, "3"):
        with np.testing.assert_raises(ValueError):
            Policy(echo_warmup_ms=invalid)
    for mode in ("raw", "cancelled"):
        assert supported_input(dict(echo=mode, echo_warmup_ms=60000), realtime=True)
        for value in (-1, .5, True, "3", None, 60001):
            assert not supported_input(dict(echo=mode, echo_warmup_ms=value), realtime=True)

    def run(mode, **options):
        setting = cleaned_setting(mode, False, **options)
        steps = [Second("speak", "Reply", audio=speech("charcoal", 3), controls=(setting,)),
                 Second(controls=(dict(type="input.reset"),)), Second()]
        events = replay(Scenario(steps, assists="client"), "/v1/realtime")
        assert "echo_warmup" in events[0]["session"]["sage"]["capabilities"]
        assert events[0]["session"]["sage"]["input"]["echo_warmup_ms"] == 3000
        assert [e["status"] for e in events if e["type"] == "sage.command"] == ["applied"]
        settings = [e["session"]["sage"]["input"] for e in events if e["type"] == "session.updated"]
        assert settings[-1]["echo_warmup_ms"] == 0
        assert all("warmup" not in e.get("evidence", {}) for e in events)
        return events

    assert run("raw") == run("raw", echo_warmup_ms=9000)
    run("cancelled", echo_warmup_ms=0)


if __name__ == "__main__":
    test_playback_timing()
    test_warmup()
    test_reset()
    test_tail_and_cancel()
    test_settings_and_raw()
