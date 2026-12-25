"""CPU playback, VAD and protocol regression tests for client AEC startup."""
import asyncio

import numpy as np

from acoustics import speech, rms
from sage_realtime.conditioning import input_conditioner, supported_input
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy
from test_echo_protocol import cleaned_setting, speech_gate
from trace_harness import Scenario, Second, Service, replay

RATE = 24000


def test_warmup():
    samples = speech("bread", 1, 16000)
    for duration in (0, 3000):
        interrupt = InterruptionPolicy(Policy(echo_warmup_ms=duration))
        gate = speech_gate()
        for i in range(6):
            audio, evidence, near = interrupt.prepare(samples, dict(aec=False), True)
            _, _, _, barged = interrupt.gate(audio, gate(audio), playing=True, near_end=near,
                                             generating=True, barge_in=True, echo_guard_rms=.015)
            assert barged == (i*1000 >= duration)
            if i*1000 < duration:
                assert not audio.any() and near is False
                assert evidence["warmup"] and evidence["warmup_played_ms"] == i*1000
            else:
                assert audio is samples and near is None
                if duration and i*1000 == duration:
                    assert evidence == dict(aec=False, warmup=False, warmup_played_ms=duration)
                else:
                    assert evidence == dict(aec=False)


async def short_reply(reports):
    policy = Policy()
    c = input_conditioner(RATE, "cancelled", policy=policy)
    interrupt = InterruptionPolicy(policy)
    reply = speech("charcoal", 1)
    await c.feed_reply("short", reply)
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
        audio, evidence, _ = interrupt.prepare(x, levels, playing)
        assert playing == (end == 1)
        assert bool(evidence.get("warmup")) == (end <= 2)
        heard.append(rms(audio) > .01)
    assert heard == [False, False, True, True]

    # The hangover and the gap between replies do not consume playback time.
    for elapsed in (1000, 2000):
        audio, evidence, near = interrupt.prepare(x, levels, True)
        assert evidence["warmup_played_ms"] == elapsed and near is False and not audio.any()


def test_playback_timing():
    for reports in (False, True):
        asyncio.run(short_reply(reports))


def test_reset():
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
        assert [e.get("warmup") for e in units] == [None, True, False, True, True, False, None]
        assert [u["warmup_played_ms"] for u in units[3:6]] == [0, 0, 1000]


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
        assert events[0]["session"]["sage"]["input"]["echo_warmup_ms"] == 4000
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
