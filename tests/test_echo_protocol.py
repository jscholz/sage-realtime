"""CPU websocket replay with the real Silero gate and scripted generation."""
import asyncio
import base64
import json
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from acoustics import speech, microphone, rms
from trace_harness import Scenario, Second, Service, Session, Socket, replay, engine
from sage_assist import Assist
from sage_realtime.gate import InputGate
from sage_realtime.echo import EchoCanceller, LinearEcho, Playback


def update(mode, **extra):
    return dict(type="session.update", session=dict(sage=dict(input=dict(echo=mode), **extra)))


def test_settings():
    for available in [True, False]:
        steps = [Second(controls=(update("unknown"), cleaned_setting("raw", False, echo_verify=False))),
                 Second(controls=(update("cancelled", mute=True), dict(type="session.update", session=dict(sage={}))))]
        with patch("sage_realtime.echo.available", return_value=available):
            events = replay(Scenario(steps, assists="client"), "/v1/realtime")
        caps = events[0]["session"]["sage"]["capabilities"]
        assert ("echo_verify" in caps) == available
        assert ("cleaned_audio" in caps) == available
        assert ("echo_cancel" in caps) == available and "playback_ack" in caps
        settings = [e["session"]["sage"] for e in events if e["type"] == "session.updated"]
        assert settings[0]["input"]["echo"] == "cancelled"
        assert settings[-1]["input"]["echo"] == ("raw" if available else "cancelled")
        if available:
            assert "echo_verify" not in settings[-1]["input"]
        assert not settings[-1]["mute"]
        assert [e["error"]["code"] for e in events if e["type"] == "error"] == ["unsupported_sage_setting"]*(3-available)


def cleaned_setting(mode="raw", enabled=True, **options):
    return dict(type="session.update", session=dict(sage=dict(input=dict(echo=mode, cleaned_audio=enabled, **options))))


def append(samples):
    return dict(type="input_audio_buffer.append", audio=base64.b64encode(samples.astype("<i2")).decode())


def test_cleaned_audio():
    # The first three seconds span a reply ending, mute, quiet and frame clearing.
    unit = np.zeros(24001, np.float32)
    steps = [
        Second("speak", "Done", end_of_turn=True, audio=(.1,) * 2400, mic=unit,
               controls=(cleaned_setting("cancelled"), cleaned_setting(enabled=1), cleaned_setting())),
        Second(mic=unit, controls=(dict(type="mute", on=True), cleaned_setting(enabled=False))),
        Second(mic=unit, controls=(dict(type="quiet", on=True), dict(type="frames.clear"))),
    ]
    sizes = [1, 238, 2, 479, 43, 240, 513, 81, 12] * 11
    mic = np.arange(sum(sizes), dtype="<i2")
    parts = np.split(mic, np.cumsum(sizes)[:-1])
    case = Scenario(steps, assists="client", trailing=tuple(map(append, parts)))
    expected = []

    def cancel(stage, samples, reference):
        # Mark the wire branch independently of native model processing.
        start = sum(map(len, expected))
        result = (np.arange(start, start + len(samples)) % 32000 + 1).astype("<i2")
        expected.append(result)
        return result.astype(np.float32) / 32768

    receive = Socket.receive_text
    received = 0
    checkpoints = []

    async def read(sock):
        nonlocal received
        # Check the wire before allowing the next message into the handler.
        last = next((e for e in reversed(sock.events) if e["type"] == "input_audio_buffer.cleaned"), None)
        checkpoints.append((received, last["client_samples"][1] if last else 0))
        message = await receive(sock)
        event = json.loads(message)
        if event["type"] == "input_audio_buffer.append":
            received += len(base64.b64decode(event["audio"])) // 2
        return message

    with patch.object(LinearEcho, "process", cancel), patch.object(Socket, "receive_text", read):
        events = replay(case, "/v1/realtime")
    assert all(done == sent for done, sent in checkpoints)
    assert [e["error"]["code"] for e in events if e["type"] == "error"] == ["unsupported_sage_setting"] * 3
    assert any(e["type"] == "sage.reply.done" for e in events)
    assert any(e["type"] == "sage.frames.cleared" for e in events)
    assert any(e["session"]["sage"]["input"].get("cleaned_audio") for e in events if e["type"] == "session.updated")
    chunks = [e for e in events if e["type"] == "input_audio_buffer.cleaned"]
    assert chunks[0]["seq"] < next(e["seq"] for e in events if e["type"] == "sage.unit")
    end = 3 * len(unit) + len(mic)
    assert received == end
    cursor = 0
    for event, block in zip(chunks, expected, strict=True):
        stop = min(end, cursor + len(block))
        assert event["client_samples"] == [cursor, stop]
        assert base64.b64decode(event["audio"]) == block[:stop-cursor].tobytes()
        cursor = stop
    assert cursor == end and end % 240


def test_cleaned_failure():
    samples = np.arange(721, dtype="<i2")
    parts = np.split(samples, [11, 241, 480])
    case = Scenario([], assists="client", trailing=(cleaned_setting(), *map(append, parts)))

    def cancel(stage, pcm, ref):
        if pcm[0] == 0:
            raise RuntimeError("processing failed")
        if pcm[0] == 11/32768:
            return pcm[:0]
        return pcm

    with patch.object(LinearEcho, "process", cancel):
        events = replay(case, "/v1/realtime")
    first, gap, recovered, tail = [e for e in events if e["type"] == "input_audio_buffer.cleaned"]
    assert first["client_samples"] == [0, 11] and first["aec"] is False
    assert base64.b64decode(first["audio"]) == samples[:11].tobytes()
    assert gap["client_samples"] == [11, 241] and gap["gap"] and "audio" not in gap
    assert recovered["client_samples"] == [241, 480] and "aec" not in recovered
    assert tail["client_samples"] == [480, 721] and len(base64.b64decode(tail["audio"])) == 482


def test_aec3_failure():
    samples = np.arange(721, dtype="<i2")
    parts = np.split(samples, [11, 241, 480])
    case = Scenario([], assists="client", trailing=(cleaned_setting(enabled="aec3"), *map(append, parts)))
    process = EchoCanceller.process

    def cancel(aec, pcm, span):
        result = process(aec, pcm, span)
        if span[1] == 241:
            raise RuntimeError("processing failed")
        return result[:0] if span[1] == 480 else result

    with patch.object(EchoCanceller, "process", cancel):
        events = replay(case, "/v1/realtime")
    first, gap, recovered, tail = [e for e in events if e["type"] == "input_audio_buffer.cleaned"]
    assert first["client_samples"] == [0, 241] and first["aec"] is False
    assert base64.b64decode(first["audio"]) == samples[:241].tobytes()
    assert gap["client_samples"] == [241, 256] and gap["gap"] and "audio" not in gap
    assert recovered["client_samples"] == [256, 496] and "aec" not in recovered
    assert tail["client_samples"] == [496, 721] and len(base64.b64decode(tail["audio"])) == 450


def aec_conversation():
    from sage_realtime.server.realtime import RealtimeConversation

    service = Service(Scenario([]))
    conversation = RealtimeConversation(service, Socket(service), {}, "test")
    from dataclasses import replace
    driver = conversation.driver
    driver.session_config = replace(driver.session_config, capture_mode="raw", cleaned_audio="aec3")
    return conversation


def test_short_aec3_alignment():
    async def run():
        conversation = aec_conversation()
        driver = conversation.driver
        aec = driver.conditioner.playback
        mic = np.arange(24240, dtype="<i2")
        render = mic.astype(np.float32) / 32768
        aec.feed_reference("reply", render)
        process = aec.process

        def cancel(pcm, span):
            capture = np.concatenate((aec.pending, pcm))
            result = process(pcm, span)
            return capture[:240 if span[0] == 0 else result.size]

        for part in (mic[:491], mic[491:]):
            conversation.sock.inbox.put_nowait(append(part))
        conversation.sock.inbox.put_nowait(None)
        with patch.object(aec, "process", cancel):
            await conversation.receive()
        assert driver.queue.get_nowait()["type"] == "audio_started"
        scores = driver.queue.get_nowait()["levels"](True)
        # Drop the second frame but retain the 11 pending capture samples.
        expected = np.concatenate((render[:240], render[480:]))
        np.testing.assert_array_equal(aec.reference[-24000:], expected)
        assert aec.cursor == aec.last_search == 24000
        assert aec.client_cursor == len(mic)
        assert scores["raw_rms"] == scores["clean_rms"]
        assert scores["render_rms"] == round(float(np.sqrt(np.mean(expected**2))), 6)
        await conversation.send(dict(type="bye"))
        assert [e["client_samples"] for e in conversation.sock.events] == [
            [0, 16], [16, 256], [256, 24016], [24016, 24240]]
        assert conversation.sock.events[1]["gap"]

    asyncio.run(run())


def test_cleaned_backpressure():
    async def run():
        conversation = aec_conversation()
        driver, sock = conversation.driver, conversation.sock
        blocked, resume = asyncio.Event(), asyncio.Event()
        send = sock.send_text

        async def slow_send(raw):
            blocked.set()
            await resume.wait()
            await send(raw)

        sock.send_text = slow_send
        # Force a gap after the first event in the blocked batch.
        process = driver.conditioner.playback.process

        def short(pcm, span):
            clean = process(pcm, span)
            return clean[:-240] if span[0] == 0 else clean

        driver.conditioner.playback.process = short
        sock.inbox.put_nowait(append(np.zeros(24251)))
        sock.inbox.put_nowait(None)
        receive = asyncio.create_task(conversation.receive())
        await asyncio.wait_for(blocked.wait(), 2)
        assert not driver.conditioner.lock.locked()
        bye = asyncio.create_task(conversation.send(dict(type="bye")))
        await asyncio.sleep(0)
        assert not driver.conditioner.lock.locked()
        async with driver.conditioner.lock:
            assert driver.conditioner.playback.client_cursor == 24251
        resume.set()
        await asyncio.gather(receive, bye)
        assert [e["client_samples"] for e in sock.events] == [
            [0, 23776], [23776, 24016], [24016, 24251]]
        assert driver.queue.get_nowait()["type"] == "audio_started"
        assert driver.queue.get_nowait()["levels"](False)["aec"] is True

    asyncio.run(run())


def test_cleaned_alignment():
    from scipy.signal import correlate

    mic = np.random.default_rng(42).integers(-4000, 4000, 12000+224, dtype="<i2")
    parts = np.split(mic, [1, 239, 242, 571, 11111, 12000])
    for mode in (True, "linear", "aec3"):
        case = Scenario([], assists="client", trailing=(cleaned_setting(enabled=mode), *map(append, parts)))
        events = replay(case, "/v1/realtime")
        pcm = bytearray()
        for event in events:
            if event["type"] == "input_audio_buffer.cleaned":
                start = len(pcm)//2
                pcm.extend(base64.b64decode(event["audio"]))
                assert event["client_samples"] == [start, len(pcm)//2]
        result = np.frombuffer(pcm, "<i2")
        assert len(result) == len(mic)
        if mode != "aec3":
            np.testing.assert_array_equal(result, mic)
        assert correlate(result.astype(float), mic).argmax() == len(mic)-1


def test_reports():
    clock = Playback(24000)
    assert clock.playing is None
    clock.feed_reference("r", np.zeros(24000))
    good = dict(reply_id="r", played_ms=500, at_sample=18000)
    assert clock.note_playback(good) and clock.playing and clock.origin == 0
    for fields in (dict(reply_id="old"), dict(played_ms=100), dict(at_sample=100),
                   dict(at_sample=-1), dict(queued_ms=-1), dict(played_ms="1")):
        assert not clock.note_playback(dict(good, **fields))
    assert not clock.note_playback(dict(good, at_sample=24001))
    clock.cursor = 30000
    assert clock.playing is False
    end = dict(good, played_ms=1000, at_sample=30000)
    assert clock.note_playback(dict(end, queued_ms=10)) and clock.playing
    clock.cursor += 240
    assert clock.playing is False
    assert clock.note_playback(end) and not clock.playing
    assert clock.note_playback(dict(end, queued_ms=5000))
    clock.cursor = 66001
    assert clock.playing is None
    assert clock.note_playback(dict(good, at_sample=clock.cursor))
    assert clock.playing
    clock.feed_reference("next", np.zeros(24000))
    assert not clock.note_playback(end) and clock.playing is None
    fresh = dict(good, reply_id="next", played_ms=10, at_sample=clock.cursor)
    assert clock.note_playback(fresh)
    clock.flush()
    clock.feed_reference("third", np.zeros(24000))
    assert clock.note_playback(fresh) and not clock.note_playback(fresh)
    assert clock.playing is None


def test_native_failure():
    steps = [Second(controls=(update("raw"), dict(type="session.update", session=dict(sage={}))))]
    with (patch("sage_realtime.echo.EchoCanceller.__init__", side_effect=RuntimeError("native failure")),
          patch("sage_realtime.conditioning.logger") as logger):
        events = replay(Scenario(steps, assists="client"), "/v1/realtime")
    assert [e["error"]["code"] for e in events if e["type"] == "error"] == ["unsupported_sage_setting"]
    logger.warning.assert_called_once()
    assert "echo_verify" not in events[0]["session"]["sage"]["capabilities"]
    assert all(e["session"]["sage"]["input"] == dict(echo="cancelled", echo_verify=False)
               for e in events if e["type"] == "session.updated")

    for path in ("/ws", "/v1/realtime"):
        steps = [Second(controls=(update("cancelled"),))]
        with patch("sage_realtime.echo.EchoCanceller") as native:
            events = replay(Scenario(steps, assists="client"), path, cfg=dict(Service.cfg, echo_verify=False))
            native.assert_not_called()
        if path == "/v1/realtime":
            assert "echo_verify" not in events[0]["session"]["sage"]["capabilities"]
        settings = [e["session"]["sage"]["input"] for e in events if e["type"] == "session.updated"]
        assert settings and all(s == dict(echo="cancelled", echo_verify=False) for s in settings)


def test_tail_clock():
    # Force reports to disagree with the wall clock in both directions.
    for played, delay, expected in [(100, .1, False), (50, 1, True)]:
        seen = []

        class RecordingSession(Session):
            def step_g(self, samples, **kwargs):
                seen.append(kwargs["playing"])
                return (yield from super().step_g(samples, **kwargs))

        report = dict(type="sage.playback", reply_id="item_1", played_ms=played, at_sample=48000)
        steps = [Second("speak", "Ending", end_of_turn=True, audio=(.1,)*2400, speech_done=False),
                 Second(user_speaking=True, delay=delay, controls=(report,))]
        events = replay(Scenario(steps, assists="client"), "/v1/realtime", session_factory=RecordingSession)
        assert seen == [False, expected]
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        assert (done.get("cause") == "talked_over_tail") == expected
        if expected:
            assert done["evidence"]["playout_offset_ms"] == 1000 - played
            assert done["evidence"]["playout_offset_reports"] == 1


def test_hosted_audio():
    observe = Assist.observe_audio
    for endpoint, rate, dtype, scale in [("/v1/realtime", 24000, "<i2", 32768), ("/ws", 16000, "<f4", 1)]:
        captured = []

        def record(assist, pcm):
            captured.append(np.frombuffer(pcm, dtype=dtype) / scale)
            observe(assist, pcm)

        far = speech("charcoal", 5, rate)
        mic = microphone(np.pad(far, (rate//5, 0)), np.zeros(4*rate), rate)
        steps = [Second("speak", "A reply", audio=speech("charcoal", 5), controls=(update("raw"),))]
        steps.extend(Second(mic=x) for x in np.split(mic, 4))
        with patch.object(Assist, "observe_audio", record):
            replay(Scenario(steps), endpoint)
        cleaned = np.concatenate(captured)
        assert len(cleaned) == 5*rate
        assert rms(cleaned[-2*rate:]) < .1 * rms(mic[-2*rate:])


def speech_gate():
    path = Path("weights/vad/silero_vad.onnx")
    if not path.exists():
        path = Path(find_spec("silero_vad").origin).parent / "data/silero_vad.onnx"
    return InputGate(str(path))


def test_double_talk():
    """Exercise AEC3 and the CPU barge gate on the first second of speech."""
    session = engine.SessionOperations(SimpleNamespace(gate=speech_gate()), SimpleNamespace(turn_ended=False))
    for rate in (16000, 24000):
        ref = speech("charcoal", 8, rate)
        for delay, onset in ((.36, 5), (.03, 2), (.055, 2), (.08, 2)):
            echo = microphone(ref, np.zeros_like(ref), rate, delay=delay)
            voice = speech("bread", 8, rate, offset=.7)[onset*rate:(onset+1)*rate]
            for db in (0, -5, -10):
                aec = EchoCanceller(rate)
                for i in range(onset+1):
                    span = slice(i*rate, (i+1)*rate)
                    far = echo[span]
                    near = voice * (rms(far) / rms(voice) * 10**(db/20)) if i == onset else 0
                    raw = far + near
                    aec.feed_reference("r", ref[span], rate)
                    clean = aec.process(raw, (span.start, span.stop))
                    if onset == 2:
                        # Hold cancellation at 5 dB, preserving the independent voice.
                        clean = far * 10**(-5/20) + near
                    evidence = aec.levels(clean, raw)
                    if i == onset or db == 0:
                        print(rate, delay, db, i, evidence["coherence"], evidence["margin_db"], evidence["near_end"])
                    if i != onset or db != -10:
                        assert evidence["near_end"] == (i == onset), evidence
                audio = np.interp(np.arange(16000)*rate/16000, np.arange(rate), clean)
                _, _, _, barged = session.gate_input(audio, True, evidence["near_end"])
                if db == -10:
                    print("best effort -10 dB", rate, delay, "barged", barged)
                else:
                    assert barged


def test_short_onset():
    thinker = SimpleNamespace(turn_ended=False)
    session = engine.SessionOperations(SimpleNamespace(), thinker)
    for ms, probability, level, near, expected in [
        (72, .996, .030, True, True),
        (128, .912, .031, True, True),
        (72, .95, .030, True, False),
        (32, .966, .030, True, False),
        (72, .996, .012, True, False),
        (128, .89, .031, True, False),
        (128, .996, .050, False, False),
        (128, .996, .050, None, False),
        (200, .90, .012, True, True),
    ]:
        session.rt.gate = lambda audio: SimpleNamespace(audio=audio, speech=True, probability=1.,
                                                       longest_ms=ms, plain_ms=ms, plain_probability=probability)
        samples = np.full(16000, level)
        assert session.gate_input(samples, True, near)[-1] == expected
        thinker.turn_ended = True
        assert not session.gate_input(samples, True, near)[-1]
        thinker.turn_ended = False


def test_raw_tail():
    process = EchoCanceller.process

    def leak(aec, samples, span):
        process(aec, samples, span)
        return samples * 10**(-5/20) if not talk else samples

    for talk in (False, True):
        reply = speech("charcoal", 2)
        mic = 1.1 * speech("bread", 1) if talk else reply[:24000]
        steps = [Second("speak", "Ending", end_of_turn=True, audio=reply, speech_done=False,
                        controls=(update("raw"),)), Second(mic=mic, user_speaking=True)]
        with patch.object(EchoCanceller, "process", leak):
            events = replay(Scenario(steps, assists="client"), "/v1/realtime")
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        assert (done.get("cause") == "talked_over_tail") == talk


def test_final_audio_interrupt():
    class ScoredSession(Session):
        def step_g(self, *args, **kwargs):
            unit = yield from super().step_g(*args, **kwargs)
            unit.gate["plain_probability"] = probability
            return unit

    # The final 840 ms is generated on the same step as the first
    # 72 ms of voice. Also exercise audio still playing after reply.done.
    for closing, clean, coherence, probability, ms, near, minimum, expected in [
        (True, .042672, .2189, .973, 72, True, .3, True),
        (True, .042672, .2189, .5, 72, True, .3, False),
        (True, .018734, .655, .973, 72, False, .3, False),
        (False, .110251, .2929, 1., 552, True, .3, True),
        (False, .110251, .2929, 1., 552, False, .3, False),
        (False, .031177, .6614, 1., 552, True, .3, False),
        (False, .110251, .2929, .8, 552, True, .3, False),
        (False, .117534, .0841, 1., 1000, True, 0., True),
        (False, .099888, .2962, 1., 232, True, 0., True),
    ]:
        levels = dict(aec=True, clean_rms=clean, coherence=coherence, near_end=near)
        report = dict(type="sage.playback", reply_id="item_1", played_ms=840, at_sample=48000)
        first = Second("speak", "Answer", end_of_turn=not closing, speech_done=not closing,
                       audio=(.1,) * 24000, controls=(update("raw"),))
        last = Second("speak" if closing else "listen", end_of_turn=closing, audio=(.1,) * 20160,
                      mic=np.full(24000, clean), user_speaking=True, plain_ms=ms, controls=(report,))
        with (
            # Only 160 ms is already queued. The closing step would add 840 ms.
            patch.object(EchoCanceller, "prepare_levels", return_value=lambda playing: levels if playing else {}),
            patch.object(EchoCanceller, "process", Playback.process),
        ):
            events = replay(Scenario([first, last], assists="client"), "/v1/realtime", session_factory=ScoredSession,
                            # Engine onset probabilities must not change either tail rule.
                            cfg=dict(Service.cfg, tail_min_remaining_s=minimum,
                                     barge_probability=1., barge_strong_probability=0.))
        created, = [e for e in events if e["type"] == "response.created"]
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        cuts = [e for e in events if e["type"] == "output_audio_buffer.cleared"]
        assert [e["response_id"] for e in cuts] == ([created["response"]["id"]] if expected else [])
        if closing and expected:
            assert done["cause"] == "talked_over_tail" and done["evidence"]["plain_ms"] == ms
            assert sum(e["type"] == "response.output_audio.delta" for e in events) == 1
        else:
            assert done["reason"] == "completed"


def test_interrupts():
    gate = speech_gate()

    class GatedSession(Session):
        def step_g(self, samples, **kwargs):
            self.rt.gate = gate
            _, evidence, speaking, barged = self.gate_input(samples, kwargs["playing"], kwargs.get("near_end"))
            scripted = self.rt.steps[0]
            scripted.user_speaking, scripted.plain_ms = speaking, evidence["plain_ms"]
            unit = yield from super().step_g(samples, **kwargs)
            unit.gate = evidence
            if barged:
                unit.interrupted, unit.forced = True, "barge-in"
            return unit

    for endpoint, rate in [("/v1/realtime", 24000), ("/ws", 16000)]:
        # Four seconds of echo while the client converges, then clean speech
        # while generation continues. Exercise the real VAD and interrupt path.
        ref = speech("charcoal", 6, rate)
        leak = microphone(np.pad(ref, (rate//5, 0)), np.zeros(4*rate), rate)
        steps = [Second("speak", "Long reply", audio=speech("charcoal", 6), speech_done=False)]
        steps.extend(Second(mic=x, speech_done=False) for x in np.split(leak, 4))
        steps.append(Second(mic=speech("bread", 1, rate)))
        events = replay(Scenario(steps, assists="client"), endpoint, session_factory=GatedSession)
        assert not any(e["type"] == "sage.input.echo_changed" for e in events)
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        assert done["cause"] == "barge_in" and done["last_seq"] == 6
        assert not done["evidence"]["aec"]

        cases = [("raw", talk, leak, True, True) for talk in (False, True) for leak in (False, True)]
        cases.extend(("cancelled", talk, False, reports, True)
                     for talk in (False, True) for reports in (False, True))
        cases.append(("cancelled", False, False, True, False))
        for mode, talk, leak, reports, verify in cases:
            reply = speech("charcoal", 5)
            near = speech("bread", 4, rate, offset=.9)
            near[:(2 if talk else 4)*rate] = 0
            if leak:
                near *= .5
            mic = microphone(np.pad(speech("charcoal", 5, rate), (rate//5, 0)), near, rate)
            # Hold cancellation at 5 dB for the first three playback seconds.
            # Keep the independent speaker at the microphone level.
            process = EchoCanceller.process

            def partial(aec, samples, span):
                clean = process(aec, samples, span)
                if leak and rate <= span[0] < 4*rate:
                    voice = near[span[0]-rate:span[1]-rate]
                    return voice + (samples-voice) * 10**(-5/20)
                return clean

            setting = update(mode)
            if not verify:
                setting = cleaned_setting(mode, False, echo_verify=False)
            steps = [Second("speak", "A long answer", audio=reply, speech_done=False, controls=(setting,))]
            for i, block in enumerate(np.split(mic, 4)):
                report = dict(type="sage.playback", reply_id="item_1", played_ms=800+i*1000,
                              at_sample=(i+2)*rate, queued_ms=4200-i*1000)
                steps.append(Second(mic=block, speech_done=i == 3, controls=(report,) if reports else ()))
            with patch.object(EchoCanceller, "process", partial):
                events = replay(Scenario(steps, assists="client"), endpoint, session_factory=GatedSession)
            done, = [e for e in events if e["type"] == "sage.reply.done"]
            assert not any(e["type"] in ("error", "sage.command") for e in events)
            units = [e for e in events if e["type"] in ("unit", "sage.unit")]
            assert units[-1]["client_samples"] == [4*rate, 5*rate]
            print(endpoint, mode, talk, done)
            changes = [e for e in events if e["type"] == "sage.input.echo_changed"]
            assert not changes  # one reply, even with four seconds of leakage
            if mode == "cancelled" and not talk and verify:
                assert all(u["evidence"]["echo_guard"] and not u["evidence"]["aec"] for u in units[1:])
            if not talk and verify:
                if leak:
                    evidence = [u["evidence"] for u in units[1:4]]
                    assert all(not e["near_end"] and e["echo_guard"] for e in evidence)
                    assert max(e["clean_rms"] for e in evidence) > .02
                    print("5 dB leak", [e["clean_rms"] for e in evidence])
                assert done["reason"] == "completed" and "cause" not in done
                assert not any(e["type"] in ("interrupt", "output_audio_buffer.cleared") for e in events)
            else:
                assert done["cause"] == "barge_in"
                evidence = done["evidence"]
                assert evidence == units[done["last_seq"] - 1]["evidence"]
                assert evidence["aec"] == (mode == "raw")
                assert evidence["playing"] and evidence["playing_source"] == ("report" if reports else "estimate")
                assert evidence["plain_ms"] >= 200 and evidence["plain_probability"] >= .9
                assert evidence["speech_probability"] > 0 and not evidence["echo_guard"]
                assert (evidence["raw_rms"] != evidence["clean_rms"]) == (mode == "raw")
                if talk:
                    assert evidence["near_end"] and 0 <= evidence["echo_fraction"] <= 1
                    assert done["last_seq"] == 4 if leak else done["last_seq"] >= 4


if __name__ == "__main__":
    test_settings()
    test_cleaned_audio()
    test_cleaned_failure()
    test_aec3_failure()
    test_short_aec3_alignment()
    test_cleaned_backpressure()
    test_cleaned_alignment()
    test_native_failure()
    test_reports()
    test_tail_clock()
    test_hosted_audio()
    test_short_onset()
    test_raw_tail()
    test_final_audio_interrupt()
    test_double_talk()
    test_interrupts()
