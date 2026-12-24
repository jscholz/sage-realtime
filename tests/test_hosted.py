"""CPU only. Run the same scripted model against a local and a WebSocket Assist."""
import asyncio
import base64
import json
from contextlib import AsyncExitStack
from unittest import TestCase
from unittest.mock import AsyncMock, Mock

import numpy as np
import websockets

from test_traces import ANSWER, LISTEN, QUESTION, RESULT, VOICE, scenarios
from trace_harness import Models, Scenario, Second, Service, Session, app
from sage_assist import Assist, Profile, Transcript, reference_agent
from sage_realtime.server import hosted, realtime


class Socket:
    client = None
    headers = query_params = {}

    def __init__(self, socket):
        self.receive_text = socket.recv
        self.send_text = socket.send
        self.close = socket.close

    async def accept(self):
        pass


async def run(case, mode):
    models = Models(case)
    models.transcribe = AsyncMock(wraps=models.transcribe)
    config = dict(checks=case.checks, llm=dict(base_url="http://unused", model="fake"), whisper=dict(model="fake"), names=["unused"])
    reference = hosted.Reference(config, decider_factory=lambda **kw: models, transcriber_factory=lambda **kw: models)
    cfg = dict(app.DEFAULTS, **Service.cfg, voice="fake", assist=config)
    demo = mode == "demo"
    external = mode == "external"
    switch = mode == "switch"
    path = "/ws" if demo else "/v1/realtime"
    log, events = [], []

    class RecordingHosted(hosted.Hosted):
        def log(self, event):
            assert not external, "second assist for a client-owned session"
            log.append(event)
            super().log(event)

    server = app.create_app(cfg, service_factory=lambda cfg: Service(case, cfg=cfg, reference=reference),
                            session_factory=Session, hosted_factory=RecordingHosted)
    service = server.state.service
    handler = next(r.endpoint for r in server.routes if r.path == path)

    async def serve(socket):
        await handler(Socket(socket))

    async def collect(socket):
        async for raw in socket:
            events.append(json.loads(raw))

    async def wait(kind, **fields):
        while not any(e["type"] == kind and fields.items() <= e.items() for e in events + log):
            await asyncio.sleep(.001)

    async with AsyncExitStack() as stack:
        listener = await stack.enter_async_context(websockets.serve(serve, "127.0.0.1", 0))
        url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}{path}"
        if external:
            client = await Assist.connect(url, models, models, agent=reference_agent(models), checks=case.checks, names=case.names,
                                          on_event=events.append, log=log.append)
            reader = asyncio.create_task(client.run())
            close = client.link.aclose
        else:
            socket = await websockets.connect(url, proxy=None)
            reader = asyncio.create_task(collect(socket))
            close = socket.close
            hello = dict(type="hello") if demo else dict(type="session.update", session=dict(sage=dict(units=True)))
            if case.names:
                settings = hello if demo else hello["session"]["sage"]
                settings.update(speak="when_addressed", names=case.names)
                if not demo:
                    hello["session"]["audio"] = {"input": {"transcription": {"model": "whisper-1"}}}
            if switch:
                hello["session"]["sage"] = dict(assists="client")
            await socket.send(json.dumps(hello))
        try:
            await wait("session.updated")
            settings = next(e["session"]["sage"] for e in events if e["type"] == "session.updated")
            assert settings["assists"] == ("client" if external or switch else "server")
            assert settings.get("hosted_assist", False) == (not external and not switch)
            if not demo:
                assert "assist_hosted" in events[0]["session"]["sage"]["capabilities"]
            assert settings["speak"] == ("never" if external and case.names else case.speak)
            if switch:
                # Pipeline both changes and audio. Leave external telemetry off.
                for owner in ("server", "client", "server"):
                    await socket.send(json.dumps(dict(type="session.update", session=dict(sage=dict(assists=owner)))))
            rate = 16000 if demo else 24000
            pcm = np.full(rate, .123 if demo else 1234, "<f4" if demo else "<i2").tobytes()
            if demo:
                pcm = np.array([-2., 2.] * (rate // 2), "<f4").tobytes()
            for n, step in enumerate(case.steps, 1):
                if external:
                    await client.append(pcm)
                elif demo:
                    await socket.send(json.dumps(dict(type="audio", seq=n, data=base64.b64encode(pcm).decode())))
                else:
                    for part in (pcm[:1110], pcm[1110:]):
                        await socket.send(json.dumps(dict(type="input_audio_buffer.append", audio=base64.b64encode(part).decode())))
                if not switch:
                    await wait("unit" if demo else "sage.unit", input_seq=n)
                if n == 2:
                    await wait("assist.transcript")
                    if not external:
                        assert models.transcribe.await_args.kwargs["hints"] == tuple(case.names or config["names"])
                    if case.names:
                        await wait("sage.command", status="applied")
                    elif case.decisions[0] == QUESTION:
                        await wait("sage.command", status="queued")
                    elif case.decisions[0] == "quiet":
                        await wait("sage.command", status="applied")
                    else:
                        await wait("assist.decision")
                if case.answers and n == (3 if case.steps[1] == LISTEN else 2):
                    if case.steps[1] == LISTEN:
                        if mode == "hosted":
                            await wait("response.function_call_arguments.done")
                            call = next(e for e in events if e["type"] == "response.function_call_arguments.done")
                            item = dict(type="function_call_output", call_id=call["call_id"], output=json.dumps(dict(reply=case.answers[0])))
                            await socket.send(json.dumps(dict(type="conversation.item.create", item=item)))
                        elif demo:
                            await wait("answer")
                        else:
                            while not any(e.get("event", {}).get("type") == "conversation.item.create" for e in log):
                                await asyncio.sleep(.001)
                    else:
                        await wait("assist.check")
                        if demo:
                            await wait("answer")
                        if case.steps[-1].action == "result":
                            while sum(e.get("status") == "queued" for e in events + log) < 2:
                                await asyncio.sleep(.001)
            if case.names:
                await wait("held_dropped" if demo else "sage.reply_dropped", reason="granted")
            if case.decisions[0] == "quiet":
                await wait("unit" if demo else "sage.unit", input_seq=3, quiet=True)
            if case.answers and case.steps[-1] == RESULT:
                await wait("sage.reply.done", text=case.answers[0].splitlines()[-1])
            if demo:
                await wait("heard", n=1, to=2)
                await wait("supervisor")
                if case.answers:
                    request, = [e for e in events if e["type"] == "request"]
                    await wait("answer", task_id=request["task_id"])
            elif not external:
                await wait("conversation.item.input_audio_transcription.completed")
                if switch:
                    assert not any(e["type"] == "sage.unit" for e in events)
                    assert sum(e["type"] == "session.updated" for e in events) == 4
        finally:
            await close()
            await reader

    if not external:
        assert not any(e["type"] in ("error", "sage.command") or "command_id" in json.dumps(e) for e in events)
    assert not service.runtime.steps
    audio, = models.audio
    assert audio.rate == rate and audio.float32 == demo
    if demo:
        pcm = np.array([-1., 1.] * (rate // 2), "<f4").tobytes()
    assert audio.pcm == pcm + pcm[:len(pcm) * 3 // 10]
    assert not [e for e in log if e["type"] == "assist.error"]

    # Compare complete policy commands in order. Each session issues fresh
    # identifiers, so compare the index of the actual offer being granted.
    offers = [e["held_id"] for e in log if e["type"] == "sage.reply_held"]

    def command(event):
        fields = {k: v for k, v in event.items() if k != "event_id"}
        if "held_id" in fields.get("sage", {}):
            fields["sage"] = dict(fields["sage"], held_id=offers.index(fields["sage"]["held_id"]))
        return fields

    return [(e["type"], e.get("decision"), e.get("confirmed"), e.get("correction"), command(e.get("event", {})))
            for e in log if e["type"] in ("assist.decision", "assist.check", "assist.command")
            and e.get("event", {}).get("type") != "conversation.item.create"]


async def routing():
    service = Service(Scenario([Second("delegate", query="question"), RESULT]), reference=Mock())
    remote, local = AsyncMock(), AsyncMock()
    driver = app.SessionDriver(service, remote, {}, "test")
    driver.local_events = local
    driver.dialogue = Mock(input_seq=4)
    driver.dialogue.change_quiet.return_value = False, []
    for origin, subscriber, other in ((True, local, remote), (False, remote, local)):
        other.reset_mock()
        subscriber.reset_mock()
        for event in (dict(type="sage.quiet"), dict(type="sage.quiet", on=origin, event_id="local:same"),
                      dict(type="sage.quiet", on=origin, event_id="local:same")):
            if origin:
                await driver.receive_local(event)
                message = await driver.queue.get()
            else:
                message = app.command(dict(event, _local=True))
            await driver.control(message, None)
        replies = [c.args[0] for c in subscriber.send.await_args_list]
        assert [r["type"] for r in replies] == ["error", "sage.command", "sage.command"]
        assert replies[1] == replies[2] and replies[1]["id"] == "local:same"
        await driver.control(dict(type="frames_clear", _local=origin), Mock(clear_frames=lambda: (0, 0)))
        assert subscriber.send.await_args.args[0]["type"] == "frames_cleared"
        other.send.assert_not_awaited()
    assert driver.dialogue.change_quiet.call_count == 2
    await driver.send(dict(type="unit", shown=["inject:local:private", "inject:public"],
                           admitted=[dict(kind="inject", id=k) for k in ("local:private", "public")]))
    for subscriber, expected in ((local, "private"), (remote, "public")):
        unit = subscriber.send.await_args.args[0]
        assert unit["shown"] == ["inject:" + expected]
        assert unit["admitted"] == [dict(kind="inject", id=expected)]

    for seq, text in [(4, "second"), (2, "first")]:
        await driver.send(dict(type="sage.utterance", source="text", ended_seq=seq, started_seq=seq,
                               utterance_id=f"utt_{seq}"), typed=text)
        assert "text" not in remote.send.await_args.args[0]
        client = hosted.Hosted.__new__(hosted.Hosted)
        client.assist = AsyncMock()
        await client.observe(local.send.await_args.args[0])
        client.assist.transcript.assert_awaited_once_with(Transcript(f"utt_{seq}", text))

    driver.hosted = Mock()
    driver.hosted.assist = Assist(hosted.LocalLink(None))
    from sage_realtime.dialogue import Dialogue
    driver.dialogue = Dialogue(Session(service.runtime, ""), new_id=lambda: "call")
    await realtime.function_output(driver, dict(call_id="call", output='{"reply":"**Paris**"}'))
    # The in-flight step publishes the call after receipt but before dispatch.
    request, = [e for e in driver.dialogue.step(np.zeros(16000)) if e["type"] == "request"]
    assert (request["task_id"], request["query"]) == ("call", "question")
    await driver.control(driver.queue.get_nowait(), None)
    reply, = [e for e in driver.dialogue.step(np.zeros(16000)) if e["type"] == "sage.reply.done"]
    assert reply["text"] == "Paris" and reply["source"] == dict(kind="result", call_id="call")
    assert driver.hosted.assist.lines[-1] == (None, "[backend answered: Paris]")


async def lifecycle():
    service = Service(Scenario([]))
    link = hosted.LocalLink(AsyncMock())
    stream = realtime.LocalEvents(link, service, "id", "voice", 16000)
    assert 0 < link.incoming.maxsize
    await stream.send(dict(type="audio"))
    await stream.send(dict(type="interrupt"))
    assert link.incoming.qsize() == 1
    stalled = hosted.LocalLink(None)
    for _ in range(stalled.incoming.maxsize + 1):
        stalled.offer({})
    assert stalled.off and stalled.incoming.get_nowait() is None
    reference = Mock(config={}, stt=None, llm=None)
    display = AsyncMock()
    client = hosted.Hosted(reference, link, display, demo=False, camera=False, names=(),
                           supervised=False, careful=False, fast_options=None)
    try:
        await client.assist._output("missing", dict(reply="ok"))
        assert link._send.await_args.args[0]["item"]["call_id"] == "missing"
        client.log(dict(type="assist.check"))
        await asyncio.sleep(0)
        assert [c.args[0]["type"] for c in display.await_args_list] == ["answer", "assist.error"]
        with TestCase().assertLogs(hosted.__name__, level="ERROR") as logs:
            for _ in range(2):
                await link.aclose()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            await asyncio.sleep(0)
        assert len(logs.records) == 2 and client.restarted
        assert display.await_args.args[0]["type"] == "assist.off"
        display.side_effect = RuntimeError("page disconnected")
        with TestCase().assertLogs(hosted.__name__, level="ERROR") as logs:
            client.log(dict(type="assist.error"))
            await asyncio.gather(client.writer, return_exceptions=True)
        assert "writer" in logs.output[0] and "page disconnected" in logs.output[0]
    finally:
        await client.close()


async def gpu_cleanup_and_frames():
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, "JPEG")
    for owner in ("server", "client"):
        service = Service(Scenario([LISTEN]), cfg=dict(Service.cfg, vision=True))
        transport = AsyncMock(realtime=False)
        driver = app.SessionDriver(service, transport, dict(camera=True, sage=dict(assists=owner)), "test", session_factory=Session)
        driver.queue.put_nowait(dict(type="audio", samples=np.zeros(16000), received=0,
                                     frame=base64.b64encode(buffer.getvalue()).decode()))
        driver.queue.put_nowait(dict(type="frames_clear"))
        driver.queue.put_nowait(dict(type="stop"))
        assert await driver.run() == "stopped"
        assert dict(type="frames_cleared", dropped=1, tokens=0) in [c.args[0] for c in transport.send.await_args_list]

    calls = []

    class RecordingService(Service):
        async def on_gpu(self, fn, *args, **kwargs):
            calls.append(fn)
            return await super().on_gpu(fn, *args, **kwargs)

    service = RecordingService(Scenario([]))
    driver = app.SessionDriver(service, AsyncMock(realtime=False), {}, "test", session_factory=Session)
    driver.hosted = AsyncMock()
    driver.hosted.close.side_effect = RuntimeError("failed close")
    driver.queue.put_nowait(dict(type="stop"))
    assert await driver.run() == "stopped"
    driver.hosted.close.assert_awaited_once()
    assert any(getattr(fn, "__func__", None) is Session.close for fn in calls)


async def wake_settings():
    from sage_realtime.dialogue import Dialogue
    from sage_assist.assist import Turn

    class IdleService(app.Service):
        def load_figure(self):
            return {}

        def memory_figure(self):
            return {}

    config = dict(names=["Robin"])
    reference = Mock(stt=Mock(), config={})
    service = IdleService(dict(app.DEFAULTS, voice="fake", assist=config), runtime=Mock(details={}), store_factory=Mock(),
                          reference_factory=lambda cfg: reference)
    remote = AsyncMock(realtime=False)
    driver = app.SessionDriver(service, remote, {}, "test")
    driver.dialogue = Dialogue(Mock(generating=False, take_results=lambda: []))
    try:
        await driver.settings(dict(speak="never"))
        assist = driver.hosted.assist
        for stt, names in ((None, ["Robin"]), (assist.transcriber, []), (assist.transcriber, [" "])):
            reference.stt = stt
            config["names"] = names
            assert not (await service.health())["wake_names"]
            await driver.settings(dict(speak="when_addressed", names=names))
            assert remote.send.await_args.args[0]["code"] == "unsupported_sage_setting"
            assert driver.dialogue.permit == "never"
        config["names"] = ["Robin"]
        assert (await service.health())["wake_names"]
        assist.current = "utt"
        turn = Turn("utt", 1, text="Hey Robin, hello", held="hold")
        await assist._wake(turn)
        assert driver.queue.empty()
        await driver.settings(dict(speak="when_addressed"))
        assert driver.dialogue.permit == "when_addressed"
        await assist._wake(turn)
        assert driver.queue.get_nowait()["type"] == "grant"
    finally:
        await driver.hosted.close()


async def profile_settings():
    from sage_realtime.dialogue import Dialogue

    service = Service(Scenario([]), reference=Mock(stt=Mock(), config={}))
    remote = AsyncMock(realtime=False)
    driver = app.SessionDriver(service, remote, {}, "test")
    session = Mock(generating=False, take_results=lambda: [])
    session.count_tokens = lambda text: len(text.split())
    driver.dialogue = Dialogue(session)
    driver.dialogue.step = Mock(return_value=[])

    async def update(**settings):
        await driver.control(app.command(dict(type="session.update", session=dict(sage=settings))), session)
        return remote.send.await_args.args[0]

    try:
        for invalid in ({}, {"agent": {}}, {"agent": {"name": " "}}, {"agent": {"name": "R", "aliases": "R"}}):
            assert (await update(profile=invalid))["code"] == "unsupported_sage_setting"
        profile = dict(agent=dict(name="Robin", aliases=["Rae"]), user=dict(name="Alex"))
        effective = (await update(profile=profile, speak="when_addressed"))["session"]["sage"]
        assert effective["profile_set"] and "profile" not in effective
        assist = driver.hosted.assist
        assert assist.names == ("Robin", "Rae") and assist.profile.user == profile["user"]
        driver.dialogue.step.assert_not_called()
        await update(profile=dict(profile, tell_model="seed"))
        await update(profile=dict(profile, tell_model="seed", user=dict(name="Taylor")))
        driver.dialogue.step.assert_not_called()
        await driver.control(dict(type="audio_started"), session)
        seed = driver.dialogue.step.call_args.kwargs
        assert seed["hold"] and "Robin" in seed["text"] and "Taylor" in seed["text"] and "Alex" not in seed["text"]
        await driver.control(dict(type="audio_started"), session)
        meeting = dict(agent=dict(name="River", aliases=["Rio"]), context="meeting", notes="Design review")
        await update(profile=meeting)
        assert assist.names == ("River", "Rio") and assist.profile.notes == "Design review"
        for bad in (dict(context="chat"), dict(notes=42), dict(agent=dict(name="a"*65)),
                    dict(agent=dict(name="a", aliases=["a"]*9)), dict(agent=dict(name="a", aliases=["a"*65])),
                    dict(user=dict(role="a"*65)), dict(user=dict(name="a"*65)),
                    dict(notes="a"*1001), dict(about="a"*1001), dict(abilities="a"*1001)):
            assert (await update(profile={**meeting, **bad}))["code"] == "unsupported_sage_setting"
            assert assist.profile.context == "meeting" and assist.profile.notes == "Design review"
        await update(names=["Sam"])
        result = await update(profile=dict(agent=dict(name="River"), tell_model="seed"))
        assert result["session"]["sage"]["profile_set"]
        assert assist.profile.agent["name"] == "River" and assist.names == ("Sam",)
        driver.dialogue.step.assert_called_once()

        replacement = Profile(agent=dict(name="Lake"))
        await assist.update_profile(replacement)
        assert assist.profile.agent["name"] == "River"
        await driver.control(driver.queue.get_nowait(), session)
        await asyncio.sleep(0)
        assert assist.profile == replacement and assist.names == ("Sam",)
        assert not assist._profiles

        # Hosted metadata must be available immediately. Only the ordered
        # snapshot should apply attention and invalidate turns on mute.
        await assist.handle(dict(type="sage.utterance", utterance_id="pending", started_seq=10))
        turn = assist.turns["pending"]
        previous = assist.attention_s
        await update(profile=dict(agent=dict(name="Guide"), attention_s=7), mute=True)
        assert assist.profile.agent["name"] == "Guide" and assist.attention_s == previous
        assert turn.revision == 0
        await asyncio.sleep(0)
        assert assist.muted and assist.attention_s == 7 and turn.revision == 1
    finally:
        await driver.hosted.close()


async def first_append():
    sock = Mock(query_params={})
    sock.receive_text = AsyncMock(side_effect=['{"type":"input_audio_buffer.append","audio":"AAA="}', EOFError()])
    conversation = realtime.RealtimeConversation(Service(Scenario([])), sock, {}, "test")
    driver = conversation.driver
    async with driver.conditioner.lock:
        receiver = asyncio.create_task(conversation.receive())
        await asyncio.sleep(0)  # Receive runs until it needs the playback clock.
        assert not driver.queue.empty() and driver.conditioner.playback.cursor == 0
    await asyncio.wait_for(receiver, 1)  # No driver consuming the queue.
    assert driver.conditioner.playback.cursor == 1
    assert conversation.driver.queue.get_nowait() == dict(type="audio_started", ready=None)
    for task in conversation.driver.tasks:
        task.cancel()


async def main():
    cases = scenarios()
    cases["native"] = Scenario([VOICE, LISTEN, Second("delegate", query=QUESTION), RESULT], (QUESTION,), (None,), (ANSWER,))
    cases["quiet"] = Scenario([VOICE, LISTEN, LISTEN], (QUESTION,), ("quiet",))
    await profile_settings()
    await wake_settings()
    await routing()
    await lifecycle()
    await first_append()
    await gpu_cleanup_and_frames()
    for name in ("direct", "delegate", "native", "confirmed", "correction", "addressed", "quiet"):
        results = []
        for mode in ("demo", "hosted", "external"):
            print(name, mode, flush=True)
            async with asyncio.timeout(5):
                results.append(await run(cases[name], mode))
        assert results[0] == results[1] == results[2], results
    async with asyncio.timeout(5):
        await run(cases["direct"], "switch")


if __name__ == "__main__":
    asyncio.run(main())
    print("PASS")
