"""Offline protocol replay and shadow comparison. Run with python tests/test_assist.py."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_assist import (Assist, AudioChunk, Completion, ExternalTranscripts, OpenAICompatibleDecider,
                         RealtimeLink, Request, Transcript, UtteranceCutter, reference_agent)
from sage_assist.transcribe import plausible_transcript, without_prompt

DOCS = ROOT / "docs/protocol/traces"
GOLD = ROOT / "tests/traces"
QUESTION = "What is the capital of France?"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def published(case):
    return read(DOCS / (case + ".realtime.jsonl"))


class Link:
    def __init__(self, events=()):
        self.script = events
        self.sent = []

    async def events(self):
        for e in self.script:
            yield e
            await settle()

    async def send(self, event):
        self.sent.append(event.copy())

    async def aclose(self):
        pass

    def of(self, kind):
        return [e for e in self.sent if e["type"] == kind]


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


class STT:
    def __init__(self, text=QUESTION):
        self.text = text

    async def transcribe(self, audio, *, utterance_id, hints):
        return Transcript(utterance_id, self.text)


class LLM:
    def __init__(self, decisions=(), answer="CONFIRMED"):
        self.decisions = list(decisions)
        self.answer = answer
        self.checks = []
        self.contexts = []

    async def complete(self, messages, *, schema=None, options=None, timeout_s=None):
        note = json.loads(messages[-1]["content"])
        if "latest" in note:
            self.contexts.append(note)
            kind = self.decisions.pop(0) if self.decisions else "leave"
            return Completion(json.dumps(dict(decision=kind, query=note["latest"], form="short")))
        self.checks.append(note["query"])
        return Completion(json.dumps(dict(content=self.answer)))


def speech(uid="u", voice=550, n=1):
    return [dict(type="sage.utterance", started_seq=n, utterance_id=uid, client_samples=[0, 24000]),
            dict(type="sage.unit", input_seq=n, user_speaking=True, voice_ms=voice, utterance_id=uid),
            dict(type="sage.utterance", started_seq=n, ended_seq=n+1, utterance_id=uid),
            dict(type="sage.unit", input_seq=n+1, user_speaking=False, voice_ms=0, utterance_id=uid)]


async def replay():
    for path in DOCS.glob("*.jsonl"):
        events = read(path)
        link = Link(events)
        log = []

        async def agent(request):
            return "Paris."

        await Assist(link, agent=agent, log=log.append).run()
        expected = [e["call_id"] for e in events if e["type"] == "response.function_call_arguments.done"]
        assert [e["item"]["call_id"] for e in link.sent] == expected, path
        assert not any(e["type"] == "assist.error" for e in log), path

    for case, verdict in [("promise_retry", ""), ("transit", "Paris.\nCONFIRMED"),
                          ("transit", "Paris.\nActually, Paris.")]:
        link, llm = Link(), LLM(["delegate"], verdict)
        assist = Assist(link, STT(), llm, checks=True)
        for event in published(case):
            if event["type"] == "sage.command" and event["id"] in ("ask", "check"):
                event["id"] = link.sent[0]["event_id"]
            await assist.handle(event)
            await settle()
        first = link.sent[0]
        assert first["unless_replied"] and first["utterance_id"] == "utt_1" and first["query"] == QUESTION
        if case == "promise_retry":
            assert len(link.sent) == 2 and link.sent[1]["unless_replied_after"] == "item_2"
            assert first["event_id"] != link.sent[1]["event_id"]
        else:
            assert len(llm.checks) == 1 and "It's Paris." in llm.checks[0]
            if "CONFIRMED" in verdict:
                assert len(link.sent) == 1
            else:
                assert len(link.sent) == 2 and link.sent[1]["type"] == "sage.inject"
                assert link.sent[1]["content"] == "Actually, Paris." and link.sent[1]["utterance_id"] == "utt_1"


async def scripted():
    log = []
    await Assist(Link(speech(voice=40)), STT("You"), log=log.append).run()
    await Assist(Link(speech()), STT("Thank you"), log=log.append).run()
    assert [e["type"] for e in log] == ["assist.dropped", "assist.transcript"]
    assert not plausible_transcript("Thank you.", 249) and plausible_transcript("Yes", 150)
    prompt = "This is a meeting. The assistant here is called Robin."
    assert without_prompt(prompt + " Hello there!", prompt) == "Hello there!"

    link = Link(speech() + speech("v", n=3))
    await Assist(link, STT(), LLM(["quiet", "resume"])).run()
    assert [e["on"] for e in link.of("sage.quiet")] == [True, False]

    held = dict(type="sage.reply_held", held_id="h", utterance_id="u")
    muted = dict(type="session.updated", session=dict(sage=dict(mute=True, speak="never")))
    link = Link([muted] + speech() + [held])
    await Assist(link, STT("Hey Robin!"), LLM(["delegate"]), names=["Robin"]).run()
    assert not link.sent

    # Older servers may still hold the answer after a granted hand-over.
    link = Link()
    now = 100.0
    assist = Assist(link, STT(), LLM(["delegate"]), clock=lambda: now)
    for event in [dict(type="session.updated", session=dict(sage=dict(speak="never"))),
                  *speech(), held, dict(type="sage.reply_dropped", held_id="h", reason="granted")]:
        await assist.handle(event)
        await settle()
    hand, = link.of("sage.handover")
    now += 20  # The call deadline will fall after the original grant expires.
    await assist.handle(dict(type="sage.command", id=hand["event_id"], status="applied", call_id="call"))
    await assist.handle(speech("v", n=3)[0])
    await assist.handle(dict(held, held_id="model", kind="model"))
    await assist.handle(dict(held, held_id="other", kind="result", call_id="other"))
    await assist.handle(dict(held, held_id="answer", kind="result", call_id="call"))
    now = assist.turns["u"].granted_at + 132
    await assist.handle(dict(held, held_id="late", kind="result", call_id="call"))
    await assist.handle(dict(type="sage.reply_dropped", held_id="model", reason="replaced"))
    assert set(assist.turns["u"].offers) == {"other", "answer", "late"}
    await assist.handle(dict(type="sage.reply.done", utterance_id="u", reply_id="reply", text="Done",
                             reason="completed", source=dict(kind="result", call_id="call")))
    await assist.handle(dict(held, held_id="later", kind="result", call_id="call"))
    assert [e["sage"] for e in link.of("response.create")] == [dict(held_id="answer")]

    # Speech can finish after a replacement or drop. Never fall back to a
    # grant without a held_id, including when the server rejects a stale one.
    stale = Link()
    wake = Assist(stale, names=["Robin"])
    for event in speech() + [held, dict(type="sage.reply_dropped", held_id="h", reason="stale")]:
        await wake.handle(event)
    await wake.transcript(Transcript("u", "Hey Robin"))
    assert not stale.sent
    await wake.handle(dict(held, held_id="h2"))
    await wake.handle(dict(type="sage.command", id=stale.sent[0]["event_id"], status="rejected", reason="stale_held"))
    await wake.transcript(Transcript("u", "Hey Robin!"))
    assert [e["sage"] for e in stale.sent] == [{"held_id": "h2"}]

    external = ExternalTranscripts()
    link = Link()
    llm = LLM(["delegate", "delegate"])

    async def events():
        for event in speech() + [held] + speech("v", n=3):
            yield event
        external.submit(Transcript("v", "Hey Robin, answer B"))
        await settle()
        external.submit(Transcript("u", "Hey Robin, answer A"))
        await settle()
        yield dict(held, held_id="new", utterance_id="v")
        yield dict(held, held_id="new", utterance_id="v")
        external.submit(Transcript("v", "Hey Robin, revised B"))
        await settle()

    link.events = events
    log = []
    await Assist(link, external, llm, names=["Robin"], log=log.append).run()
    assert [e["utterance_id"] for e in link.of("sage.handover")] == ["v", "u"]
    assert [e["sage"] for e in link.of("response.create")] == [dict(held_id="new")]
    assert [e["text"] for e in log if e["type"] == "assist.transcript"][-1].endswith("revised B")

    call = dict(type="response.function_call_arguments.done", call_id="one", name="ask_agent",
                arguments=json.dumps(dict(request=QUESTION)), sage=dict(utterance_id="u"))
    requests = []

    async def agent(request):
        requests.append(request)
        return "Paris."

    partial = dict(type="sage.unit", input_seq=3, action="speak", text="I'll ask the backend", utterance_id="u")
    link = Link(speech() + [partial, call, call])
    assist = Assist(link, STT(), agent=agent, early_handoff=True, camera=True)
    await assist.frame(b"jpeg")
    await assist.run()
    assert len(requests) == 1 and requests[0].call_id == "early_u" and requests[0].frames == ((3, b"jpeg"),)
    outputs = [e["item"] for e in link.sent if e["item"]["type"] == "function_call_output"]
    assert len(outputs) == 1 and json.loads(outputs[0]["output"]) == {"reply": "Paris."}


def cutting():
    cutter = UtteranceCutter()
    cutter.append(b"aa"*24000 + b"bb"*24000)
    cuts = [cut for e in published("alignment") if (cut := cutter.feed(e))]
    assert len(cuts) == 1 and cuts[0].audio.pcm == b"aa"*24000, "filler must not eat future audio"
    cutter = UtteranceCutter(10)
    cutter.append(b"aa"*10 + b"bb"*20 + b"cc"*10)
    cutter.feed(dict(type="sage.utterance", utterance_id="u", started_seq=2, client_samples=[10, 20]))
    for n in [2, 3, 4]:
        if n == 4:
            cutter.feed(dict(type="sage.utterance", utterance_id="u", started_seq=2, ended_seq=4))
        cut = cutter.feed(dict(type="sage.unit", input_seq=n, user_speaking=n < 4, voice_ms=125,
                               client_samples=[10*n-10, 10*n]))
    assert cut.voice_ms == 250 and cut.audio.pcm == b"aa"*3 + b"bb"*20 + b"cc"*3

    cutter = UtteranceCutter(10)
    cutter.append(b"aa"*250)
    cutter.feed(dict(type="sage.utterance", utterance_id="u", started_seq=1, client_samples=[0, 10]))
    for n in range(1, 26):
        if n == 25:
            cutter.feed(dict(type="sage.utterance", utterance_id="u", started_seq=1, ended_seq=25))
        cut = cutter.feed(dict(type="sage.unit", input_seq=n, user_speaking=n < 25, voice_ms=500,
                               client_samples=[10*n-10, 10*n]))
    assert len(cut.audio.pcm) == 86


async def shadow():
    # /ws records the supervisor and check verdicts. Realtime omits those
    # and sometimes units. Replay each transport with the same stub decisions.
    for ws in GOLD.glob("*.ws.jsonl"):
        name = ws.name.split(".")[0]
        gold = read(ws)
        assert [e["type"] for e in gold[:2]] == ["ready", "session.updated"]
        if (DOCS / f"{name}.realtime.jsonl").exists() or not gold[1]["session"]["sage"].get("hosted_assist"):
            continue
        decisions = [e for e in gold if e["type"] == "supervisor"]
        checks = [e for e in gold if e["type"] == "answer" and e.get("check")]
        for path in [ws, GOLD / f"{name}.realtime.jsonl"]:
            link, log = Link(), []
            # Mirror tests/test_traces.py inputs independently of the expected outputs.
            script = {"delegate": ["delegate"], "model_delegate": ["delegate"],
                      "confirmed": ["delegate"], "correction": ["delegate"], "promise": ["leave", "delegate"]}
            verdict = "Paris.\nActually, it's Paris." if name == "correction" else "Paris.\nCONFIRMED"
            llm = LLM(script.get(name, ["leave"]), verdict)
            stt = STT("You") if name == "noise" and path == ws else None
            assist = Assist(link, stt, llm, checks=True, names=["Robin"] if name == "addressed" else (),
                            promise_delay=0, log=log.append)
            recording = read(path)
            for e in recording:
                kind = e["type"]
                if kind in ("heard", "conversation.item.input_audio_transcription.completed"):
                    await assist.transcript(Transcript(e.get("item_id", e.get("utterance_id")),
                                                       e.get("text", e.get("transcript"))))
                elif kind in ("unit", "sage.unit", "sage.utterance", "sage.reply.done", "sage.reply_held", "held"):
                    if kind == "held":
                        e = dict(e, type="sage.reply_held", held_id=e["id"])
                    if kind == "unit":
                        e = dict(e, type="sage.unit")
                    await assist.handle(e)
                elif kind in ("request", "response.function_call_arguments.done") and e.get("sage", {}).get("origin") == "model":
                    await assist.handle(dict(type="response.function_call_arguments.done", name="ask_agent",
                                             call_id=e.get("task_id", e.get("call_id")), sage=e["sage"],
                                             arguments=e.get("arguments", json.dumps(dict(request=e.get("query"))))))
                await settle()
                if assist.replies and assist.pending and link.of("sage.handover")[-1].get("unless_replied"):
                    rid = next(iter(assist.replies))
                    await assist.handle(dict(type="sage.command", id=link.sent[0]["event_id"], status="covered",
                                             reason="model_replied", reply_id=rid))
                    await settle()
            assert not [e for e in log if e["type"] == "assist.error"], path
            assert [e["query"] for e in link.of("sage.handover")] == [
                e["query"] for e in decisions if e["decision"] == "delegate"], path
            assert [e["on"] for e in link.of("sage.quiet")] == [
                e["quiet"] for e in decisions if e["decision"] in ("quiet", "resume")], path
            assert [e["confirmed"] for e in log if e["type"] == "assist.check"] == [e["confirmed"] for e in checks], path
            assert [e["content"] for e in link.of("sage.inject")] == [e["content"] for e in checks if not e["confirmed"]], path
            grants = [e.get("held_id", e.get("id")) for e in recording
                      if name == "addressed" and e.get("reason") == "granted"]
            assert [e["sage"]["held_id"] for e in link.of("response.create")] == grants, path
            if stt:
                assert [e["text"] for e in log if e["type"] == "assist.dropped"] == ["You"]
            if name == "promise":
                assert link.sent[0]["unless_replied_after"] == "item_3" and llm.contexts[-1]["promised"] == "Let me check."


async def adapters():
    # No transport packages needed, even for the handshake and plain retry.
    sent = []
    incoming = asyncio.Queue()
    for event in published("alignment")[:2]:
        incoming.put_nowait(json.dumps(event))

    class Closed(Exception):
        pass

    class Socket:
        async def recv(self):
            raw = await incoming.get()
            if raw is None:
                raise Closed()
            return raw

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def close(self):
            incoming.put_nowait(None)

    async def connect(url, **kwargs):
        assert url == "ws://local/v1/realtime"
        return Socket()

    with patch.dict(sys.modules, {"websockets": SimpleNamespace(connect=connect),
                                  "websockets.exceptions": SimpleNamespace(ConnectionClosedOK=Closed)}):
        link = await RealtimeLink.connect("ws://local")
        assert sent[0]["session"]["sage"] == {"assists": "client", "units": True}
        await link.append(b"aa")
        assert sent[1]["audio"] == "YWE=" and sent[1]["event_id"]
        task = asyncio.create_task(link.command(dict(type="sage.handover", event_id="x", query=QUESTION)))
        for seq, status in enumerate(["queued", "applied"], 3):
            incoming.put_nowait(json.dumps(dict(type="sage.command", seq=seq, id="x", status=status)))
            await settle()
            if status == "queued":
                assert not task.done()
        assert (await task)["status"] == "applied" and sent[-1]["event_id"] == "x"
        await link.aclose()
        assert [e["seq"] async for e in link.events()] == [1, 2, 3, 4]

        created, updated = published("alignment")[:2]
        updated["session"]["sage"]["profile_set"] = True
        for event in (created, updated):
            incoming.put_nowait(json.dumps(event))
        profile = dict(agent=dict(name="Robin"))
        link = await RealtimeLink.connect("ws://local", profile=profile)
        assert sent[-1]["session"]["sage"]["profile"] == profile and "profile" not in link.settings
        await link.aclose()

        for event in published("alignment")[:2]:
            incoming.put_nowait(json.dumps(event))
        link = await RealtimeLink.connect("ws://local", consume_events=False)
        assert link.queue is None
        for operation in [link.wait("x", timeout_s=.01), link.command(dict(type="sage.quiet"), timeout_s=.01)]:
            try:
                await operation
                assert False
            except TimeoutError:
                pass
        incoming.put_nowait(json.dumps(dict(type="error", seq=3, error=dict(event_id="bad", message="invalid"))))
        try:
            await link.wait("bad", timeout_s=1)
            assert False
        except ValueError as error:
            assert "invalid" in str(error)
        incoming.put_nowait("invalid JSON")
        try:
            await link.wait("pending", timeout_s=1)
            assert False
        except ConnectionError:
            pass
        await link.aclose()

    bodies = []

    class HTTP:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            assert url == "http://local/v1/chat/completions"
            bodies.append(json.copy())
            return SimpleNamespace(status_code=400 if len(bodies) == 1 else 200, raise_for_status=lambda: None,
                                   json=lambda: dict(choices=[dict(message=dict(content="Paris."))]))

    with patch.dict(sys.modules, {"httpx": SimpleNamespace(AsyncClient=lambda **kw: HTTP())}):
        llm = OpenAICompatibleDecider("http://local/v1/", "local", extra={"temperature": .3})
        agent = reference_agent(llm, {"reasoning_effort": "low"})
        assert await agent(Request("call", QUESTION, "u", frames=((1, b"jpeg"),))) == "Paris."
        assert bodies[0]["response_format"]["type"] == "json_schema"
        assert "response_format" not in bodies[1] and "temperature" not in bodies[1]
        assert bodies[1]["reasoning_effort"] == "low"
        assert bodies[1]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    source = ExternalTranscripts()
    source.submit(Transcript("u", "First"))
    source.submit(Transcript("u", "Revision"))
    assert (await source.transcribe(AudioChunk(b""), utterance_id="u", hints=[])).text == "Revision"


async def failures():
    from sage_assist.supervisor import consult, Decision

    call = dict(type="response.function_call_arguments.done", call_id="bad", name="ask_agent", arguments="[")
    log = []
    link = Link([{}, dict(type="sage.utterance"), call, call] + speech())
    assist = Assist(link, log=log.append)
    await assist.run()
    assert assist.current == "u" and len(link.sent) == 1
    assert json.loads(link.sent[0]["item"]["output"])["error"]
    assert len([e for e in log if e["type"] == "assist.error"]) == 3

    for status in ["expired", "rejected", "cancelled", "applied", "covered"]:
        link = Link()
        assist = Assist(link, STT(), LLM(["delegate"]), log=log.append)
        for event in speech():
            await assist.handle(event)
        await settle()
        # A call sends an expired hand-over again twice at most: three attempts in all.
        for _ in range(3 if status == "expired" else 1):
            await assist.handle(dict(type="sage.command", id=link.sent[-1]["event_id"], status=status))
        assert len(link.sent) == (3 if status == "expired" else 1)
        assert assist.turns["u"].asked == (status in ("applied", "covered"))
        if not assist.turns["u"].asked:
            assert log[-1]["type"] == "assist.handover_failed"

    class Broken:
        async def complete(self, *args, **kwargs):
            raise TimeoutError()

    assert await consult(Broken(), {}) == Decision("leave")
    llm = LLM(["delegate"])
    reply = dict(type="sage.reply.done", utterance_id="u", reply_id="r", reason="completed",
                 source=dict(kind="model"), text="Let me check.")
    link = Link(speech() + [reply])
    await Assist(link, decider=llm, promise_delay=0).run()
    assert llm.contexts[0]["latest"] == reply["text"] and set(link.sent[0]) == {"type", "event_id", "utterance_id", "query"}

    stopped = asyncio.Event()

    async def slow(request):
        try:
            await asyncio.sleep(110)
        finally:
            stopped.set()

    assist = Assist(Link([dict(call, arguments=json.dumps(dict(request=QUESTION)))]), agent=slow)
    await asyncio.wait_for(assist.run(), 1)
    assert stopped.is_set() and not assist.tasks


async def streaming():
    log, seen, boundaries = [], [], []
    source = ExternalTranscripts()
    link = Link()

    async def events():
        yield speech()[0]
        source.submit(Transcript("missing", QUESTION))
        source.submit(Transcript("u", QUESTION))
        await settle()
        assert "missing" not in assist.waiting and "u" in assist.waiting
        assert asyncio.current_task() not in assist.tasks and assist.tasks
        with patch("sage_assist.assist.WAIT_SECONDS", 0):
            source.submit(Transcript("u", "temporary"))
            await settle()
            assert not assist.waiting
        source.submit(Transcript("u", QUESTION))
        await settle()
        for event in speech()[1:]:
            yield event
        await settle()
        assert not assist.waiting and assist.turns["u"].text == QUESTION

    link.events = events
    assist = Assist(link, source, log=log.append, on_event=seen.append, on_utterance=boundaries.append)
    await assist.run()
    assert assist.cutter is None and seen == speech() and boundaries == speech()[::2]
    assert log[0]["type"] == "assist.error" and not assist.tasks

    chunks = []

    class Chunks:
        async def transcribe(self, audio, *, utterance_id, hints):
            assert utterance_id == "u" and audio.rate == 10
            chunks.append(audio.pcm)
            return Transcript("u", "part " + str(len(chunks)))

    assist = Assist(Link(), Chunks(), rate=10)
    await assist.append(b"aa"*430)
    await assist.handle(dict(speech()[0], client_samples=[0, 10]))
    for n in range(1, 44):
        if n == 43:
            await assist.handle(dict(speech()[2], ended_seq=n))
        await assist.handle(dict(speech()[1], input_seq=n, user_speaking=n < 43, client_samples=[10*n-10, 10*n]))
        await settle()
        if n in (20, 40):
            assert len(chunks) == n // 20
    assert list(map(len, chunks)) == [400, 400, 46]
    assert list(assist.lines) == [("u", "You: part 1 part 2 part 3")]

    llm, link = LLM(["delegate"]), Link()

    async def typed(event):
        if event.get("source") == "text" and "ended_seq" not in event:
            await assist.transcript(Transcript(event["utterance_id"], QUESTION))

    with patch.object(RealtimeLink, "connect", return_value=link) as connect:
        assist = await Assist.connect("ws://local", decider=llm, names=["Sage"], on_utterance=typed)
        connect.assert_awaited_once_with("ws://local", speak="never")
    await assist.reseed([("user", "Hi"), ("assistant", "Hello")])
    assert [e["item"]["role"] for e in link.of("conversation.item.create")] == ["user", "assistant"]
    await assist.handle(dict(speech()[0], source="text"))
    await assist.handle(speech("v")[0])
    await settle()
    # In a call a late delegation keeps the default lifetime, and no reply covers it.
    assert llm.contexts[0]["latest"] == QUESTION
    assert set(link.sent[-1]) == {"type", "event_id", "utterance_id", "query"}
    # In a call an expired hand-over is sent again, also when its utterance is no longer the current one.
    await assist.handle(dict(type="sage.command", id=link.sent[-1]["event_id"], status="expired"))
    assert len(link.of("sage.handover")) == 2 and link.sent[-1]["utterance_id"] == "u"
    for i in range(300):
        await assist.handle(speech(str(i))[0])
    assert len(assist.turns) <= 256 and "u" not in assist.turns


async def defaults():
    import tomllib
    import numpy as np
    from sage_assist import WhisperTranscriber
    from sage_assist.supervisor import consult

    project = tomllib.loads((ROOT / "sage_assist/pyproject.toml").read_text())["project"]
    deps = " ".join(project["dependencies"])
    assert "numpy" in deps and "torch" not in deps and "sage-realtime" not in deps
    assert "soundfile" in str(project["optional-dependencies"]["demo"])
    assert "faster-whisper" in str(project["optional-dependencies"]["whisper"])

    temperatures = []

    class Capture(LLM):
        async def complete(self, messages, **kwargs):
            temperatures.append(kwargs["options"]["temperature"])
            return await super().complete(messages, **kwargs)

    await consult(Capture(), dict(latest=QUESTION))
    await reference_agent(Capture())(Request("id", QUESTION, "u"))
    assert temperatures == [0, .3]

    levels = []

    def decode(samples, language, **kwargs):
        assert language == "fr" and len(samples) == 16000
        levels.append(np.std(samples[100:-100]))
        return [], None

    model = SimpleNamespace(transcribe=decode)
    with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=lambda *a, **kw: model)}):
        stt = WhisperTranscriber("local", language="fr")
        for freq in (1000, 10000):
            pcm = (30000 * np.sin(2*np.pi*freq*np.arange(24000)/24000)).astype("<i2").tobytes()
            await stt.transcribe(AudioChunk(pcm), utterance_id="u", hints=[])
    assert levels[0] > .5 and levels[1] < .001


async def pending_cleanup():
    for status, key in [("cancelled", "hand"), ("expired", "call"), ("rejected", "hand"), ("never", None)]:
        link = Link()
        assist = Assist(link)
        await assist.handle(speech()[0])
        turn = assist.turns["u"]
        turn.granted = True
        assist.pending["hand"] = turn
        await assist.handle(dict(type="sage.command", id="hand", status="applied", call_id="call"))
        assert turn.pending_call == "call"
        if key:
            await assist.handle(dict(type="sage.command", id=key, status=status))
        else:
            await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
        assert turn.pending_call is None
        await assist.handle(dict(type="sage.reply_held", held_id="h", kind="result", call_id="call", utterance_id="u"))
        assert not link.sent


async def call_deadline():
    now = 50.0
    link = Link()
    assist = Assist(link, clock=lambda: now)
    await assist.handle(speech()[0])
    turn = assist.turns["u"]
    turn.granted = True
    assist.pending["hand"] = turn
    await assist.handle(dict(type="sage.command", id="hand", status="applied", call_id="call"))
    offer = dict(type="sage.reply_held", kind="result", call_id="call", utterance_id="u")
    now += 119
    await assist.handle(dict(offer, held_id="early"))
    now += 1
    await assist.handle(dict(offer, held_id="late"))
    assert [event["sage"]["held_id"] for event in link.sent] == ["early"]


async def main():
    await call_deadline()
    await pending_cleanup()
    await failures()
    await streaming()
    await defaults()
    await adapters()
    cutting()
    await replay()
    await scripted()
    await shadow()
    print("PASS")


if __name__ == "__main__":
    asyncio.run(main())
