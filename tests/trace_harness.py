"""Script the edges of the server. Run the actual websocket handlers and Dialogue."""
import asyncio
import base64
import json
import selectors
import sys
from collections import deque
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from fastapi import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime import dialogue, engine  # noqa: E402
from sage_realtime.engine import Session as ModelSession  # noqa: E402
from sage_realtime.server import app, realtime  # noqa: E402


@dataclass
class Second:
    action: str = "listen"
    text: str = ""
    end_of_turn: bool = False
    user_speaking: bool = False
    plain_ms: int = 0
    query: str | None = None
    audio: tuple = ()
    speech_done: bool = True
    delay: float = 1.0                    # elapsed since previous input
    typed: str | None = None
    filler: bool = False
    defer: bool = False
    mic: np.ndarray | None = None
    controls: tuple = ()                  # sent just before this second


@dataclass
class Scenario:
    steps: list[Second]
    transcripts: tuple = ()
    decisions: tuple = ()                 # None leaves it alone, a query delegates
    answers: tuple = ()                   # backend or client function output
    speak: str = "always"
    names: tuple = ()
    assists: str = "server"
    checks: bool | None = None
    answer_delay: float = 0
    seeds: tuple = ()  # expected text fragments in held context steps before first input
    trailing: tuple = ()  # extra messages without a model step


class Clock(selectors.DefaultSelector):
    """No real I/O. When asyncio would block, skip to its next timer."""
    now = 100.0

    def select(self, timeout=None):
        assert timeout is not None, "no timer left to advance the script"
        self.now += timeout
        return []

    def monotonic(self):
        return self.now

    def monotonic_ns(self):
        return int(self.now * 1e9)


class Session(engine.SessionOperations):
    frames_seen = 0

    def __init__(self, runtime, prompt, **options):
        thinker = SimpleNamespace(turn_ended=True, segment_images=[], forget_frames=lambda keep: 0)
        self.n = 0
        self.inbox = engine.ResultInbox(policy="quiet")
        super().__init__(runtime, thinker, inbox=self.inbox, interruption=options.get("interruption"))

    def count_tokens(self, text):
        return len(text.split())

    def expect_reply(self):
        pass

    def cut_speech(self):
        self._tail_open = False

    def close(self):
        pass

    def warm_up_g(self):
        self.listener = Mock()
        self.thinker.hear_g = Mock(return_value=iter(()))
        self.thinker.act_g = Mock(return_value=iter(()))
        yield from ModelSession.warm_up_g(self)
        samples, = self.listener.hear.call_args.args
        assert samples.shape == (16000,) and samples.dtype == np.float32 and not samples.any()
        self.thinker.hear_g.assert_called_once_with(self.listener.hear.return_value)
        self.thinker.act_g.assert_called_once_with(force="listen")
        self.rt.warm_ups.append(self.n)

    def step_g(self, samples, *, results, hold, ask, **options):
        yield from ()
        if self.n < len(getattr(self.rt, "seeds", ())):
            assert hold and self.rt.seeds[self.n] in options["text"]
            step = Second()
        else:
            step = self.rt.steps.popleft()
        if frames := options.get("frames"):
            self.thinker.segment_images.append(frames)
        self.n += 1
        action, text, query, forced = step.action, step.text, step.query, None
        scores = dict(listen=0, speak=1 if action == "speak" else -1, delegate=-5)
        self.index = self.n
        if step.defer:
            self.inbox.policy = "after-reply"
            self.inbox.last_speech_unit = self.index
        if options.get("before_release"):
            options["before_release"](step.user_speaking)
        results = self.release_results(results, step.user_speaking)
        if options.get("allow_result") and results:
            hold = False
        assert bool(results) == (action in ("result", "error_result", "listen_result")), f"unexpected result timing at second {self.n}"
        if hold:
            action, text, query, forced = "listen", "", None, "listen"
        elif ask:
            action, text, query, forced = "delegate", "", ask, "delegate"
        elif results:
            assert len(results) == 1 and results[0].status == ("error" if action == "error_result" else "ok")
            action, text = ("listen", "") if action == "listen_result" else ("speak", results[0].content)
        speaking = action == "speak"
        self.thinker.turn_ended = not speaking or step.end_of_turn
        self._tail_open = not step.speech_done
        return engine.Unit(self.n, action, text=text, query=query, forced=forced, scores=scores,
                           end_of_turn=speaking and step.end_of_turn, speech_done=step.speech_done,
                           audio=np.array(step.audio, np.float32) if speaking else None,
                           user_speaking=step.user_speaking, gate=dict(plain_ms=step.plain_ms),
                           released=[r.task_id for r in results])


class Service:
    cfg = dict(token=None, tail="spread", vision=False, assist_bias=0, assist_units=0, assist_after=0,
               assist_min_speech_ms=0, barge_in=True, record_default=False,
               max_session_seconds=600, idle_seconds=120, frame_memory=0,
               context_window=(0, 0), tail_interrupt_rms=0.01, result_playback_slack=0.5, max_pending_requests=4)
    voices = {"default": "fake"}
    default_voice = "default"
    prompt = ""
    batcher = None
    served = 0

    def __init__(self, case, *, reference=None, cfg=None):
        self.reference = reference
        self.cfg = cfg or self.cfg
        self.answer_delay = case.answer_delay
        self.active = set()
        self.runtime = SimpleNamespace(warm_ups=[], seeds=case.seeds, steps=deque(case.steps), llm=None,
                                       details={}, vocoder=SimpleNamespace(voice="fake"))
        self.store = Mock()
        self.answers = deque(case.answers)

    def admission(self):
        return True, ""

    def note_wait(self, seconds):
        pass

    async def on_gpu(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class Models:
    def __init__(self, case):
        self.texts = deque(case.transcripts)
        self.decisions = deque(case.decisions)
        self.answers = deque(case.answers)
        self.audio = []

    async def transcribe(self, audio, *, utterance_id, hints):
        from sage_assist import Transcript

        self.audio.append(audio)
        return Transcript(utterance_id, self.texts.popleft())

    async def complete(self, messages, *, schema, **kwargs):
        from sage_assist import Completion

        if "decision" in schema["properties"]:
            choice = self.decisions.popleft()
            kind = choice if choice in ("quiet", "resume") else "delegate" if choice else "leave"
            return Completion(json.dumps(dict(decision=kind, query=choice or "")))
        return Completion(json.dumps(dict(content=self.answers.popleft())))


class Socket:
    query_params = headers = {}
    client = None

    def __init__(self, service):
        self.service = service
        self.inbox = asyncio.Queue()
        self.events = []

    async def accept(self):
        pass

    async def close(self):
        pass

    async def receive_text(self):
        message = await self.inbox.get()
        if message is None:
            raise WebSocketDisconnect()
        return json.dumps(message)

    async def send_text(self, raw):
        event = json.loads(raw)
        if event["type"] == "unit":
            for key in ("latency", "waited", "compute"):
                event.pop(key, None)
        self.events.append(event)
        if event["type"] == "response.function_call_arguments.done" or (
                event["type"] == "request" and not getattr(self.service, "reference", None)):
            assert event.get("name", "ask_agent") == "ask_agent"
            output = json.dumps(dict(reply=self.service.answers.popleft()))
            item = dict(type="function_call_output", call_id=event.get("call_id", event.get("task_id")), output=output)
            answer = dict(type="conversation.item.create", item=item)
            if self.service.answer_delay:
                asyncio.get_running_loop().call_later(self.service.answer_delay, self.inbox.put_nowait, answer)
            else:
                self.inbox.put_nowait(answer)

    async def feed(self, case, rt):
        options = dict(speak=case.speak, names=case.names)
        if case.seeds:
            options["profile"] = dict(agent=dict(name="Guide"), tell_model="seed")
        send = self.inbox.put_nowait
        if case.assists == "client":
            options.update(assists="client", units=True)
        send(dict(type="session.update", session=dict(sage=options)) if rt else
             dict(type="hello", sage=options) if case.assists == "client" else dict(type="hello", **options))
        for seq, step in enumerate(case.steps, 1):
            await asyncio.sleep(step.delay)
            for command in step.controls:
                kind = command["type"]
                command = dict(command, event_id=command.get("event_id", f"cmd_{seq}_{kind}"))
                if command.pop("omit_id", False):
                    del command["event_id"]
                if kind == "grant" and command.get("held_id") == "first":
                    held = next(e for e in self.events if e["type"] in ("sage.reply_held", "held"))
                    command["held_id"] = held.get("held_id", held.get("id"))
                if kind == "input_audio_buffer.append" and not rt:
                    continue
                if kind in ("response.cancel", "session.update", "sage.playback", "conversation.item.create", "input_audio_buffer.append"):
                    send(command)
                elif kind == "units":
                    if rt:
                        send(dict(type="session.update", session=dict(sage=dict(units=command["on"]))))
                elif rt:
                    if kind == "grant":
                        send(dict(command, type="response.create", sage=dict(held_id=command["held_id"]) if "held_id" in command else {}))
                    else:
                        send(dict(command, type="sage." + kind))
                else:
                    send(command)
            if step.filler:
                continue
            if step.typed:
                item = dict(type="message", role="user", content=[dict(type="input_text", text=step.typed)])
                send(dict(type="conversation.item.create", item=item) if rt else dict(type="text", text=step.typed))
                continue
            level = 0.1 if step.user_speaking else 0
            if rt:
                pcm = (np.full(24000, int(level * 32768), "<i2") if step.mic is None
                       else (step.mic.clip(-1, 1)*32767).astype("<i2"))
                send(dict(type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode()))
            else:
                pcm = np.full(16000, level, "<f4") if step.mic is None else step.mic.astype("<f4")
                send(dict(type="audio", seq=seq, data=base64.b64encode(pcm).decode()))
        for message in case.trailing:
            send(message)
        await asyncio.sleep(0.5)
        send(None if rt else dict(type="stop"))


async def run(case, path, clock, session_factory=Session, cfg=None, batched=False):
    from sage_realtime.server import hosted

    ids = count(1)
    models = Models(case)
    reference = None
    if case.assists == "server":
        reference = hosted.Reference(dict(checks=case.checks, llm=dict(model="fake"), whisper=dict(model="fake")),
                                     decider_factory=lambda **kw: models, transcriber_factory=lambda **kw: models)
    service = Service(case, reference=reference, cfg=cfg)
    if batched:
        from sage_realtime.thinker import drive

        async def run_step(make_generator):
            await asyncio.sleep(0)  # let the receiver queue input during startup
            return drive(make_generator(), None)

        service.batcher = Mock()
        service.run_step = run_step
    models.answers = service.answers
    sock = Socket(service)
    server = app.create_app(service.cfg, service_factory=lambda cfg: service, session_factory=session_factory,
                            clock=clock.monotonic, uuid_factory=lambda: SimpleNamespace(hex=f"{next(ids):08x}" + "0" * 24))
    handler = next(route.endpoint for route in server.routes if route.path == path)
    async with asyncio.timeout(90):
        await asyncio.gather(handler(sock), sock.feed(case, path == "/v1/realtime"))
    trace = service.store.open.return_value
    expected = service.cfg.get("prime_silence_units", 2) if case.steps else 0
    assert service.runtime.warm_ups == [len(case.seeds)] * expected
    total = len(case.steps) + len(case.seeds)
    trace.close.assert_called_once_with(reason="left" if path == "/v1/realtime" else "stopped", units=total, frames_seen=0)
    for call in trace.event.call_args_list:
        assert call.args[1].get("type") != "assist.error", call
    assert not (models.texts or models.decisions or service.answers or service.runtime.steps), "unused script"
    assert [e["seq"] for e in sock.events] == list(range(1, len(sock.events) + 1))
    return sock.events


def replay(case, path, **options):
    clock = Clock()
    loop = asyncio.SelectorEventLoop(clock)
    loop.time = clock.monotonic
    errors = []
    loop.set_exception_handler(lambda loop, context: errors.append(context))
    with asyncio.Runner(loop_factory=lambda: loop) as runner:
        events = runner.run(run(case, path, clock, **options))
    assert not errors, errors
    return events
