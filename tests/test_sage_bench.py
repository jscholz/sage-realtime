"""Real-time localhost sessions with scripted CPU generation."""
import asyncio
import base64
import io
import json
import subprocess
import sys
import os
import unittest
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import soundfile as sf
import websockets

from test_hosted import Socket
from test_echo_protocol import speech_gate
from acoustics import speech
from trace_harness import Scenario, Second, Service, Session, app, engine
from sage_bench.acoustics import Microphone, estimate, rms
from sage_realtime.echo import _msc
from sage_bench.runner import run
from sage_bench.tts import PiperCommand, TestTone
from sage_bench.__main__ import main
from sage_bench.metrics import failures, summarize
from sage_bench.scenario import ScriptedDecider, load
from sage_bench.transport import SageRealtimeTransport


class Model(Session):
    def step_g(self, samples, *, results, **kwargs):
        if results:
            self.rt.steps[0] = Second("result", end_of_turn=True, audio=speech("charcoal", self.rt.reply_seconds))
        elif self.rt.gate and kwargs.get("playing"):
            # Exercise Dialogue's real tail-cut decision on the prepared mic.
            _, gate, speaking, _ = self.gate_input(samples, True, kwargs.get("near_end"))
            self.rt.steps[0] = Second(user_speaking=speaking and gate["speech"], plain_ms=gate["plain_ms"])
        return (yield from super().step_g(samples, results=results, **kwargs))


async def exercise(name, *, mode=None, **settings):
    case = load(name)
    case["settings"]["input"].update(settings)
    if mode:
        case["acoustics"]["mode"] = mode
    meeting = name == "meeting_handover"
    late = name == "call_delegate_after_reply"
    if not meeting:
        case["seconds"] = 14 if late else 10
    if name == "converging":
        case["restart_at"] = 7.5
    steps = [Second() for _ in range(case["seconds"])]
    if meeting:
        for line in case["lines"]:
            i = line["at"]
            steps[i] = Second(user_speaking=True, plain_ms=700)
            steps[i+1] = Second("speak", "Held", end_of_turn=True)
    elif late:
        # The voice completes its own reply two seconds before the transcript, and so before the delegation.
        case["agent"]["delay"] = 3
        steps[1] = Second(user_speaking=True, plain_ms=700)
        steps[2] = Second("speak", "They do things.", end_of_turn=True, audio=np.full(4800, .1))
    elif name in ("double_talk_barge", "late_barge"):
        case["lines"][0]["wav"] = str(Path(__file__).parent / "live/ask_bread.wav")
        case["lines"][0]["level"] = .08
        if name == "double_talk_barge":
            steps[6] = Second(user_speaking=True, plain_ms=700)
    elif name == "followup_attention":
        for i in (0, 4):
            steps[i] = Second(user_speaking=True, plain_ms=700)
            steps[i+1] = Second("speak", "Held", end_of_turn=True)
            steps[i+2] = Second("speak", "Answer", end_of_turn=True, audio=np.full(4800, .1))

    async def client(url):
        transport = SageRealtimeTransport(url, active_assist=bool(case.get("active_assist")))
        result = await run(case, transport, tts=TestTone())
        if late:
            result["compared"] = transport.decider.compared
        if name == "converging":
            assert any(e["status"] == "applied" for e in transport.link.outcomes.values())
        return result

    return await session(steps, client, detect=name in ("converging", "late_barge"),
                         reply_seconds=10 if name == "late_barge" else 4)


async def session(steps, client, socket_type=Socket, *, detect=False, reply_seconds=4):
    fake = Service(Scenario(steps))
    fake.runtime.gate = speech_gate() if detect else None
    fake.runtime.reply_seconds = reply_seconds
    with patch.object(app, "Store", return_value=fake.store):
        server = app.create_app({**app.DEFAULTS, **fake.cfg, "voice": "fake"})
    service = server.state.service
    service.runtime, service.on_gpu, service.admission = fake.runtime, fake.on_gpu, fake.admission
    handler = next(r.endpoint for r in server.routes if r.path == "/v1/realtime")

    async def serve(socket):
        await handler(socket_type(socket))

    async with websockets.serve(serve, "127.0.0.1", 0) as listener:
        url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}/v1/realtime"
        m = await client(url)
    assert not fake.runtime.steps
    return m


class CaptureTest(unittest.TestCase):
    def test_save_capture(self):
        sent = bytearray()
        playback = []

        class RecordingSocket(Socket):
            def __init__(self, socket):
                super().__init__(socket)

                async def receive():
                    text = await socket.recv()
                    event = json.loads(text)
                    if event["type"] == "input_audio_buffer.append":
                        sent.extend(base64.b64decode(event["audio"]))
                    elif event["type"] == "sage.playback":
                        event.pop("event_id", None)
                        playback.append(dict(event, sent_sample=len(sent) // 2))
                    return text

                self.receive_text = receive

        async def client(url):
            output = io.StringIO()
            with patch("sys.argv", ["sage_bench", "--url", url, "--seconds", "3", "--echo", "raw",
                                    "--save-capture", str(directory)]), redirect_stdout(output):
                await asyncio.to_thread(main)
            return json.loads(output.getvalue())

        with TemporaryDirectory(dir=".") as tmp:
            directory = Path(tmp) / "capture"
            steps = [Second("speak", "Answer", end_of_turn=True, audio=np.full(13200, .1)),
                     Second(), Second()]
            with patch.object(engine, "Session", Model):
                result = asyncio.run(session(steps, client, RecordingSocket))
            self.assertEqual({p.name for p in directory.iterdir()},
                             {"mic-as-sent.wav", "reference.wav", "replies.jsonl",
                              "playout.jsonl", "events.jsonl", "result.json"})
            for path in directory.iterdir():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads((directory / "result.json").read_text()), result)
            mic, rate = sf.read(directory / "mic-as-sent.wav", dtype="int16")
            ref, ref_rate = sf.read(directory / "reference.wav", dtype="int16")
            self.assertEqual((rate, ref_rate, mic.shape, ref.shape), (24000, 24000, (72000,), (72000,)))
            self.assertEqual(mic.astype("<i2").tobytes(), sent)

            def rows(name):
                return [json.loads(line) for line in (directory / name).read_text().splitlines()]

            chunk, = rows("replies.jsonl")
            start = chunk["start_sample"]
            self.assertGreaterEqual(start, chunk["at_sample"])
            expected = np.zeros_like(ref)
            expected[start:start+13200] = 3276
            np.testing.assert_array_equal(ref, expected)
            events = rows("events.jsonl")
            self.assertEqual(events[0]["type"], "session.created")
            delta, = [e for e in events if e["type"] == "response.output_audio.delta"]
            self.assertNotIn("delta", delta)
            self.assertEqual(delta["audio_bytes"], 26400)
            self.assertEqual(delta["received_at"], chunk["received_at"])
            reports = rows("playout.jsonl")
            self.assertEqual(reports, playback)
            self.assertEqual(reports[-1]["played_ms"], 550)
            self.assertEqual(reports[-1]["reply_id"], chunk["reply_id"])
            script = Path(__file__).resolve().parents[1] / "bench/replay_cut.py"
            output = subprocess.check_output([sys.executable, script, directory], text=True)
            evidence = json.loads(output.split("s ", 1)[1])
            for field in ("near_end", "plain_ms", "clean_rms", "margin_db", "echo_delay_ms"):
                self.assertIn(field, evidence)
            self.assertIsInstance(evidence["near_end"], bool)
            self.assertGreater(evidence["render_rms"], 0)
            unit = next(e for e in events if e["type"] == "sage.unit" and e["client_samples"] == [24000, 48000])
            self.assertEqual(evidence["plain_ms"], unit["evidence"]["plain_ms"])


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        async def replay():
            with patch.object(engine, "Session", Model):
                return await asyncio.gather(
                    exercise("echo_only"), exercise("double_talk_barge"), exercise("meeting_handover"),
                    exercise("followup_attention"), exercise("converging"),
                    exercise("converging", echo_warmup_ms=0),
                    exercise("converging", mode="decorrelated", echo_warmup_ms=0),
                    exercise("converging", mode="decorrelated"), exercise("late_barge"),
                    exercise("call_delegate_after_reply"))

        (cls.echo, cls.barge, cls.meeting, cls.attention, cls.converging, cls.unprotected,
         cls.unprotected_decorrelated, cls.decorrelated, cls.late, cls.after_reply) = asyncio.run(replay())

    def test_passive_always_counts(self):
        for metrics in (self.echo, self.barge):
            self.assertEqual((len(metrics["decisions"]), metrics["handovers"], metrics["replies"]), (0, 0, 1))

    def test_echo(self):
        reply, = self.echo["reply_completeness"].values()
        self.assertEqual(reply["generated_seconds"], 4)
        self.assertTrue(reply["transcript_complete"])
        self.assertEqual(reply["ratio"], 1)
        self.assertEqual(self.echo["false_interrupts"], 0)
        self.assertEqual(self.echo["barge_ins_attempted"], 0)

    def test_converging(self):
        self.assertGreater(self.unprotected["false_interrupts"], 0)
        reply, = self.converging["reply_completeness"].values()
        self.assertEqual(reply["ratio"], 1)
        self.assertEqual(self.converging["false_interrupts"], 0)

    def test_decorrelated(self):
        self.assertGreater(self.unprotected_decorrelated["false_interrupts"], 0)
        self.assertEqual(self.decorrelated["false_interrupts"], 0)

    def test_late_barge(self):
        self.assertEqual(self.late["false_interrupts"], 0)
        self.assertEqual(self.late["barge_ins_caught"], 1)

    def test_barge(self):
        reply, = self.barge["reply_completeness"].values()
        self.assertTrue(0 < reply["ratio"] < 1)
        self.assertEqual(self.barge["false_interrupts"], 0)
        self.assertEqual(self.barge["barge_ins_attempted"], 1)
        self.assertEqual(self.barge["barge_ins_caught"], 1)

    def test_attention(self):
        self.assertEqual(failures(self.attention, load("followup_attention")["expect"]), [])
        self.assertEqual(self.attention["granted"], 2)
        first, second = self.attention["time_to_first_audio"]
        self.assertTrue(1 < first < 3 and 1 < second < 3)

    def test_meeting(self):
        self.assertEqual(self.meeting["granted"], 1)
        self.assertGreaterEqual(self.meeting["held"], 3)
        self.assertGreaterEqual(self.meeting["replaced"], 1)
        self.assertEqual(len(self.meeting["decision_latency"]), 4)
        self.assertGreater(min(self.meeting["decision_latency"]), .2)
        delegate, = (d for d in self.meeting["decisions"] if d["decision"] == "delegate")
        self.assertIn(delegate["reason"], ("supervisor", "personal-request"))
        self.assertEqual(delegate["utterance"], load("meeting_handover")["lines"][0]["text"])
        self.assertEqual(delegate["query"], delegate["utterance"])
        self.assertIn(delegate["latency"], self.meeting["decision_latency"])
        self.assertEqual(len(self.meeting["handover_to_spoken"]), 1)

    def test_delegate_after_reply(self):
        # The voice had finished its own reply. The delegation still reaches the agent, and its
        # answer is spoken after one comparison with that reply.
        case, m = load("call_delegate_after_reply"), self.after_reply
        self.assertEqual(failures(m, case["expect"]), [])
        self.assertEqual((m["handovers"], m["replies"]), (1, 2))
        delegate, = (d for d in m["decisions"] if d["decision"] == "delegate")
        self.assertEqual((delegate["reason"], delegate["query"]), ("supervisor", case["lines"][0]["text"]))
        self.assertEqual(m["compared"], [dict(question=delegate["query"], voice="They do things.",
                                              backend=case["agent"]["answer"])])
        self.assertFalse([d for d in m["decisions"] if d["decision"] in ("covered", "retry", "confirmed")])

    def test_scripted_comparison(self):
        async def speak(voice, backend):
            note = json.dumps(dict(question="Q", voice=voice, backend=backend))
            return json.loads((await ScriptedDecider([]).complete([dict(role="user", content=note)])).text)

        self.assertEqual(asyncio.run(speak("Okay.", "Noon.")), dict(speak=True))
        self.assertEqual(asyncio.run(speak("Noon.", "Noon.")), dict(speak=False))

    def test_handover_spoken(self):
        self.assertEqual(failures(self.meeting, load("meeting_handover")["expect"]), [])
        self.assertEqual(self.meeting["waiting_lines"], 3)
        delay, = self.meeting["handover_to_spoken"].values()
        print(f"handover_to_spoken {delay:.3f} s")
        self.assertIsNotNone(delay)
        self.assertTrue(0 <= delay < 2)


class BenchInputs(unittest.TestCase):
    def test_transcript_clock(self):
        async def check():
            transport = SageRealtimeTransport()
            transport.connect = transport.send_audio = transport.close = AsyncMock()
            clock = asyncio.get_running_loop().time
            received = []

            async def events():
                yield dict(type="utterance_start", started_seq=1, utterance_id="u")
                await asyncio.sleep(.1)
                yield dict(type="utterance_end", started_seq=1, ended_seq=1, utterance_id="u")
                await asyncio.Event().wait()

            transport.events = events
            transport.submit = lambda uid, text: received.append((clock()-start, uid, text))
            tts = Mock()
            tts.synthesize.return_value = np.ones(7200, np.float32)*.05
            case = load("followup_attention")
            case.update(seconds=.6, lines=case["lines"][:1], transcript_delay=.1)
            start = clock()
            metrics = await run(case, transport, tts=tts, voice="model")
            self.assertIsInstance(transport.decider, ScriptedDecider)
            line, = metrics["lines"]
            self.assertEqual(line["end"], .3)
            tts.synthesize.assert_called_once_with(line["text"], "model")
            (when, uid, text), = received
            self.assertEqual((uid, text), ("u", line["text"]))
            self.assertAlmostEqual(when, .4, delta=.1)

        asyncio.run(check())

    def test_piper_cache(self):
        def synthesize(args, **options):
            self.assertEqual(options["input"], "Question?\n")
            sf.write(args[-1], np.ones(18000)*.1, 12000)

        with TemporaryDirectory(dir=".") as cache, patch("subprocess.run", side_effect=synthesize) as command:
            tts = PiperCommand("local piper", cache)
            for voice in ("one", "one", "two"):
                audio = tts.synthesize("Question?", voice)
                self.assertEqual(audio.dtype, np.float32)
                self.assertEqual(audio.shape, (36000,))
            self.assertEqual(command.call_count, 2)

    def test_no_audio(self):
        result = summarize([(1, dict(type="done", reply_id="empty"))], [], {})
        with patch("sys.argv", ["bench", "--scenario", "echo_only"]), \
                patch("sage_bench.__main__.run", return_value=result), \
                redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, "replies_min.*no reply audio"):
                main()

    def test_missing_result(self):
        expected = {"handover_spoken_within_s": 2}
        for times in ({}, {"id": None}, {"id": 2.1}):
            self.assertTrue(failures({"handover_to_spoken": times}, expected))


class Acoustics(unittest.TestCase):
    def test_decorrelated_leak(self):
        reference = speech("charcoal", 1)
        silence = np.zeros_like(reference)
        linear = Microphone("converging", delay=0).mix(reference, silence)
        adapting = Microphone("decorrelated", delay=0).mix(reference, silence)
        self.assertAlmostEqual(rms(adapting) / rms(linear), 1, delta=.01)
        self.assertGreater(_msc(linear, reference, 24000), .5)
        self.assertLess(_msc(adapting, reference, 24000), .5)

    def test_recover_delay(self):
        def wav(x):
            f = io.BytesIO()
            sf.write(f, x, 24000, format="WAV")
            f.seek(0)
            return f

        x = np.random.default_rng(7).normal(0, .1, 24000)
        h = estimate(wav(np.pad(.4*x[:-123], (123, 0))), wav(x), duration=.02)
        self.assertEqual(np.argmax(abs(h)), 123)
        self.assertAlmostEqual(h[123], .4, places=2)

    def test_measured_tail(self):
        f = io.BytesIO()
        np.save(f, np.array([0., .5, .25]))
        f.seek(0)
        mic = Microphone("measured", path=f, gain=.5)
        silence = np.zeros(2)
        before = mic.mix(np.array([0., 1.]), silence)
        after = mic.mix(silence, silence)
        np.testing.assert_allclose(before, silence, atol=.001)
        np.testing.assert_allclose(after, [.25, .125], atol=.001)

    def test_private_capture(self):
        if not os.getenv("SAGE_ECHO_CASE"):
            self.skipTest("Set SAGE_ECHO_CASE to replay a capture")
        folder = Path(os.environ["SAGE_ECHO_CASE"]).expanduser()
        mic, ref = folder / "mic-as-sent.wav", folder / "reference.wav"
        if not (mic.is_file() and ref.is_file()):
            self.skipTest("Private capture unavailable")
        h = estimate(mic, ref)
        self.assertTrue(np.isfinite(h).all() and np.any(h))


class ScriptedAnswers(unittest.TestCase):
    def test_last_mentioned_question_is_the_one_asked(self):
        from sage_bench.runner import scripted_answer
        agent = dict(answer="default", answers=[dict(match="france", answer="Paris"), dict(match="ital", answer="Rome")])
        self.assertEqual(scripted_answer(agent, "What is the capital of France?"), "Paris")
        self.assertEqual(scripted_answer(agent, "After the capital of France: what is the capital of Italy?"), "Rome")
        self.assertEqual(scripted_answer(agent, "Something else"), "default")
        self.assertEqual(scripted_answer(dict(answer="default"), None), "default")


if __name__ == "__main__":
    unittest.main(verbosity=2)
