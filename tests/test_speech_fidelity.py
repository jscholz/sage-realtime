import asyncio
import base64
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import speech_fidelity as bench
from bench.speech_score import RATE, normalize, score, transcribe, windows
from sage_bench.tts import TestTone as Tone
from test_sage_bench import Second, session, engine, Session


def heard(text):
    return [(word, i) for i, word in enumerate(normalize(text))]


class Scoring(unittest.TestCase):
    def test_normalization(self):
        for a, b in [
            ("Twenty-one, 1,234 and 3.05 kg!", "21 one thousand two hundred thirty four and three point zero five kilograms"),
            ("the well-lit emeral ds glowed", "The well lit emeralds glowed."),
            ("45% of 88", "forty five percent of eighty-eight"),
            ("In 2024, 107", "in twenty twenty four one hundred and seven"),
        ]:
            self.assertEqual(score(a, heard(b), 8)["wer"], 0)
        self.assertEqual(score("go up go up go down", heard("go up go down"), 5)["errors"], 2)
        self.assertEqual(score("go up go down", heard("go up go up go down"), 6)["errors"], 2)

    def test_spans(self):
        timed = [("a", 0), ("x", 2), ("c", 3), ("y", 10), ("e", 21), ("z", 22)]
        r = score("a b c d e f", timed, 24, [(0, 5), (10, 100)])
        self.assertEqual([s["kind"] for s in r["spans"]], ["slip", "derail", "derail"])
        self.assertEqual(r["spans"][1]["speech_position"], 100)
        self.assertEqual([b["errors"] for b in r["buckets"]], [1, 1, 1])
        self.assertEqual(score("hello world", [], 15)["wer"], 1)

    def test_windows(self):
        audio = np.full(32*RATE, 1000, dtype="<i2")
        audio[14*RATE:14*RATE+RATE//4] = 0
        cuts = list(windows(audio))
        self.assertTrue(14*RATE < cuts[0][1] < 14.25*RATE)
        self.assertEqual(sum(b-a for a, b in cuts), len(audio))
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(words=[SimpleNamespace(word="a", start=.25)])], None)
        result = transcribe(audio, "a a a", model)
        self.assertEqual([t for w, t in result["heard"]], [a/RATE+.25 for a, b in cuts])
        for call in model.transcribe.call_args_list:
            self.assertFalse(call.kwargs["condition_on_previous_text"])
            self.assertTrue(call.kwargs["vad_filter"])

    def test_wire_tail(self):
        cap = bench.ReplyCapture()
        for i in range(2):
            cap.receive(dict(type="sage.unit", reply_id="r", end_of_turn=i == 0,
                             speech=[dict(speech_position=i*5, speech_dropped=False)]))
            cap.receive(dict(type="response.output_audio.delta", item_id="r", delta="AQACAA=="))
            cap.played(cap.pending.popleft(), i*4, 2)
        _, replies = cap.collect()
        r = replies["r"]
        audio, positions = bench.timeline(r)
        self.assertEqual(audio.tolist(), [1, 2, 0, 0, 1, 2])
        self.assertEqual(positions, [(0, 0), (4/RATE, 5)])
        self.assertEqual(r["audio_after_text_ended"], 1)

    def test_prompt(self):
        case = dict(kind="prompt", text="Tell a story.", min_seconds=30, id="story")
        tts = Mock(wraps=Tone())

        async def client(url):
            args = bench.parse(["--url", url, "--timeout", "4", "--uplink", "jitter:250"])
            session_id, replies = await bench.capture(case, args, tts)
            reply, = replies.values()
            model = Mock()
            model.transcribe.return_value = ([], None)
            bench.evaluate(reply, case, args, model, tts)
            return reply

        steps = [Second(user_speaking=True, plain_ms=700),
                 Second("speak", "A story.", end_of_turn=True, audio=np.full(4800, .1))]
        with patch.object(engine, "Session", Session):
            reply = asyncio.run(session(steps, client))
        tts.synthesize.assert_called_once()
        self.assertEqual(tts.synthesize.call_args.args[0], case["text"])
        self.assertTrue(reply["short"])
        self.assertEqual(reply["text"], "A story.")

    def test_run(self):
        async def client(url):
            args = bench.parse(["--url", url, "--cases", str(folder/"cases.local.json"),
                                "--output", str(folder/"run.json"), "--reference-tts", "--timeout", "3"])
            model = Mock()
            model.transcribe.return_value = ([SimpleNamespace(words=[SimpleNamespace(word="hello", start=0)])], None)
            data = await bench.benchmark(args, model, Tone())
            with patch.object(bench, "capture", side_effect=AssertionError):
                self.assertEqual(await bench.benchmark(args, model, Tone()), data)
            return data

        with TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)
            (folder/"cases.local.json").write_text(json.dumps([dict(kind="result", text="Hello.", id="one")]))
            steps = [Second("result", end_of_turn=True, audio=np.full(4800, .1))]
            with patch.object(engine, "Session", Session):
                data = asyncio.run(session(steps, client))
        output = io.StringIO()
        with redirect_stdout(output):
            bench.table(data, dict(data, label="other"))
        for name in ("baseline [clean]", "other", "server result 0", "reference result 0",
                     "window WER by pace", "window WER by lag", "preceding 10s", "lag(ch)"):
            self.assertIn(name, output.getvalue())
        run, = data["runs"]
        self.assertTrue(run["session_id"])
        reply, = run["replies"].values()
        self.assertEqual(reply["text"], "Hello.")
        self.assertEqual(reply["wer"], 0)
        self.assertEqual(reply["reference"]["wer"], 0)
        self.assertEqual(base64.b64decode(reply["pcm16le"]), np.full(4800, 3276, "<i2").tobytes())


class Pacing(unittest.TestCase):
    def test_pace_lag_and_error_context(self):
        pieces = ["aaaaaa "] * 5 + ["abcdefghijklmnopq "] * 5 + [""]
        text = "".join(pieces)
        timed = [("aaaaaa", i) for i in range(5)] + [("wrong", 9)]
        cuts = [[0, 5*RATE], [5*RATE, 11*RATE]]
        r = score(text, timed, 11, cuts=cuts)
        r.update(units=[dict(text=t) for t in pieces],
                 chunks=[dict(unit=i, samples=RATE, offset=i*RATE) for i in range(11)])
        bench.pacing(r)
        self.assertEqual(r["text_chars"], 125)
        self.assertAlmostEqual(r["chars_per_second"], 125/11)
        self.assertEqual([b["chars_per_second"] for b in r["buckets"]], [12.5, 0])
        self.assertEqual(r["zero_text_units"], 1)
        self.assertEqual(r["buckets"][1]["zero_text_units"], 1)
        self.assertIsNone(r["speech_tokens"])
        self.assertEqual([p["lag_chars"] for p in r["lag_curve"]], [1, 91])
        self.assertEqual(r["max_lag_at"], 11)
        self.assertAlmostEqual(r["max_lag_seconds"], 91*11/125)
        self.assertEqual([s["kind"] for s in r["stretches"]], ["slow", "fast"])
        self.assertEqual([w["wer"] for w in r["window_metrics"]], [0, 1])
        span, = r["spans"]
        self.assertEqual(span["start"], 5)
        self.assertEqual(span["prior_chars_per_second"], 7)
        self.assertEqual(span["prior_max_lag_chars"], 1)

    def test_buffered_emission_and_gap(self):
        r = score("one two", [("one", .1), ("two", 2)], 3, cuts=[[0, RATE], [RATE, 3*RATE]])
        r.update(origin_sample=RATE,
                 units=[dict(text="one", at_sample=RATE), dict(text=" two", at_sample=RATE+100)],
                 chunks=[dict(unit=0, samples=RATE, offset=0), dict(unit=1, samples=RATE, offset=2*RATE)])
        bench.pacing(r)
        self.assertEqual(r["chars_per_second"], 3.5)
        self.assertEqual(r["buckets"][0]["speech_seconds"], 2)
        self.assertEqual([p["lag_chars"] for p in r["lag_curve"]], [4, 0])
        self.assertEqual(r["max_lag_at"], 1)

    def test_offsets(self):
        text = "Don't split emeral ds 1,234"
        result = score(text, heard("dont split emeralds one thousand two hundred thirty four"), 12)
        self.assertEqual([pos for t, pos in result["alignment"]][:3], [5, 11, 21])
        self.assertEqual(result["alignment"][-1][1], len(text))

    def test_trace(self):
        record = dict(condition_rows=4, tokens=23, speech_position=12, speech_dropped=False)
        tail = dict(condition_rows=0, tokens=2, stop_reason="eos", speech_dropped=True)
        units = [dict(n=3, text="Hello"), dict(n=4, text="", speech=[record])]
        replies = {"r": dict(units=units)}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"session"
            folder.mkdir()
            (folder/"events.jsonl").write_text("\n".join(
                json.dumps(dict(type="unit", n=n, reply_id="r", speech=[record, tail])) for n in (3, 4)))
            bench.fill_trace(Path(tmp), "session", replies)
        r = replies["r"]
        r.update(score("Hello", [], 2))
        r.update(chunks=[dict(unit=i, samples=RATE, offset=i*RATE) for i in range(2)])
        bench.pacing(r)
        self.assertEqual(units[0]["speech_tokens"], 25)
        self.assertEqual(units[0]["speech_seconds"], 1)
        self.assertEqual(units[0]["stop_reason"], "eos")
        self.assertEqual(units[0]["speech_position"], 12)
        self.assertTrue(units[0]["speech_dropped"])
        self.assertEqual(r["text_tokens"], 6)
        self.assertEqual(r["speech_tokens"], 48)


class Impairment(unittest.TestCase):
    def test_packets(self):
        signal = np.ones(60*RATE+13, np.float32)
        for mode in ("clean", "loss:0.3:17", "conceal:0.3:17"):
            link = bench.Uplink(mode, seed=7)
            split = np.concatenate([link.process(x, len(x), 0)[0] for x in np.array_split(signal, 617)])
            whole, _ = bench.Uplink(mode, seed=7).process(signal, len(signal), 0)
            np.testing.assert_array_equal(split, whole)
            self.assertEqual(len(whole), len(signal))
            if mode == "clean":
                np.testing.assert_array_equal(whole, signal)
            else:
                self.assertAlmostEqual(np.mean(whole != 1), .3, delta=.025)
                if mode.startswith("loss"):
                    self.assertTrue(np.all(whole[whole != 1] == 0))
                else:
                    self.assertTrue(0 < whole[815] < whole[408] < 1)

    def test_scope_and_noise(self):
        x = np.ones(100)
        out, _ = bench.Uplink("loss:1:20").process(x, 30, 0)
        np.testing.assert_array_equal(out, np.arange(100) >= 30)
        out, _ = bench.Uplink("loss:1:20", always=True).process(x, 0, 0)
        self.assertFalse(out.any())
        def noisy():
            return bench.Uplink(room_noise=-40).process(np.zeros(2*RATE), RATE, 0)[0]
        np.testing.assert_array_equal(noisy(), noisy())
        self.assertAlmostEqual(noisy()[:RATE].std(), .01, places=3)
        self.assertFalse(noisy()[RATE:].any())

    def test_jitter(self):
        def stream():
            link = bench.Uplink("jitter:350", seed=9)
            return [link.process(np.full(2400, i), 2400, i/10) for i in range(30)]
        packets, due = zip(*stream())
        self.assertEqual(due, tuple(t for _, t in stream()))
        self.assertEqual(list(due), sorted(due))
        self.assertLess(len(set(due)), len(due))
        self.assertTrue(all(i/10 <= t <= i/10+.35 for i, t in enumerate(due)))
        np.testing.assert_array_equal(np.concatenate(packets), np.repeat(np.arange(30), 2400))
