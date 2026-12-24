"""Exercise the real engine and renderer with scripted CPU stand-ins."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.config import Policy
from sage_realtime.dialogue import Dialogue
from sage_realtime.engine import Session
from sage_realtime.speech_tokens import SpeechTokenConfig, SpeechTokenModel
from sage_realtime.results import ReadyResult
from sage_realtime.thinker import SpokenToken, UnitResult

SILENCE = np.zeros(16000, dtype=np.float32)


class Script:
    turn_ended = True
    forgotten_tokens = 0
    cache = SimpleNamespace(length=0)

    def __init__(self):
        self.events = []
        self.piece = None
        self.end = False

    def start(self, prompt):
        pass

    def hear_g(self, *args):
        yield from ()

    def close_interrupted_turn_g(self):
        self.events.append("close")
        self.turn_ended = True
        yield from ()

    def inject_g(self, text):
        self.events.append("inject")
        yield from ()

    def decode_text(self, ids):
        return self.piece

    def act_g(self, force, **kwargs):
        yield from ()
        if self.piece is None or force == "listen":
            self.turn_ended = self.end or force == "listen"
            return UnitResult("listen", is_listen=True)
        self.turn_ended = self.end
        return UnitResult("speak", self.piece, self.end, [SpokenToken(1, None, self.end)])


class Cache:
    length = position = 0

    def drop(self, start, end):
        assert start == 0
        self.length -= end


class Speaker:
    eos = True

    def __init__(self):
        self.starts = []

    def new_cache(self):
        return Cache()

    def shift_positions(self, cache, start, delta):
        assert start == 0
        cache.position -= delta

    def condition(self, ids, hidden):
        return np.zeros((4, 1))

    def generate_g(self, condition, cache, max_new, closing, **kwargs):
        yield from ()
        assert cache.length == cache.position
        self.starts.append(cache.position)
        self.carry = kwargs.get("carry")
        tokens = list(range(min(25, max_new)))
        cache.position += (0 if condition is None else len(condition)) + len(tokens)
        cache.length = cache.position
        return SimpleNamespace(tokens=tokens, reached_eos=closing and self.eos, extra={})


class SpeechContext(unittest.TestCase):
    def setUp(self):
        sync = patch("torch.cuda.synchronize")
        sync.start()
        self.addCleanup(sync.stop)
        self.model = Script()
        self.speaker = Speaker()
        self.last = []
        vocoder = SimpleNamespace(voice="fake", reset=lambda: None, look_ahead=3, stream=self.stream)
        listener = SimpleNamespace(hear=lambda samples: True)
        rt = SimpleNamespace(llm=SimpleNamespace(device="cpu"), tokenizer_file="", speaker=self.speaker,
                             vocoder=vocoder, listener=SimpleNamespace(fork=lambda: listener))
        with patch("sage_realtime.engine.Thinker", return_value=self.model):
            self.session = Session(rt, "", use_gate=False)

    def stream(self, tokens, last):
        self.last.append(last)
        return np.ones(len(tokens), dtype=np.float32)

    def step(self, piece=None, end=False, **kwargs):
        self.model.piece, self.model.end = piece, end
        return self.session.step(SILENCE, **kwargs)

    def test_long_reply(self):
        self.session.policy = Policy(speech_context_limit=900, speech_context_keep=500)
        limit = self.session.policy.speech_context_limit
        for _ in range(120):
            log = self.step(" another word").speech[0]
            before_drop = self.speaker.starts[-1] + 29
            self.assertLessEqual(before_drop, limit + 29)
            self.assertNotIn("speech_restart", log)
            if before_drop > limit:
                self.assertEqual(log["speech_position"], 17 * 29)
                self.assertEqual(log["speech_dropped"], before_drop - 17 * 29)
            else:
                self.assertNotIn("speech_dropped", log)
                self.assertEqual(log["speech_position"], before_drop)
        self.assertEqual(self.speaker.starts.count(0), 1)
        self.assertNotIn(True, self.last)

    def test_sentence_same_reply(self):
        self.session.policy = Policy(speech_context_limit=60, speech_context_keep=30)
        dialogue = Dialogue(self.session)
        for i, piece in enumerate(("First.", " More", " words!", " Next.")):
            self.model.piece, self.model.end = piece, i == 3
            events = dialogue.step(SILENCE)
            unit = next(e for e in events if e["type"] == "unit")
            self.assertEqual(unit["reply_id"], "item_1")
            self.assertNotIn("speech_restart", unit["speech"][0])
            self.assertEqual(any(e["type"] == "sage.reply.done" for e in events), i == 3)
        self.assertEqual(self.speaker.starts, [0, 29, 58, 29])
        self.assertEqual(self.session.reply_tokens, 100)

    def test_disabled(self):
        self.session.policy = Policy(speech_context_limit=0)
        for i in range(120):
            unit = self.step(" Sentence.")
            self.assertNotIn("speech_restart", unit.speech[0])
            self.assertNotIn("speech_dropped", unit.speech[0])
            self.assertEqual(unit.speech[0]["speech_position"], 29 * (i + 1))

    def test_stop_without_eot(self):
        self.step("A")
        self.model.turn_ended = True
        pause = self.step(end=True, results=[ReadyResult("inject:x", "", "")])
        self.assertFalse(pause.released)
        self.assertTrue(pause.speech_done)
        self.assertEqual(self.step("B", reply_now=True).released, ["inject:x"])
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_pause_and_tail(self):
        self.step("A long unfinished sentence")
        pause = self.step(results=[ReadyResult("result", "", "")])
        self.assertFalse(pause.speech_done)
        self.speaker.eos = False
        self.assertFalse(self.step(" ends here.", end=True).released)
        self.speaker.eos = True
        tail = self.step(end=True)
        self.assertEqual(tail.speech[0]["speech_position"], 83)
        self.assertFalse(tail.released)
        self.assertEqual(self.step("B").released, ["result"])
        self.assertEqual(self.speaker.starts, [0, 29, 58, 0])

    def test_forced_release(self):
        self.session._inbox.max_hold_units = 1
        self.step("A")
        self.assertFalse(self.step(results=[ReadyResult("inject:x", "", "")]).released)
        self.assertEqual(self.step("B").released, ["inject:x"])
        self.assertEqual(self.model.events, ["close", "inject"])
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_forced_release_starts_new_wire_reply(self):
        dialogue = Dialogue(self.session)
        self.session._inbox.max_hold_units = 0
        self.model.piece = "A"
        dialogue.step(SILENCE)
        self.session._inbox.put(ReadyResult("result", "", ""))
        self.model.piece = "B"
        events = dialogue.step(SILENCE)
        done = next(e for e in events if e["type"] == "sage.reply.done")
        self.assertEqual((done["reply_id"], done["text"]), ("item_1", "A"))
        self.assertEqual(dialogue.reply["reply_id"], "item_2")
        self.assertEqual(dialogue.reply["source"]["call_id"], "result")

    def test_tail_slides_without_stopping(self):
        self.session.policy = Policy(speech_context_limit=50, speech_context_keep=20)
        self.speaker.eos = False
        self.step("A sufficiently long final sentence.", end=True)
        tail = self.step(end=True)
        self.assertEqual(tail.speech[0]["speech_position"], 20)
        self.assertEqual(tail.speech[0]["speech_dropped"], 34)
        self.assertFalse(tail.speech_done)
        self.speaker.eos = True
        self.assertTrue(self.step(end=True).speech_done)
        self.assertEqual(self.speaker.starts, [0, 29, 20])
        self.assertEqual(self.speaker.carry, list(range(9, 25)))

    def test_drop_does_not_open_admission(self):
        self.session.policy = Policy(speech_context_limit=30, speech_context_keep=29)
        self.step("First")
        self.step("Paragraph\n\n")
        self.assertEqual(self.session.speech_position, 29)
        self.assertTrue(self.session.generating)
        self.assertFalse(self.step("Next", results=[ReadyResult("inject:x", "", "")]).released)

    def test_barge(self):
        self.step("A")
        with patch.object(self.session, "gate_input", return_value=(SILENCE, {}, True, True)):
            self.assertTrue(self.step("B").interrupted)
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_hold_and_cancel(self):
        self.step("A")
        self.assertEqual(self.step("ignored", hold=True).action, "listen")
        self.step("B", reply_now=True)
        self.step("C", interrupt=True)
        self.assertEqual(self.speaker.starts, [0, 0, 0])


class SpeechWindow(unittest.TestCase):
    def model(self, layers):
        cfg = SpeechTokenConfig(hidden=16, layers=layers, heads=2, kv_heads=2, head_dim=8,
                                audio_tokens=32, audio_bos=0)
        rng = torch.Generator().manual_seed(71)

        def matrix(rows=16):
            return torch.randn(rows, 16, generator=rng) * .2

        weights = {
            "model.norm.weight": torch.ones(16),
            "emb_text.weight": matrix(),
            "emb_code.0.weight": matrix(32),
            "head_code.0.parametrizations.weight.original1": matrix(32),
            "head_code.0.parametrizations.weight.original0": torch.ones(32, 1),
        }
        for n in (1, 2):
            weights[f"projector_semantic.linear{n}.weight"] = matrix()
            weights[f"projector_semantic.linear{n}.bias"] = torch.zeros(16)
        for i in range(layers):
            prefix = f"model.layers.{i}."
            for name in ("input", "post_attention"):
                weights[prefix + name + "_layernorm.weight"] = torch.ones(16)
            for block, names in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down"))):
                for name in names:
                    weights[f"{prefix}{block}.{name}_proj.weight"] = matrix()
        return SpeechTokenModel(weights, cfg)

    @torch.inference_mode()
    def check_shift(self, layers):
        model = self.model(layers)
        shifted, reference = model.new_cache(), model.new_cache()
        inputs = model.emb_code
        model.forward(inputs[:24], shifted)
        shifted.drop(0, 11)
        model.shift_positions(shifted, 0, 11)
        self.assertEqual((shifted.length, shifted.position), (13, 13))
        if layers == 1:
            # First-layer keys and values depend only on the input at each position.
            model.forward(inputs[11:24], reference)
        else:
            # Deeper layers remember the prefix. Compare to the same retained
            # states at their original rotary positions.
            model.forward(inputs[:24], reference)
            reference.drop(0, 11)

        def logits(cache):
            return torch.nn.functional.linear(model.forward(inputs[24:25], cache), model.head)

        torch.testing.assert_close(logits(shifted), logits(reference), atol=2e-6, rtol=1e-5)

    def test_from_scratch_suffix(self):
        self.check_shift(1)

    def test_multilayer_relative_positions(self):
        self.check_shift(3)


if __name__ == "__main__":
    unittest.main()
