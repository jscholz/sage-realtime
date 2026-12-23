"""Exercise the command interface directly, with scripted CPU model seconds."""
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from trace_harness import Second, Session, dialogue, engine


class Commands(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.steps = deque()
        self.session = Session(SimpleNamespace(steps=self.steps, llm=None), "")
        self.d = dialogue.Dialogue(self.session, clock=lambda: self.now, immediate_holds=True)

    def step(self, *args, **kwargs):
        self.steps.append(Second(*args, **kwargs))
        return self.d.step(np.zeros(16000, np.float32))

    def enqueue(self, key="one", uid=None):
        status, events = self.d.enqueue_handover(key, "question", uid, 12)
        self.assertEqual(status, "queued")
        return list(events)

    def start_call(self):
        self.assertEqual(self.enqueue(), [])
        request, = [e for e in self.step() if e["type"] == "request"]
        return request["task_id"]

    def test_duplicate_enqueue(self):
        self.assertEqual(self.enqueue(), [])
        self.start_call()
        self.assertFalse(any(e["type"] == "request" for e in self.step()))

    def test_coverage_before_expiry(self):
        self.step(user_speaking=True)
        self.step("speak", "answer", end_of_turn=True)
        status, events = self.d.enqueue_handover("one", "q", "utt_1", 0, unless_replied=True)
        self.assertEqual(status, "queued")
        event, = events
        self.assertEqual((event["status"], event["reason"]), ("covered", "model_replied"))

    def test_deadline_during_receipt(self):
        _, events = self.d.enqueue_handover("one", "q", None, 1)
        self.now = 1
        event, = events
        self.assertEqual(event["status"], "expired")

    def test_late_result(self):
        call = self.start_call()
        self.now += dialogue.CALL_TIMEOUT
        self.d.expire()
        self.assertEqual(self.d.accept_result(call, "question", "late"), ("ignored", []))
        self.assertEqual(self.d.accept_output(call, lambda: self.fail("decoded late output")), (None, []))
        self.step("error_result", end_of_turn=True)

    def test_mute_during_call(self):
        call = self.start_call()
        self.d.change_mute(True)
        self.assertEqual(self.d.accept_output(call, lambda: ("answer", "ok")), (("answer", "ok"), []))
        self.step()
        self.d.change_mute(False)
        events = self.step("result", end_of_turn=True)
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        self.assertEqual(done["source"], dict(kind="result", call_id=call))

    def test_cancel(self):
        self.enqueue("queued")
        status, events = self.d.cancel_target("queued")
        self.assertEqual((status, events[0]["status"]), ("applied", "cancelled"))
        call = self.start_call()
        status, events = self.d.cancel_target("one")
        self.assertEqual((status, events[0]["call_id"]), ("applied", call))
        self.assertEqual(self.d.cancel_target(call), ("not_queued", []))
        self.assertEqual(self.d.accept_result(call, "question", "late"), ("ignored", []))

    def test_expired_grant(self):
        self.d.change_permissions("never", False)
        held, = [e for e in self.step("speak", "held") if e["type"] == "held"]
        self.assertEqual(self.d.request_grant(held["id"])[0], "applied")
        self.now += self.d.grant_ttl + 1
        self.step()
        self.assertFalse(self.d.may_speak())

    def test_reply_state_and_token_count(self):
        thinker = SimpleNamespace(turn_ended=True, encode=lambda text: [1, 2])
        session = engine.SessionOperations(None, thinker)
        self.assertEqual(session.count_tokens("words"), 2)
        self.assertFalse(session.generating)
        thinker.turn_ended = False
        self.assertTrue(session.generating)
        for field in ("generating", "turn_ended", "tail_open"):
            with self.assertRaises(AttributeError):
                setattr(session, field, True)
        self.step("speak", "end", end_of_turn=True, speech_done=False)
        self.assertTrue(self.session.turn_ended and self.session.tail_open and self.session.generating)

    def test_frame_clear(self):
        images = [[1, 2], [], [3]]
        thinker = SimpleNamespace(segment_images=images, forget_frames=Mock(return_value=198))
        session = engine.SessionOperations(None, thinker)
        self.assertEqual(session.clear_frames(), (3, 198))
        thinker.forget_frames.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
