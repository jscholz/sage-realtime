"""In a call, a plain hand-over queued while the model is speaking reaches the agent in the next second.
Its answer waits for the end of the reply. The real Dialogue with a scripted model."""
from collections import deque
from itertools import count
from types import SimpleNamespace

import numpy as np

from trace_harness import Second, Session, dialogue
from sage_realtime.config import Policy

Q, Q2 = "What is the capital of France?", "What is the capital of Italy?"
WAITS = Policy(handover_during_reply=False)


class Box:
    def __init__(self, policy=None, **options):
        self.now, self.steps, ids = 100., deque(), count(1)
        session = Session(SimpleNamespace(steps=self.steps, llm=None), "")
        self.d = dialogue.Dialogue(session, clock=lambda: self.now, new_id=lambda: f"call_{next(ids)}",
                                   **(dict(policy=policy) if policy else {}), **options)
        self.events = []

    def step(self, *args, **kwargs):
        self.now += 1
        self.steps.append(Second(*args, **kwargs))
        events = self.d.step(np.zeros(16000, np.float32))
        self.events.extend(events)
        return events

    def hand(self, key, uid="utt_1", query=Q, **options):
        status, events = self.d.enqueue_handover(key, query, uid, self.now + 12, **options)
        assert status == "queued", status
        events = list(events)
        self.events.extend(events)
        return events

    def speaking(self, uid="utt_1"):
        """The user spoke; a reply to that utterance is under way."""
        self.step(user_speaking=True)
        assert self.d.utterance_id == uid, self.d.utterance_id
        self.step("speak", "Well,")
        assert self.d.session.generating and self.d.reply["utterance_id"] == uid

    def answer(self, call, content="Paris.", query=Q):
        status, events = self.d.accept_result(call, query, content)
        assert status == "applied" and not events


def receipts(events):
    return [(e["id"], e["status"]) for e in events if e["type"] == "sage.command"]


def requests(events):
    return [e for e in events if e["type"] == "request"]


def kinds(events):
    return [e["type"] for e in events]


def unit(events):
    found, = [e for e in events if e["type"] == "unit"]
    return found


def replies(events):
    return [(e["utterance_id"], e["source"]["kind"], e["reason"], e["text"]) for e in events if e["type"] == "sage.reply.done"]


def test_applied_while_speaking():
    b = Box()
    b.speaking()
    assert receipts(b.hand("h")) == [] and not b.d.pending
    events = b.step("speak", " and")
    # The receipt and the request come before that second's unit, and the model goes on speaking.
    assert kinds(events) == ["sage.command", "request", "unit"] and unit(events)["action"] == "speak"
    assert events[0] == dict(type="sage.command", id="h", status="applied", call_id="call_1", utterance_id="utt_1")
    # The reply being spoken did not ask: the request names no reply.
    assert events[1] == dict(type="request", task_id="call_1", query=Q, by="supervisor",
                             sage=dict(origin="handover", utterance_id="utt_1", command_id="h"))
    assert b.d.pending == {"call_1": Q} and not b.d.wanted and b.d.handovers["call_1"].id == "h"
    # A reply far longer than the hand-over's 12 seconds: asked once, nothing expires.
    for _ in range(25):
        events = b.step("speak", " and")
        assert kinds(events) == ["unit"]
    b.step("speak", " done.", end_of_turn=True)
    b.step()
    assert receipts(b.events) == [("h", "applied")] and len(requests(b.events)) == 1
    assert replies(b.events) == [("utt_1", "model", "completed", "Well," + " and" * 26 + " done.")]


def test_answer_waits_for_the_reply():
    b = Box()
    b.speaking()
    b.hand("h")
    b.step("speak", " and")
    b.answer("call_1")
    assert not b.d.pending
    for _ in range(5):
        events = b.step("speak", " and")
        assert unit(events)["admitted"] == [] and unit(events)["text"] == " and" and not replies(events)
    events = b.step("speak", " done.", end_of_turn=True)
    assert unit(events)["admitted"] == [] and replies(events) == [("utt_1", "model", "completed", "Well," + " and" * 6 + " done.")]
    # The turn boundary: the answer is admitted and spoken, once.
    events = b.step("result", end_of_turn=True)
    assert unit(events)["admitted"] == [dict(kind="result", id="call_1")]
    done, = [e for e in events if e["type"] == "sage.reply.done"]
    assert done["text"] == "Paris." and done["source"] == dict(kind="result", call_id="call_1") and done["utterance_id"] == "utt_1"
    for _ in range(3):
        assert kinds(b.step()) == ["unit"]
    assert [r[1] for r in replies(b.events)] == ["model", "result"]
    assert not b.d.pending and not b.d.ready and not b.d.session.result_count() and not b.d.handovers
    assert receipts(b.events) == [("h", "applied")] and len(requests(b.events)) == 1


def test_conditional_waits():
    # One that yields to a reply is covered by the reply being spoken to its utterance.
    b = Box()
    b.speaking()
    events = b.hand("h", unless_replied=True)
    assert receipts(events) == [("h", "covered")] and events[0]["reason"] == "model_replied"
    assert events[0]["reply_id"] == b.d.reply["reply_id"] and events[0]["text"] == "Well,"
    b.step("speak", " done.", end_of_turn=True)
    b.step()
    assert not requests(b.events) and not b.d.pending

    # One for an utterance without a (later) reply waits for the reply to another utterance to end.
    for options in (dict(unless_replied=True), dict(after="item_2")):
        b = Box()
        b.step(user_speaking=True)
        if "after" in options:
            b.step("speak", "Hm.", end_of_turn=True)   # item_2 answers utt_1
        b.step()
        b.step(user_speaking=True)
        b.step()
        b.step("speak", "So,")
        assert b.d.reply["utterance_id"] == b.d.utterance_id != "utt_1"
        assert receipts(b.hand("h", **options)) == []
        for _ in range(3):
            assert kinds(b.step("speak", " and")) == ["unit"]
        assert [w.id for w in b.d.wanted] == ["h"] and not b.d.pending
        assert kinds(b.step("speak", " done.", end_of_turn=True)) == ["unit", "sage.reply.done"]
        events = b.step()
        assert receipts(events) == [("h", "applied")] and len(requests(events)) == 1 and unit(events)["action"] == "delegate"


def test_not_while_muted_or_quiet():
    # Quiet: the reply in progress runs on, and the hand-over stays queued.
    b = Box()
    b.speaking()
    b.hand("h")
    b.d.supervise(quiet=True)
    for _ in range(3):
        events = b.step("speak", " and")
        assert kinds(events) == ["unit"] and unit(events)["action"] == "speak" and b.d.session.generating
    assert [w.id for w in b.d.wanted] == ["h"] and not b.d.pending
    # Spoken to again: it goes out in the next second.
    b.d.supervise(quiet=False)
    assert receipts(b.step("speak", " and")) == [("h", "applied")]

    # Muted: the reply is stopped, and nothing is asked.
    b = Box()
    b.speaking()
    b.hand("h")
    assert "interrupt" in kinds(b.d.set_mute(True))
    assert b.d.session.generating  # the model has not been reset yet
    for _ in range(3):
        events = b.step()
        assert not requests(events) and not receipts(events)
    assert [w.id for w in b.d.wanted] == ["h"] and not b.d.pending


def test_switched_off():
    b = Box(WAITS)
    b.speaking()
    b.hand("h")
    for _ in range(3):
        assert kinds(b.step("speak", " and")) == ["unit"]
    assert [w.id for w in b.d.wanted] == ["h"] and not b.d.pending
    assert kinds(b.step("speak", " done.", end_of_turn=True)) == ["unit", "sage.reply.done"]
    events = b.step()
    # After the reply the model is asked to delegate, as before.
    assert kinds(events) == ["unit", "sage.command", "request"] and unit(events)["forced"] == "delegate"
    assert receipts(events) == [("h", "applied")]
    # Left to wait through a long reply, it expires.
    b = Box(WAITS)
    b.speaking()
    b.hand("h")
    for _ in range(13):
        b.step("speak", " and")
    assert receipts(b.events) == [("h", "expired")] and not requests(b.events)


def test_two_in_one_reply():
    b = Box()
    b.step(user_speaking=True)
    b.step()
    b.step(user_speaking=True)
    b.step("speak", "Well,")
    b.hand("a", "utt_1")
    b.hand("b", "utt_3", Q2)
    first = b.step("speak", " and")
    assert receipts(first) == [("a", "applied")] and [r["query"] for r in requests(first)] == [Q]
    second = b.step("speak", " and")
    assert receipts(second) == [("b", "applied")] and [r["query"] for r in requests(second)] == [Q2]
    assert kinds(b.step("speak", " and")) == ["unit"]
    assert b.d.pending == dict(call_1=Q, call_2=Q2) and b.d.calls == dict(call_1="utt_1", call_2="utt_3")

    # The first answer is back and waits for the end of the reply. The second hand-over still goes out at once.
    b = Box()
    b.step(user_speaking=True)
    b.step()
    b.step(user_speaking=True)
    b.step("speak", "Well,")
    b.hand("a", "utt_1")
    b.step("speak", " and")
    b.answer("call_1")
    assert unit(b.step("speak", " and"))["admitted"] == [] and b.d.session.result_count() == 1
    b.hand("b", "utt_3", Q2)
    assert receipts(b.step("speak", " and")) == [("b", "applied")]
    b.answer("call_2", "Rome.", Q2)
    b.step("speak", " done.", end_of_turn=True)
    for call in ("call_1", "call_2"):     # one answer at a time, in order
        assert unit(b.step("result", end_of_turn=True))["admitted"] == [dict(kind="result", id=call)]
    b.step()
    assert [r[3] for r in replies(b.events)[1:]] == ["Paris.", "Rome."] and receipts(b.events) == [("a", "applied"), ("b", "applied")]

    # No room for a second call: it stays queued, and no error result is made up for it.
    b = Box(max_pending_requests=1)
    b.step(user_speaking=True)
    b.step()
    b.step(user_speaking=True)
    b.step("speak", "Well,")
    b.hand("a", "utt_1")
    b.hand("b", "utt_3", Q2)
    assert receipts(b.step("speak", " and")) == [("a", "applied")]
    for _ in range(3):
        assert kinds(b.step("speak", " and")) == ["unit"]
    assert b.d.pending == dict(call_1=Q) and [w.id for w in b.d.wanted] == ["b"] and not b.d.ready


def test_model_delegates_for_the_same_utterance():
    b = Box()
    b.speaking()
    b.hand("h")
    assert receipts(b.step("speak", " and")) == [("h", "applied")]
    # The model asks by itself, in other words, within that reply: the call exists already.
    events = b.step("delegate", query="capital of France")
    assert kinds(events) == ["unit", "sage.reply.done"] and unit(events)["action"] == "delegate"
    assert b.d.pending == dict(call_1=Q) and len(requests(b.events)) == 1
    # Another hand-over for that utterance is covered by the same call.
    events = b.hand("again", query="Capital of France?")
    assert receipts(events) == [("again", "covered")]
    assert events[0]["reason"] == "model_delegated" and events[0]["call_id"] == "call_1"
    b.step()
    assert b.d.pending == dict(call_1=Q) and len(requests(b.events)) == 1 and not b.d.wanted

    # With the rule off, the model's own request within the reply covers the waiting hand-over.
    b = Box(WAITS)
    b.speaking()
    b.hand("h")
    b.step("speak", " and")
    events = b.step("delegate", query="capital of France")
    assert receipts(events) == [("h", "covered")] and events[1]["call_id"] == "call_1"
    request, = requests(events)
    assert request["sage"] == dict(origin="model", utterance_id="utt_1", reply_id="item_2") and request["by"] == "model"


def meeting(policy, permit):
    b = Box(policy)
    b.d.set_permit(permit)
    b.step(user_speaking=True)
    b.step()
    b.d.grant()
    b.step("speak", "Well,")
    assert b.d.session.generating and b.d.reply
    b.hand("h")
    for _ in range(3):
        events = b.step("speak", " and")
        assert kinds(events) == ["unit"]       # the hand-over waits for the granted reply
    assert [w.id for w in b.d.wanted] == ["h"] and not b.d.pending
    b.step("speak", " done.", end_of_turn=True)
    events = b.step()
    assert receipts(events) == [("h", "applied")] and len(requests(events)) == 1
    b.answer("call_1")
    assert "call_1" in b.d.authorized          # the answer to a granted turn may be spoken
    events = b.step("result", end_of_turn=True)
    assert unit(events)["admitted"] == [dict(kind="result", id="call_1")]
    b.step()
    assert [r[1] for r in replies(b.events)] == ["model", "result"]
    return b.events


def test_meetings_unchanged():
    # Only calls hand over during a reply. Where speech needs permission, the events are the same with the rule on or off.
    for permit in ("never", "when_addressed"):
        assert meeting(None, permit) == meeting(WAITS, permit)


if __name__ == "__main__":
    test_applied_while_speaking()
    test_answer_waits_for_the_reply()
    test_conditional_waits()
    test_not_while_muted_or_quiet()
    test_switched_off()
    test_two_in_one_reply()
    test_model_delegates_for_the_same_utterance()
    test_meetings_unchanged()
    print("PASS")
