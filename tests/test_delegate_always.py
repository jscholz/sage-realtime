"""In a call, a supervisor delegation always reaches the agent. Its answer is spoken unless the voice already gave it."""
import asyncio
import json
import random
import subprocess
from collections import Counter
from unittest.mock import patch

from test_assist import ROOT, QUESTION
from test_one_answer import PLAIN, Judge, Rig, cut_reply
from test_personal_handover import DENTIST, INVENTED, Slow
import replay_one_answer as replay
from sage_assist import Assist, Completion
from sage_assist.supervisor import COMPARE, adds_to_reply

BUTTONS = "What do these buttons do?"
FILLERS = ("I'm ready when you are.", "Okay, I'll wait.")
BASE = "258356a"  # the last commit before this rule


class Held(Judge):
    """A comparison that answers when the test releases it."""

    def __init__(self, decisions=(), speak=True):
        super().__init__(decisions, speak)
        self.gate = asyncio.Event()

    async def complete(self, messages, **kwargs):
        if "backend" in json.loads(messages[-1]["content"]):
            await self.gate.wait()
        return await super().complete(messages, **kwargs)


def hands(r):
    return r.link.of("sage.handover")


def model(r, uid="utt_1"):
    return [s[3] for s in r.spoken if s[:2] == (uid, "model")]


async def replied(r, *texts, question=QUESTION):
    """The voice completes its replies before the transcript, and so before the supervisor's verdict."""
    await r.step(user_speaking=True, dt=0)
    for text in texts:
        await r.step("speak", text, end_of_turn=True)
    await r.step()
    await r.hear("utt_1", question)


def withdrawn(r, first=("delegate", "supervisor")):
    """The agent was asked once and its answer was not spoken: the call is abandoned and the log says why."""
    call = r.requests[0].call_id
    assert [c["target"] for c in r.link.of("sage.cancel")] == [call] and not r.link.of("conversation.item.create")
    assert r.receipts == ["applied", "cancelled"] and len(r.requests) == 1
    assert not [s for s in r.spoken if s[1] != "model"], r.spoken
    assert not r.server.pending and not r.server.ready and not r.server.handovers and not r.server.calls
    confirmed, = [e for e in r.logs if e.get("decision") == "confirmed"]
    assert confirmed == dict(type="assist.decision", utterance_id="utt_1", decision="confirmed",
                             reason="backend_agrees", query=hands(r)[0]["query"], call_id=call)
    assert [d for d in r.decisions() if d[0] != "leave"] == [first, ("confirmed", "backend_agrees")]
    assert not [e for e in r.logs if e["type"] == "assist.error"] and not r.link.of("sage.inject")
    assert r.a.turns["utt_1"].pending_call is None and len(r.llm.compared) == 1


async def defect():
    # The call that prompted the rule: the voice finished a reply before each delegation arrived.
    # An empty reply, and an invented one that differs from the agent's, are followed by the agent's answer.
    for text in FILLERS + ("Play, volume up, and volume down.",):
        r = Rig(("delegate",))
        await replied(r, text, question=BUTTONS)
        hand, = hands(r)
        assert set(hand) == PLAIN and (hand["utterance_id"], hand["query"]) == ("utt_1", BUTTONS)
        await r.step()
        assert r.receipts == ["applied"] and len(r.requests) == 1
        r.result.set_result("The left one plays, the others change the volume.")
        await r.finish()
        result = ("utt_1", "result", "completed", "The left one plays, the others change the volume.")
        assert r.spoken == [("utt_1", "model", "completed", text), result]
        assert r.llm.compared == [dict(question=BUTTONS, voice=text, backend=result[3])]
        assert len(hands(r)) == len(r.requests) == len(r.link.of("conversation.item.create")) == 1
        assert r.decisions() == [("delegate", "supervisor")]
        r.quiet()

    # Several completed replies to the utterance are compared together, in one call.
    r = Rig(("delegate",))
    await replied(r, *FILLERS, question=BUTTONS)
    await r.step()
    await r.finish()
    r.answered()
    assert [c["voice"] for c in r.llm.compared] == [" ".join(FILLERS)]
    # The spoken result is not one of the voice's replies.
    assert r.a._said(r.a.turns["utt_1"]) == " ".join(FILLERS)


async def already_said():
    # The voice gave the agent's answer: nothing more is spoken, and nothing waits for the call.
    r = Rig(("delegate",), speak=False)
    await replied(r, "It is Lyon.")
    assert set(hands(r)[0]) == PLAIN
    await r.step()
    r.result.set_result("It is Lyon.")
    await r.finish()
    withdrawn(r)
    assert r.llm.compared == [dict(question=QUESTION, voice="It is Lyon.", backend="It is Lyon.")]
    assert r.spoken == [("utt_1", "model", "completed", "It is Lyon.")]
    assert "[backend confirmed the model's answer]" in [line for _, line in r.a.lines]
    # The server ignores a late output for the abandoned call.
    assert r.server.accept_output(r.requests[0].call_id, lambda: ("It is Lyon.", "ok")) == (None, [])

    # The same when the merged audit asks for the tool.
    r = Rig((), speak=False, audit="merged", auditor=replay.Auditor(["tool"]), promise_delay=0)
    await replied(r, "It is Lyon.")
    await r.step()
    await r.finish()
    withdrawn(r, ("tool", "audit"))


async def silent_voice():
    # Nothing to compare: the decider is not asked, and the result is not delayed.
    r = Rig(("delegate",), speak=False)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and len(r.llm.contexts) == 1

    # A reply that was cut, or that is still being spoken when the answer is ready, is not a completed reply.
    r = Rig(("delegate", "leave"), speak=False)
    await cut_reply(r, "before")
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and len(hands(r)) == 1

    # Without a decider there is no comparison either. (A request about the user's data needs no supervisor.)
    r = Rig()
    r.a.decider = None
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and not r.llm.contexts and r.decisions() == [("delegate", "personal-request")]


async def fail_open():
    # A comparison that fails in any way lets the answer through.
    for verdict in (TimeoutError(), RuntimeError("down"), "", "not json", "[]", '{"talk":false}', '{"speak":"no"}',
                    '{"speak":null}', '{"speak":true}'):
        r = Rig(("delegate",), speak=verdict)
        await replied(r, "It is Lyon.")
        await r.step()
        await r.finish()
        r.answered()
        assert len(r.llm.compared) == 1, verdict
    # Only a literal false withholds it, also inside surrounding text.
    for verdict in ('{"speak":false}', 'Result:\n{"speak": false}\n'):
        r = Rig(("delegate",), speak=verdict)
        await replied(r, "It is Lyon.")
        await r.step()
        await r.finish()
        withdrawn(r)

    class Hangs:
        async def complete(self, messages, **kwargs):
            await asyncio.sleep(60)

    real = asyncio.timeout
    with patch.object(asyncio, "timeout", lambda seconds: real(.01)):
        assert await adds_to_reply(Hangs(), QUESTION, "It is Lyon.", "It is Lyon.") is True

    class Records:
        async def complete(self, messages, *, schema, options, timeout_s):
            self.call = messages, schema, options, timeout_s
            return Completion('{"speak":false}')

    llm = Records()
    assert await adds_to_reply(llm, "Q", "V", "B", {"reasoning_effort": "low"}) is False
    messages, schema, options, timeout_s = llm.call
    assert messages[0] == dict(role="system", content=COMPARE)
    assert json.loads(messages[1]["content"]) == dict(question="Q", voice="V", backend="B")
    assert schema["properties"] == dict(speak=dict(type="boolean")) and timeout_s == 6
    assert options == {"temperature": 0, "max_tokens": 1000, "reasoning_effort": "low"}


async def one_handover():
    async def done(r, compared):
        await asyncio.sleep(.06)  # any promise timer
        await r.flush()
        await r.step()
        await r.finish()
        r.answered()
        hand, = hands(r)
        assert hand["utterance_id"] == "utt_1" and r.receipts == ["applied"]
        assert len(r.llm.compared) == compared and not [d for d in r.decisions() if d[0] in ("retry", "covered")]
        return hand

    # A promise, then the supervisor's delegation: the promise retry finds the request already sent.
    r = Rig(("delegate",), promise_delay=.02)
    await replied(r, "Let me check.")
    assert set(await done(r, 1)) == PLAIN
    assert r.decisions() == [("delegate", "supervisor")]

    # The delegation first (the voice is silent), then a promise.
    r = Rig(("delegate",), promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step()  # the server applies the hand-over
    await r.step("speak", "Let me check.", end_of_turn=True)
    assert set(await done(r, 1)) == PLAIN

    # The supervisor leaves it, the promise retry hands over, and a revision that the supervisor
    # would delegate adds nothing.
    r = Rig(("leave", "leave", "delegate"), promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step("speak", "Let me check.", end_of_turn=True)
    await asyncio.sleep(.06)
    await r.flush()
    assert r.decisions() == [("leave", "supervisor"), ("delegate", "promise")]
    await r.hear("utt_1", QUESTION + " Please.")
    hand = await done(r, 1)
    assert set(hand) == PLAIN and len(r.llm.contexts) == 2  # the promise retry is unconditional too

    # Two promises in a row. The second finds the first call outstanding, or already answered.
    for answered in (False, True):
        r = Rig(("leave", "leave", "leave"), promise_delay=.02)
        await r.step(user_speaking=True, dt=0)
        await r.step()
        await r.hear("utt_1")
        await r.step("speak", "Let me check.", end_of_turn=True)
        await asyncio.sleep(.06)
        await r.flush()
        await r.step()
        assert len(r.requests) == 1 and r.receipts == ["applied"]
        if answered:
            await r.finish()
        await r.step("speak", "I'll check.", end_of_turn=True)
        assert model(r) == ["Let me check.", "I'll check."]
        hand = await done(r, 1)
        assert set(hand) == PLAIN and r.decisions() == [("leave", "supervisor"), ("delegate", "promise")]
        assert r.llm.compared[0]["voice"] == ("Let me check." if answered else "Let me check. I'll check.")

    # A request about the user's data, then a promise.
    r = Rig(promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1", DENTIST)
    await r.step()
    await r.step("speak", "Let me check.", end_of_turn=True)
    assert set(await done(r, 1)) == PLAIN and r.decisions() == [("delegate", "personal-request")]

    # A cut promise and a delegation, in either order.
    for first in ("delegate", "cut"):
        r = Rig(("delegate", "leave"), promise_delay=.02)
        await r.step(user_speaking=True, dt=0)
        await r.step("speak", "Let me check", dt=0)
        if first == "delegate":
            await r.hear("utt_1")
        await r.step("speak", " that")
        cut = await r.step("barge", user_speaking=True, dt=.05)
        assert any(e.get("cause") == "barge_in" for e in cut)
        if first == "cut":
            await r.hear("utt_1")
        await done(r, 0)

    # A request about the user's data, then the supervisor's delegation for the same utterance.
    r = Rig()
    r.llm = r.a.decider = Slow(("delegate",))
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", INVENTED[:16])
    await r.hear("utt_1", "What time is it there")
    assert not r.link.sent
    await r.step("speak", INVENTED[16:], end_of_turn=True)
    await r.hear("utt_1", DENTIST)
    r.llm.gate.set()
    await r.flush()
    assert r.llm.contexts and set(await done(r, 1)) == PLAIN
    assert [d for d in r.decisions() if d[0] != "leave"] == [("delegate", "personal-request")]


async def personal():
    # A request about the user's data that the voice answered correctly is not repeated.
    r = Rig(speak=False)
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    r.result.set_result(INVENTED)
    await r.finish()
    withdrawn(r, ("delegate", "personal-request"))
    assert r.spoken == [("utt_1", "model", "completed", INVENTED)] and not r.llm.contexts
    # A failed comparison lets it through, as for any other delegation.
    r = Rig(speak=TimeoutError())
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    await r.finish()
    r.answered()
    assert len(r.llm.compared) == 1


async def later_events():
    # A new utterance during the comparison changes nothing: the verdict still applies to the old one.
    for speak in (True, False):
        r = Rig(("delegate", "leave"))
        r.llm = r.a.decider = Held(("delegate", "leave"), speak)
        await replied(r, "It is Lyon.")
        await r.step()
        r.result.set_result("Paris.")
        await r.flush()
        assert len(r.llm.compared) == 0 and not r.link.of("conversation.item.create")
        await r.step(user_speaking=True)
        new = r.server.utterance_id
        await r.step()
        await r.hear(new, "Okay, thanks.")
        r.llm.gate.set()
        await r.flush()
        for _ in range(4):
            await r.step()
        assert len(r.llm.compared) == 1 and new != "utt_1"
        if speak:
            r.answered()
        else:
            withdrawn(r)

    # If the session stopped being a call meanwhile, the answer is delivered whatever the verdict.
    r = Rig(("delegate",))
    r.llm = r.a.decider = Held(("delegate",), False)
    await replied(r, "It is Lyon.")
    await r.step()
    r.result.set_result("Paris.")
    await r.flush()
    await r.a.observe_settings(dict(speak="never"))
    r.llm.gate.set()
    await r.flush()
    assert len(r.link.of("conversation.item.create")) == 1 and not r.link.of("sage.cancel")

    # An integrator that answers the call itself (answer_call) gets the same comparison.
    for speak in (False, True):
        r = Rig(("delegate",), speak=speak)
        r.a.agent = None
        await replied(r, "It is Lyon.")
        await r.step()
        call, = r.server.pending
        await r.a.answer_call(call, "It is Lyon.")
        await r.flush()
        assert len(r.llm.compared) == 1 and not r.server.pending
        assert [c["target"] for c in r.link.of("sage.cancel")] == ([] if speak else [call])
        assert len(r.link.of("conversation.item.create")) == speak
    # A call it does not know is answered as before.
    await r.a.answer_call("other", "Yes.")
    assert r.link.sent[-1]["item"]["call_id"] == "other" and len(r.llm.compared) == 1

    # The request wrapper is told what the voice has said so far, in a call only.
    seen = []

    def wrap(query, context):
        seen.append(context)
        return query

    r = Rig(("delegate",), request_wrapper=wrap)
    await replied(r, *FILLERS, question=BUTTONS)
    assert [c["voice_reply"] for c in seen] == [" ".join(FILLERS)]
    r = Rig(("delegate",), request_wrapper=wrap, checks=True)
    await replied(r, FILLERS[0], question=BUTTONS)
    assert "voice_reply" not in seen[-1] and len(seen) == 2


async def same_as_base():
    """Meetings, explicit checks and checks=False in a meeting send and log exactly what the base revision does."""
    if subprocess.run(["git", "rev-parse", "-q", "--verify", BASE + "^{commit}"], cwd=ROOT,
                      capture_output=True).returncode:
        print("SKIP comparison: no", BASE)
        return
    base, rng = replay.baseline(BASE), random.Random(731)
    cases = [replay.generate(rng) for _ in range(256)]
    on, off = dict(checks=True), dict(checks=False)
    seen = Counter()
    for modes, options in [(("never",), {}), (("when_addressed",), {}), (("never", "when_addressed"), {}),
                           (("always",), on), (("always", "never"), on), (("always", "when_addressed"), on),
                           (("never",), off), (("when_addressed",), off), (("never", "when_addressed"), off)]:
        for i, case in enumerate(cases):
            order = modes if i % 2 else modes[::-1]
            before = await replay.replay(base, order, options, case, Counter())
            after = await replay.replay(Assist, order, options, case, seen)
            assert before == after, (modes, options, i, case)
    assert seen["sage.handover"] and seen["conversation.item.create"] and not seen["compared"] and not seen["sage.cancel"]
    # A call is what differs. Every comparison there follows a completed reply, at most one per agent call
    # (replay() asserts both), and a call is withdrawn only on its verdict.
    seen = Counter()
    for case in cases:
        sent, logs, _ = await replay.replay(Assist, ("always",), {}, case, seen)
        agreed = [e["call_id"] for e in logs if e.get("reason") == "backend_agrees"]
        assert agreed == [c["target"] for c in sent if c["type"] == "sage.cancel"], case
        assert not agreed or case.verdict == "CONFIRMED"
        assert not [e for e in logs if e.get("decision") == "covered"]
    assert seen["compared"] and seen["sage.cancel"] and seen["compared"] > seen["sage.cancel"]


def test_delegate_always():
    asyncio.run(defect())
    asyncio.run(already_said())
    asyncio.run(silent_voice())
    asyncio.run(fail_open())
    asyncio.run(one_handover())
    asyncio.run(personal())
    asyncio.run(later_events())
    asyncio.run(same_as_base())


if __name__ == "__main__":
    test_delegate_always()
    print("PASS")
