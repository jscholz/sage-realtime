"""Seeded offline policy comparison. Run python tests/replay_one_answer.py [git-ref]."""
import asyncio
import json
import os
import random
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from itertools import count
from types import ModuleType, SimpleNamespace

from test_assist import Link, LLM, ROOT, QUESTION, settle
from test_assist_v2 import ASK, CLAIM, reply
from test_audit import tool
from sage_assist import Assist, Completion, Transcript
from sage_assist.supervisor import substantive


def baseline(ref):
    path = ref + ":sage_assist/assist.py"
    source = subprocess.check_output(["git", "show", path], cwd=ROOT)
    module = ModuleType("sage_assist._baseline")
    module.__package__ = "sage_assist"
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module.Assist


class Auditor:
    """Scripted merged decisions. Later audits leave the turn alone."""

    def __init__(self, steps):
        self.steps = list(steps)

    async def complete(self, messages, *, options, timeout_s):
        step = self.steps.pop(0) if self.steps else "leave"
        if step == "tool":
            return tool(json.loads(messages[-1]["content"])["latest"])
        return Completion("say short\nParis." if step == "say" else "leave")


class Scripted(LLM):
    """The scripted decider also compares an agent answer with the voice's reply. The check verdict decides."""

    def __init__(self, decisions, answer):
        super().__init__(decisions, answer)
        self.compared = []

    async def complete(self, messages, **kwargs):
        note = json.loads(messages[-1]["content"])
        if "backend" not in note:
            return await super().complete(messages, **kwargs)
        self.compared.append(note)
        return Completion(json.dumps(dict(speak=self.answer != "CONFIRMED")))


# Generate ordered versions of the review fuzz events. A receipt must refer
# to a real command, and only a reply to the same utterance can cover it.
def generate(rng):
    pick = rng.choice
    return SimpleNamespace(
        age=pick([2., 2.9, 3., 3.05, 3.1, 6., 12.]),
        reason=pick(["completed", "interrupted", "cancelled"]),
        text=pick([CLAIM, "Paris.", "The capital", "Let me check.", "", "Your next appointment starts at noon."]),
        question=pick([QUESTION, ASK, "Robin, " + QUESTION]),
        decision=pick(["delegate", "delegate", "leave", "answer"]),
        verdict=pick(["CONFIRMED", "Actually, tomorrow."]),
        follow=pick(["", "In French please.", "Okay, thanks.", ASK]),
        held=pick([True, False]), revision=pick([True, False]),
        receipt=pick(["early", "late", "dispatch", "expired"]), onset_first=pick([True, False]),
        # The decision can follow the end of the reply, or the start of the next utterance.
        decide=pick(["before", "before", "reply", "next"]),
        audit=pick(["separate", "separate", "merged"]), audited=pick(["leave", "say", "tool"]))


def original(case):
    """The event orders that the exact prediction in compare() models."""
    return case.audit == "separate" and case.decide == "before" and case.receipt != "expired"


async def replay(cls, modes, options, case, mix):
    # After a paused question the supervisor and the auditor judge all later words as they judged the question.
    again = 7 * getattr(case, "paused", 0)
    decisions = (["leave"] if case.revision else []) + [case.decision] * (1 + again) + ["leave"]
    link, llm, logs, ids = Link(), Scripted(decisions, case.verdict), [], count()
    now = 11.347
    gate = asyncio.Event()
    if case.audit == "merged":
        options = dict(options, audit="merged", auditor=Auditor((["leave"] if case.revision else []) + [case.audited] * (1 + again)))

    async def agent(request):
        await gate.wait()
        return "Agent answer"

    def log(event):
        # Record the mode in which Assist acted, for the invariants in classify().
        if event["type"] == "assist.result":  # Newer than the baseline. The scripted answers are within the spoken budget.
            assert not event["truncated"]
            return
        logs.append(dict(event, speak=a.speak) if event["type"] in ("assist.command", "assist.check_started") else event)

    a = cls(link, decider=llm, agent=agent, clock=lambda: now, log=log,
            names=["Robin"], promise_delay=0, voice_filter=False,
            uuid_factory=lambda: SimpleNamespace(hex=str(next(ids))), **options)
    a.observe_grant_delay(0)
    served, applied = 0, Counter()

    async def send(kind, /, **fields):
        mix[kind] += 1
        await a.handle(dict(type=kind, **fields))
        await settle()

    async def hear(uid, text):
        await a.transcript(Transcript(uid, text))
        await settle()

    async def next_turn():
        await send("sage.utterance", utterance_id="v", started_seq=20)

    async def receipt(hand, status):
        uid = hand["utterance_id"]
        mix["receipt:" + status] += 1
        if status == "covered":
            await send("sage.command", id=hand["event_id"], status="covered", reason="model_replied",
                       utterance_id=uid, reply_id="r")
        elif status == "expired":
            await send("sage.command", id=hand["event_id"], status="expired", reason="timeout")
        else:
            call = f"c_{uid}_{applied[uid]}"
            applied[uid] += 1
            await send("sage.command", id=hand["event_id"], status="applied", utterance_id=uid, call_id=call)
            await send("response.function_call_arguments.done", call_id=call, name="ask_agent",
                       arguments=json.dumps(dict(request=hand["query"])), sage=dict(origin="handover", utterance_id=uid))

    async def serve(status=None):
        """Answer new commands as the server would once the reply to u exists."""
        nonlocal served
        while served < len(hands := link.of("sage.handover")):
            hand, first = hands[served], not served
            served += 1
            if unconditional(hand) and status == "covered":
                status = None  # No reply covers an unconditional command on the server.
            if status:
                await receipt(hand, status)
            elif first and case.receipt == "expired":
                await receipt(hand, "expired")
            else:
                covered = hand.get("unless_replied") and hand["utterance_id"] == "u"
                await receipt(hand, "covered" if covered else "applied")

    await send("session.updated", session=dict(sage=dict(speak=modes[0])))
    await send("sage.utterance", utterance_id="u", started_seq=1)
    await send("sage.utterance", utterance_id="u", started_seq=1, ended_seq=3)
    if case.held:
        await send("sage.reply_held", utterance_id="u", held_id="h", kind="model", held_seq=4)
    if case.revision:
        await hear("u", "What about")
    if case.decide == "before":
        await hear("u", case.question)
    if len(modes) > 1:
        mix["switch:" + modes[1]] += 1
        await send("session.updated", session=dict(sage=dict(speak=modes[1])))
    if case.held:
        await send("sage.reply_dropped", held_id="h", reason="granted")
    if case.receipt == "dispatch":
        await serve("applied")
    await send("sage.unit", input_seq=5, utterance_id="u", action="speak", reply_id="r", text=case.text)
    if case.receipt == "early":
        await serve("covered")
    now += case.age
    if case.onset_first:
        await next_turn()
    event = dict(reply(case.text), reason=case.reason)
    await send(event.pop("type"), **event)
    if case.decide == "reply":
        mix["decision after reply"] += 1
        await hear("u", case.question)
    await serve()
    if not case.onset_first:
        now += 2.2
        await next_turn()
    if case.reason == "interrupted":
        mix[f"barge+utterance@{case.age}"] += 1
    if case.decide == "next":
        mix["decision after next utterance"] += 1
        await hear("u", case.question)
        await serve()
    if case.follow:
        await hear("v", case.follow)
        await serve()
    # Stand in for the continuation timer: nobody went on speaking.
    for turn in list(a.turns.values()):
        if getattr(turn, "hold", None):
            mix["released"] += 1
            a._release_hold(turn)
            await settle()
            await serve()
    gate.set()
    await settle()
    for output in link.of("conversation.item.create"):
        call = output["item"]["call_id"]
        if case.held and a.speak != "always":
            await send("sage.reply_held", utterance_id="u", held_id="held" + call, kind="result", call_id=call)
        await send("sage.unit", input_seq=21, utterance_id="v", action="speak", reply_id="result" + call,
                   admitted=[dict(kind="result", id=call)])
        await send("sage.reply.done", utterance_id="u", reply_id="result" + call, reason="completed",
                   source=dict(kind="result", call_id=call), text="Agent answer")
    await settle()
    assert not any(e["type"] == "assist.error" for e in logs), logs
    assert [e["event"] for e in logs if e["type"] == "assist.command"] == link.sent
    # At most one comparison per agent call, each about a completed reply, and only in a call.
    assert len(llm.compared) <= sum(applied.values()) and (not llm.compared or a.speak == "always")
    # A bare filler, a promise or a refusal is never compared.
    assert all(note["voice"] == case.text.strip() and case.reason == "completed"
               and substantive(note["question"], note["voice"]) for note in llm.compared)
    mix["compared"] += len(llm.compared)
    mix["merged audit"] += case.audit == "merged"
    for cmd in link.sent:
        mix[cmd["type"]] += 1
        if cmd.get("correction_of"):
            mix["correction"] += 1
    for e in logs:
        if e.get("decision") == "retry":
            mix["retry:" + e["reason"]] += 1
        if e.get("reason") == "promise":
            mix["promise"] += 1
        if e["type"] == "assist.audit":
            mix["audit:" + e["outcome"]] += 1
    mix["checks"] += len(llm.checks)
    return link.sent, [e for e in logs if e["type"].startswith("assist.")], llm.checks


def outputs(commands):
    return Counter(c["item"]["call_id"] for c in commands if c["type"] == "conversation.item.create")


def compare(before, after, case):
    """Predict the new log exactly from the baseline log and the case."""
    old, logs, checks = before
    new, actual, ran = after
    assert not ran
    counts = Counter(no_check=len(checks))
    assert len(checks) == sum(e["type"] == "assist.check_started" for e in logs)
    # Remove just the check lifecycle, including its logged wire command.
    expected, retried = [], False
    for e in logs:
        if e["type"] in ("assist.check_started", "assist.check"):
            continue
        if e["type"] == "assist.decision" and (e["decision"] == "check" or e["reason"] in ("answer_check", "correction")):
            continue
        if e["type"] == "assist.command" and e["event"].get("correction_of") == "r":
            counts["no_correction"] += 1
            continue
        # The baseline sent the delegation again after a reply had covered it. Now nothing covers it.
        if e.get("decision") == "retry":
            retried = True
            continue
        if e["type"] == "assist.command" and e["event"]["type"] == "sage.handover" and retried:
            retried = False
            continue
        # The agent's answer is predicted below.
        if e["type"] == "assist.command" and e["event"]["type"] == "conversation.item.create":
            continue
        e = deepcopy(e)
        if e["type"] == "assist.command" and e["event"]["type"] == "sage.handover":
            e["event"].pop("unless_replied", None)
            # A retry after a promise or a cut reply is unconditional too, with the default lifetime.
            if e["event"].pop("unless_replied_after", None):
                counts["retry_unconditional"] += 1
            e["event"].pop("ttl_ms", None)
        expected.append(e)

    # One hand-over for the utterance, whatever the voice said. It is applied, and the agent answers.
    hands = [e["event"] for e in expected if e["type"] == "assist.command" and e["event"]["type"] == "sage.handover"]
    assert len(hands) <= 1 and not [e for e in actual if e.get("decision") in ("covered", "retry")]
    for hand in hands:
        counts["delegate_reaches_backend"] += not outputs(old)
        if case.reason == "completed" and substantive(case.question, case.text) and case.verdict == "CONFIRMED":
            # The voice had answered and the comparison found nothing to add: the call is withdrawn.
            expected.append(dict(type="assist.decision", utterance_id="u", decision="confirmed", query=hand["query"],
                                 reason="backend_agrees", call_id="c_u_0"))
            expected.append(dict(type="assist.command", speak="always", event=dict(
                type="sage.cancel", event_id=None, target="c_u_0")))
            counts["confirmed_not_spoken"] += 1
        else:
            item = dict(type="function_call_output", call_id="c_u_0", output=json.dumps(dict(reply="Agent answer")))
            expected.append(dict(type="assist.command", speak="always", event=dict(
                type="conversation.item.create", event_id=None, item=item)))
            counts["spoken"] += 1
    # IDs shift when a correction or a retry disappears.
    for i, cmd in enumerate(e["event"] for e in expected if e["type"] == "assist.command"):
        cmd["event_id"] = str(i)
    assert expected == actual
    assert [e["event"] for e in expected if e["type"] == "assist.command"] == new
    return counts


def classify(before, after, case, strict=True):
    """Invariants for orders that compare() does not model. Every difference must belong to a named class."""
    old, logs, checks = before
    new, actual, ran = after
    counts = Counter()
    sent = [e for e in actual if e["type"] == "assist.command"]
    # No check runs, and nothing is injected, while the session is a call.
    assert not [e for e in actual if e["type"] == "assist.check_started" and e["speak"] == "always"]
    assert not [e for e in sent if e["speak"] == "always" and e["event"]["type"] == "sage.inject"]
    for e in logs:
        if e.get("speak") == "always":
            counts["no_check"] += e["type"] == "assist.check_started"
            if e["type"] == "assist.command" and e["event"]["type"] == "sage.inject":
                counts["no_correction" if e["event"].get("correction_of") else "no_say"] += 1
    for e in actual:
        if e.get("decision") == "covered":
            assert e["reply_id"] == "r" and case.reason == "completed" and e["utterance_id"] == "u"
            counts["covered"] += 1
        if e.get("decision") == "retry" and e["reason"] in ("interrupted", "cancelled"):
            assert e["reason"] == case.reason and e["utterance_id"] == "u"
        if e["type"] == "assist.dropped" and e.get("reason") == "call_mode":
            assert case.audit == "merged"
            counts["say_dropped"] += 1
    # One agent call per utterance at most. It is answered or withdrawn, never both and never twice.
    calls = outputs(new) + withdrawn(new)
    assert not outputs(new) & withdrawn(new) and all(n == 1 and call.endswith("_0") for call, n in calls.items())
    for e in actual:
        if e.get("reason") == "backend_agrees":
            # Only a completed reply can make an agent answer redundant, and only if the comparison says so.
            assert e["decision"] == "confirmed" and withdrawn(new)[e["call_id"]] and e["utterance_id"] == "u"
            assert case.reason == "completed" and case.verdict == "CONFIRMED"
            counts["confirmed_not_spoken"] += 1
    assert counts["confirmed_not_spoken"] == withdrawn(new).total()
    if missing := outputs(old) - calls:
        # A conditional command sent in a meeting was covered by a completed reply once the session was a call.
        assert not strict and case.reason == "completed" and counts["covered"] and missing.total() == 1
        counts["answer_stands"] += 1
    # A delegation that a reply used to cover now reaches the agent.
    counts["delegate_reaches_backend"] += (calls - outputs(old)).total()
    if strict:
        assert not ran
        if expired(actual) > expired(logs):
            # A call sends an expired hand-over again, also for an earlier utterance. A transcript
            # that arrives afterwards finds the request sent, and the supervisor is not asked.
            counts["expired_retried"] += 1
            again = {e["utterance_id"] for e in actual if e.get("decision") == "retry"}
            keep = lambda rows: [e for e in neutral(rows) if not (e.get("reason") == "supervisor" and e["utterance_id"] in again)]
            assert keep(logs) == keep(actual)
        else:
            assert neutral(logs) == neutral(actual)
    return counts


def expired(logs):
    return sum(e.get("decision") == "retry" and e["reason"] == "expired" for e in logs)


def unconditional(command):
    return command["type"] == "sage.handover" and not (command.get("unless_replied") or command.get("unless_replied_after"))


def withdrawn(commands):
    return Counter(c["target"] for c in commands if c["type"] == "sage.cancel")


def personal_requests(after):
    """Utterances handed over on their transcript, as the log names them."""
    new, actual, _ = after
    named = {e["utterance_id"] for e in actual if e.get("reason") == "personal-request"}
    return [uid for uid in dict.fromkeys(c["utterance_id"] for c in new if unconditional(c)) if uid in named]


def personal(after):
    """A request about the user's own data goes to the agent on its transcript, once, whatever the voice says."""
    new, actual, _ = after
    counts = Counter()
    # A switch to a meeting brings its checks back. A call has none.
    assert not [e for e in actual if e.get("speak") == "always" and (
        e["type"] == "assist.check_started" or e["type"] == "assist.command" and e["event"]["type"] == "sage.inject")]
    for uid in personal_requests(after):
        mine = [e for e in actual if e.get("utterance_id") == uid or (
            e["type"] == "assist.command" and e["event"].get("utterance_id") == uid)]
        hands = [e for e in mine if e["type"] == "assist.command" and e["event"]["type"] == "sage.handover"]
        decisions = [(e["decision"], e["reason"]) for e in mine if e["type"] == "assist.decision"
                     and e["decision"] not in ("grant", "quiet", "resume", "check", "confirmed", "inject")]
        first = next(i for i, e in enumerate(mine) if e.get("reason") == "personal-request")
        assert mine[first - 1]["type"] == "assist.transcript" and mine[first - 1]["text"] == mine[first]["query"]
        assert mine[first + 1] is hands[0] and hands[0]["speak"] == "always"
        assert all(unconditional(e["event"]) and "ttl_ms" not in e["event"] for e in hands)
        # Nothing but an expired command is sent again, and no reply covers it.
        later = decisions[decisions.index(("delegate", "personal-request")) + 1:]
        assert later == [("retry", "expired")] * (len(hands) - 1) and len(hands) <= 2, decisions
        counts["personal_handover"] += 1
    # Each call is answered or withdrawn, once.
    assert not outputs(new) & withdrawn(new)
    assert (outputs(new) + withdrawn(new)).total() == len(outputs(new) + withdrawn(new)) <= sum(
        c["type"] == "sage.handover" for c in new)
    return counts


def neutral(logs):
    """What must not change: transcripts, grants, quiet and the decisions that are not about checks or coverage."""
    kept = []
    for e in logs:
        if e["type"] == "assist.transcript":
            kept.append(e)
        elif e["type"] == "assist.command" and e["event"]["type"] not in (
                "sage.handover", "sage.inject", "sage.cancel", "conversation.item.create"):
            kept.append(dict(e, event=dict(e["event"], event_id=None)))
        elif (e["type"] == "assist.decision" and e["reason"] not in ("audit", "audit_error")
              and e["decision"] in ("grant", "quiet", "resume", "leave", "answer", "delegate")):
            # Merged decisions are left out: the auditor is not asked again about a reply that stands.
            kept.append(e)
    return kept


HALF, REST = "Robin, look up the weather in Lisbon and", "tell me if it rains on Friday."


def paused(case, follow=REST):
    """The same case with the question cut at a pause and finished by the next utterance, or left as it is."""
    return SimpleNamespace(**dict(vars(case), question=HALF, follow=follow, paused=1))


def pauses(off, on, case, modes, checked=False):
    """Name the effect of the continuation window on one replay. Only a hold changes anything, and only a call
    with the separate supervisor holds."""
    if off == on:
        return "same"

    def proper(e):
        # A hand-over as its mode requires: plain in a default call, yielding to a reply anywhere else.
        if e["speak"] == "always" and not checked:
            return unconditional(e["event"]) and "ttl_ms" not in e["event"]
        return bool(e["event"].get("unless_replied") or e["event"].get("unless_replied_after") == "r")

    commands = [e for e in on[1] if e["type"] == "assist.command" and e["event"]["type"] == "sage.handover"]
    assert all(proper(e) for e in commands)
    decisions = [e for e in on[1] if e["type"] == "assist.decision"]
    assert "always" in modes and case.audit == "separate"
    assert any(e["decision"] == "hold" and e["reason"] == "trailing_word" for e in decisions)
    before, after = ([(c["utterance_id"], c["query"]) for c in run[0] if c["type"] == "sage.handover"] for run in (off, on))
    if joined := [e for e in decisions if e["decision"] == "joined"]:
        note, = joined
        rest = next(e["text"] for e in on[1] if e["type"] == "assist.transcript" and e["utterance_id"] == "v")
        held = note["query"].removesuffix(" " + rest)
        # The half sentence is never sent on its own, and the next utterance asks for the joined words alone.
        assert (note["held_utterance_id"], note["utterance_id"]) == ("u", "v") and held != note["query"]
        assert not on[2] or off[2]
        assert ("u", held) not in after and {q for uid, q in after if uid == "v"} <= {note["query"]}
        # The supervisor's decision on the joined words is final, also when the held request was the retry of a
        # cut promise: if it delegates them they go out, or wait for a grant after a switch to a meeting.
        verdict = [e for e in decisions if e["utterance_id"] == "v" and e["reason"] in ("supervisor", "awaiting_grant")]
        if ("v", note["query"]) not in after:
            assert verdict[-1]["decision"] in ("leave", "answer") or (verdict[-1]["decision"] == "held" and len(modes) > 1)
            return f"joined: {len(before)} -> {len(after)} hand-overs, the supervisor kept the joined words from the agent"
        return f"joined: {len(before)} -> {len(after)} hand-overs"
    # Not continued. The window invents no agent answer.
    assert not outputs(on[0]) - outputs(off[0])
    held = [e for e in decisions if e["utterance_id"] == "u"]
    start = next(i for i, e in enumerate(held) if e["decision"] == "hold")
    retry, first = held[start - 1], held[start]["query"]
    if (retry["decision"], retry["query"]) == ("delegate", first) and retry["reason"] != "supervisor" and first != case.question:
        # The hold began at the retry after a reply the user cut, while only the first words of the utterance were
        # known. Without the window those words went out at once and the full transcript came too late to matter.
        # Now the request waits for it, and the first words are never sent.
        assert case.reason != "completed" and ("u", first) in before and ("u", first) not in after
        sent = [e for e in commands if e["event"]["utterance_id"] == "u"]
        if not sent:
            # The supervisor did not hand the full words over, so the retry for the first words is dropped. Here
            # the window removes a request: without it the cut reply was retried at once, whatever came later.
            full = [e for e in held[start:] if e["reason"] == "supervisor" and e["query"] == case.question]
            drop, = [e for e in on[1] if e["type"] == "assist.dropped" and e.get("decision") == "hold"]
            assert full and full[-1]["decision"] in ("leave", "answer") and drop["reason"] == "superseded"
            # A later utterance is its own request: it no longer adopts the dropped words.
            assert not [c for c in on[0] if c["type"] == "sage.handover" and c["utterance_id"] == "u"]
            return "held at the retry after a cut reply: dropped, the supervisor kept the full words from the agent"
        # Every request carries the full words (plain or yielding to a reply as its mode requires: see above). One
        # goes out, and one more per logged retry of a request that did not run (covered or expired, as without
        # the window). At most one reaches the agent.
        assert all(e["event"]["query"] == case.question for e in sent)
        assert len(sent) - sum(e["decision"] == "retry" for e in held[start:]) in (0, 1)
        assert sum(n for call, n in outputs(on[0]).items() if call.startswith("c_u_")) <= 1
        # The scripted supervisor answers in order, so the extra consultation for the full words takes the
        # decision that the next utterance got before: every request of that utterance now missing was left alone.
        rest = [e for e in decisions if e["utterance_id"] == "v" and e["reason"] == "supervisor"]
        assert all(pair in before for pair in after if pair[0] != "u")
        assert all(rest and rest[-1]["decision"] == "leave" for pair in set(before) - set(after) if pair[0] != "u")
        return "held at the retry after a cut reply: sent with the full words, not the first ones"
    # Otherwise what goes out, went out without the window too.
    assert set(after) <= set(before)
    held = held[start + 1:]
    if [e for e in held if e["decision"] == "delegate" and e["reason"] != "supervisor"]:
        # The retry is the request that follows the voice's reply, with the held words. After a promise that
        # finished it went out when the reply ended. A reply the user cut leaves the hold in place.
        assert ("u", case.question) in after
        if case.reason != "completed":
            assert any(e["event"]["query"] == case.question for e in commands)
            return "held across a cut reply: retried when the wait ended, with the held words"
        return "ended by a retry: sent at once, with the held words"
    if ("u", case.question) not in after:
        if drop := [e for e in on[1] if e["type"] == "assist.dropped" and e.get("decision") == "hold"]:
            return "dropped at release: " + drop[0]["reason"]
        if [e for e in held if (e["decision"], e["reason"]) == ("held", "awaiting_grant")]:
            assert len(modes) > 1
            return "released after a switch to a meeting: waits for a grant, as any request there"
        # With answer checks on, the answer that stands is checked.
        assert [e for e in held if e["decision"] in ("covered", "check")]
        return "covered during the hold: the voice's answer stands"
    # Where replies cover requests (a meeting, or checks on), one that the voice made in the meantime covers this
    # one, as it covers one sent while it speaks. In a default call nothing does, and no agent answer is lost.
    assert "always" not in modes[-1:] or checked or outputs(off[0]) + withdrawn(off[0]) == outputs(on[0]) + withdrawn(on[0])
    covered = (outputs(off[0]) - outputs(on[0])).total()
    return "released: sent later" + (", covered by a reply made meanwhile" if covered else "")


async def main(ref):
    base, rng = baseline(ref), random.Random(731)
    cases = [generate(rng) for _ in range(768)]
    failures, total = [], 0
    same, on = "same", dict(checks=True)
    for name, modes, options, expect in [
        ("never", ("never",), {}, same), ("when_addressed", ("when_addressed",), {}, same),
        ("switching", ("never", "when_addressed"), {}, same),
        ("always checks=True", ("always",), on, same),
        ("always<->never checks=True", ("always", "never"), on, same),
        ("always<->when_addressed checks=True", ("always", "when_addressed"), on, same),
        ("always default", ("always",), {}, "classes"),
        ("always<->never default", ("always", "never"), {}, "invariants"),
        ("always<->when_addressed default", ("always", "when_addressed"), {}, "invariants")]:
        mix, counts, effects = Counter(), Counter(unexpected=0, missing_outputs=0), Counter()
        for i, case in enumerate(cases):
            order = modes if i % 2 else modes[::-1]
            before = await replay(base, order, options, case, mix)
            off = dict(options, continuation_s=0, personal_interrupts=False)
            after = await replay(Assist, order, off, case, Counter())
            for variant in (case, paused(case), paused(case, "")):
                effects[pauses(await replay(Assist, order, off, variant, Counter()),
                               await replay(Assist, order, dict(options, personal_interrupts=False), variant, Counter()), variant, order,
                               bool(options.get("checks")))] += 1
            counts["different"] += before != after
            if expect != same and personal_requests(after):
                # Check the hand-over itself, then every other class with the option off.
                try:
                    counts.update(personal(after))
                except (AssertionError, ValueError, KeyError, IndexError, StopIteration):
                    failures.append((name, i, "personal"))
                    counts["unexpected"] += 1
                after = await replay(Assist, order, dict(off, personal_handover=False), case, Counter())
            counts["missing_outputs"] += (outputs(before[0]) - outputs(after[0]) - withdrawn(after[0])).total()
            try:
                if expect == same:
                    assert before == after
                elif expect == "invariants":
                    counts.update(classify(before, after, case, strict=False))
                elif original(case):
                    counts["predicted"] += 1
                    counts.update(compare(before, after, case))
                else:
                    counts.update(classify(before, after, case))
            except (AssertionError, ValueError, KeyError, IndexError):
                if len(failures) < int(os.environ.get("SHOW", 1)):
                    import traceback
                    traceback.print_exc()
                    print("Unexpected", name, i, case, *before, "--", *after, sep="\n", file=sys.stderr)
                failures.append((name, i))
                counts["unexpected"] += 1
        total += counts["different"]
        print(name, len(cases), dict(counts))
        print("  base mix", dict(sorted(mix.items())))
        print("  continuation_s 2.0 against 0, each case as is and with a paused question, continued or not", dict(sorted(effects.items())))
    print("different from", ref, "with continuation_s=0:", total)
    assert not failures, failures


if __name__ == "__main__":
    # The baseline is the last commit before the one-answer rule.
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "176de30"))
