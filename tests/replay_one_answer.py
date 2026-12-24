"""Seeded offline policy comparison. Run python tests/replay_one_answer.py [git-ref]."""
import asyncio
import json
import random
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from itertools import count
from types import ModuleType, SimpleNamespace

from test_assist import Link, LLM, ROOT, QUESTION, settle
from test_assist_v2 import ASK, CLAIM, reply
from sage_assist import Assist, Transcript


def baseline(ref):
    path = ref + ":sage_assist/assist.py"
    source = subprocess.check_output(["git", "show", path], cwd=ROOT)
    module = ModuleType("sage_assist._baseline")
    module.__package__ = "sage_assist"
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module.Assist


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
        receipt=pick(["early", "late", "dispatch"]), onset_first=pick([True, False]))


async def replay(cls, modes, options, case, mix):
    decisions = (["leave"] if case.revision else []) + [case.decision, "leave"]
    link, llm, logs, ids = Link(), LLM(decisions, case.verdict), [], count()
    now = 11.347
    gate = asyncio.Event()

    async def agent(request):
        await gate.wait()
        return "Agent answer"

    a = cls(link, decider=llm, agent=agent, clock=lambda: now, log=logs.append,
            names=["Robin"], promise_delay=0, voice_filter=False,
            uuid_factory=lambda: SimpleNamespace(hex=str(next(ids))), **options)
    a.observe_grant_delay(0)

    async def send(kind, /, **fields):
        mix[kind] += 1
        await a.handle(dict(type=kind, **fields))
        await settle()

    async def hear(uid, text):
        await a.transcript(Transcript(uid, text))
        await settle()

    async def next_turn():
        await send("sage.utterance", utterance_id="v", started_seq=20)

    async def receipt(hand, covered):
        if covered:
            await send("sage.command", id=hand["event_id"], status="covered", reason="model_replied",
                       utterance_id="u", reply_id="r")
        else:
            await send("sage.command", id=hand["event_id"], status="applied", utterance_id="u", call_id="c")
            await send("response.function_call_arguments.done", call_id="c", name="ask_agent",
                       arguments=json.dumps(dict(request=hand["query"])), sage=dict(origin="handover", utterance_id="u"))

    await send("session.updated", session=dict(sage=dict(speak=modes[0])))
    await send("sage.utterance", utterance_id="u", started_seq=1)
    await send("sage.utterance", utterance_id="u", started_seq=1, ended_seq=3)
    if case.held:
        await send("sage.reply_held", utterance_id="u", held_id="h", kind="model", held_seq=4)
    if case.revision:
        await hear("u", "What about")
    await hear("u", case.question)
    if len(modes) > 1:
        mix["switch"] += 1
        await send("session.updated", session=dict(sage=dict(speak=modes[1])))
    if case.held:
        await send("sage.reply_dropped", held_id="h", reason="granted")
    initial = link.of("sage.handover")
    if case.receipt == "dispatch":
        for hand in initial:
            await receipt(hand, False)
    await send("sage.unit", input_seq=5, utterance_id="u", action="speak", reply_id="r", text=case.text)
    if case.receipt == "early":
        for hand in initial:
            await receipt(hand, True)
    now += case.age
    if case.onset_first:
        await next_turn()
    event = dict(reply(case.text), reason=case.reason)
    await send(event.pop("type"), **event)
    if case.receipt == "late":
        for hand in initial:
            await receipt(hand, True)
    if not case.onset_first:
        now += 2.2
        await next_turn()
    if case.reason == "interrupted":
        mix[f"barge+utterance@{case.age}"] += 1
    if case.follow:
        await hear("v", case.follow)
    for hand in link.of("sage.handover")[len(initial):]:
        assert hand.get("unless_replied_after") == "r"
        await receipt(hand, False)
    gate.set()
    await settle()
    if link.of("conversation.item.create"):
        if case.held and a.speak != "always":
            await send("sage.reply_held", utterance_id="u", held_id="result", kind="result", call_id="c")
        await send("sage.unit", input_seq=21, utterance_id="v", action="speak", reply_id="result",
                   admitted=[dict(kind="result", id="c")])
        await send("sage.reply.done", utterance_id="u", reply_id="result", reason="completed",
                   source=dict(kind="result", call_id="c"), text="Agent answer")
    await settle()
    assert not any(e["type"] == "assist.error" for e in logs), logs
    assert [e["event"] for e in logs if e["type"] == "assist.command"] == link.sent
    for cmd in link.sent:
        mix[cmd["type"]] += 1
        if cmd.get("correction_of"):
            mix["correction"] += 1
    for e in logs:
        if e.get("decision") == "retry":
            mix["retry:" + e["reason"]] += 1
        if e.get("reason") == "promise":
            mix["promise"] += 1
    mix["checks"] += len(llm.checks)
    return link.sent, [e for e in logs if e["type"].startswith("assist.")], llm.checks


def outputs(commands):
    return Counter(c["item"]["call_id"] for c in commands if c["type"] == "conversation.item.create")


def compare(before, after, case):
    old, logs, checks = before
    new, actual, ran = after
    assert not ran
    counts = Counter(no_check=len(checks))
    assert len(checks) == sum(e["type"] == "assist.check_started" for e in logs)
    # Remove just the check lifecycle, including its logged wire command.
    expected = []
    for e in logs:
        if e["type"] in ("assist.check_started", "assist.check"):
            continue
        if e["type"] == "assist.decision" and (e["decision"] == "check" or e["reason"] in ("answer_check", "correction")):
            continue
        if e["type"] == "assist.command" and e["event"].get("correction_of") == "r":
            counts["no_correction"] += 1
            continue
        expected.append(deepcopy(e))

    # Predict the retry from the baseline receipt, independently of the new logs.
    initial = [c for c in old if c.get("unless_replied")]
    retried = any(c.get("unless_replied_after") for c in old)
    if initial and not retried and case.reason != "completed" and case.receipt != "dispatch":
        hand, = initial
        retry = dict(type="assist.decision", utterance_id="u", decision="retry",
                     reason=case.reason, query=hand["query"])
        i = next((i for i, e in enumerate(expected) if e.get("utterance_id") == "v"), len(expected))
        command = dict(type="sage.handover", event_id=None,
                       utterance_id="u", query=hand["query"], unless_replied_after="r")
        if case.onset_first:
            command["ttl_ms"] = 2000
        expected[i:i] = [retry, dict(type="assist.command", event=command)]
        item = dict(type="function_call_output", call_id="c", output=json.dumps(dict(reply="Agent answer")))
        expected.append(dict(type="assist.command", event=dict(type="conversation.item.create",
                             event_id=None, item=item)))
        counts["unfinished"] += 1
    # IDs shift when a correction disappears or a retry is added.
    for i, cmd in enumerate(e["event"] for e in expected if e["type"] == "assist.command"):
        cmd["event_id"] = str(i)
    assert expected == actual
    assert [e["event"] for e in expected if e["type"] == "assist.command"] == new
    return counts


async def main(ref):
    base, rng = baseline(ref), random.Random(731)
    cases = [generate(rng) for _ in range(512)]
    failures = []
    for name, modes, options in [
        ("never", ("never",), {}), ("when_addressed", ("when_addressed",), {}),
        ("switching", ("never", "when_addressed"), {}),
        ("always checks=True", ("always",), dict(checks=True)), ("always default", ("always",), {})]:
        mix, counts = Counter(), Counter(unexpected=0, missing_outputs=0)
        for i, case in enumerate(cases):
            order = modes if i % 2 else modes[::-1]
            before = await replay(base, order, options, case, mix)
            after = await replay(Assist, order, options, case, Counter())
            counts["different"] += before != after
            missing = outputs(before[0]) - outputs(after[0])
            counts["missing_outputs"] += missing.total()
            if missing:
                print("Missing agent output", name, i, missing, case)
            try:
                assert not missing
                if name == "always default":
                    counts.update(compare(before, after, case))
                else:
                    assert before == after
            except (AssertionError, ValueError, KeyError, IndexError):
                if not failures:
                    print("Unexpected", name, i, case, before, after, file=sys.stderr)
                failures.append((name, i))
                counts["unexpected"] += 1
        print(name, len(cases), dict(counts))
        print("  base mix", dict(sorted(mix.items())))
    assert not failures, failures


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "origin/main"))
