"""Seeded offline policy comparison. Run python tests/replay_one_answer.py [git-ref]."""
import asyncio
import json
import random
import subprocess
import sys
from collections import Counter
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


async def replay(cls, mode, options, case):
    reason, age, text, decision, verdict, late_receipt, follow, revision = case
    link, llm, logs, ids = Link(), LLM(["leave", decision] if revision else [decision], verdict), [], count()
    now = 0
    gate = asyncio.Event()

    async def agent(request):
        await gate.wait()
        return "Agent answer"

    a = cls(link, decider=llm, agent=agent, clock=lambda: now, log=logs.append,
            uuid_factory=lambda: SimpleNamespace(hex=str(next(ids))), **options)

    async def send(kind, **fields):
        await a.handle(dict(type=kind, **fields))
        await settle()

    await send("session.updated", session=dict(sage=dict(speak=mode)))
    await send("sage.utterance", utterance_id="u", started_seq=1)
    await send("sage.unit", input_seq=2, utterance_id="u", action="speak", reply_id="r", text=text)
    if revision:
        await a.transcript(Transcript("u", "What about"))
        await settle()
    await a.transcript(Transcript("u", ASK if text == CLAIM else QUESTION))
    await settle()

    async def coverage():
        for h in link.of("sage.handover"):
            if h.get("unless_replied"):
                await send("sage.command", id=h["event_id"], status="covered", reason="model_replied", reply_id="r")

    if not late_receipt:
        await coverage()
    now = age
    await a.handle(dict(reply(text), reason=reason))
    await settle()
    if late_receipt:
        await coverage()
    for h in link.of("sage.handover"):
        if h.get("unless_replied_after"):
            await send("sage.command", id=h["event_id"], status="applied", call_id="c")
            await send("response.function_call_arguments.done", call_id="c", name="ask_agent",
                       arguments=json.dumps(dict(request=h["query"])), sage=dict(origin="handover", utterance_id="u"))
    if follow:
        now += 2.2
        await send("sage.utterance", utterance_id="v", started_seq=10)
        if follow == "words":
            await a.transcript(Transcript("v", "I can try to do that."))
            await settle()
    now = age + 10.8
    gate.set()
    await settle()
    assert not [e for e in logs if e["type"] == "assist.error"], logs
    return llm.contexts, llm.checks, link.sent, logs


def compare(before, after, case):
    reason, age, _, decision, _, _, follow, _ = case
    contexts, checks, old, old_log = before
    new_contexts, new_checks, new, new_log = after
    if follow == "words":
        # An existing handover owns the continuation. No second supervisor request.
        assert contexts[-1]["latest"] == "I can try to do that."
        contexts = contexts[:-1]
        transcripts = [e["text"] for e in new_log if e["type"] == "assist.transcript"]
        assert transcripts[-1] == contexts[-1]["latest"] + " I can try to do that."
    assert len(checks) == sum(e["type"] == "assist.check_started" for e in old_log)
    assert not any(e["type"] == "assist.check_started" for e in new_log)
    assert contexts == new_contexts and not new_checks
    counts = Counter()
    counts["no check"] = len(checks)
    expected = []
    for e in old:
        if e["type"] == "sage.inject" and e.get("correction_of") == "r":
            counts["no correction"] += 1
        else:
            expected.append(e)
    assert new[:len(expected)] == expected
    extra = new[len(expected):]
    if extra:
        assert reason != "completed" and decision == "delegate"
        hand, output = extra
        assert hand["type"] == "sage.handover" and hand["unless_replied_after"] == "r"
        assert hand["utterance_id"] == "u" and hand["query"] == contexts[-1]["latest"]
        assert output["type"] == "conversation.item.create" and output["item"]["call_id"] == "c"
        assert json.loads(output["item"]["output"]) == dict(reply="Agent answer")
        counts["unfinished handover"] += 1
        if follow:
            assert reason == "interrupted" and age <= 3
            counts["early result"] += 1
    return counts


async def main(ref):
    base = baseline(ref)
    rng = random.Random(731)
    cases = []
    for _ in range(512):
        reason = rng.choice(["completed", "interrupted", "cancelled"])
        age = rng.randint(1, 7)
        follow = reason == "interrupted" and age <= 3 and rng.choice([True, False])
        text, decision = rng.choice([CLAIM, "Paris."]), rng.choice(["delegate", "leave"])
        if follow and decision == "delegate" and len(cases) % 2:
            follow = "words"
        cases.append((reason, age, text, decision,
                      rng.choice(["CONFIRMED", "Actually, tomorrow."]), rng.choice([True, False]),
                      follow, rng.choice([True, False])))
    print("speak checks sequences no_check no_correction unfinished_handover early_result unexpected")
    for mode, options in (("never", {}), ("when_addressed", {}), ("always", dict(checks=True)), ("always", {})):
        counts = Counter()
        for case in cases:
            before, after = [await replay(cls, mode, options, case) for cls in (base, Assist)]
            try:
                if mode == "always" and not options:
                    counts.update(compare(before, after, case))
                else:
                    assert before == after
            except (AssertionError, ValueError, KeyError, IndexError):
                if not counts["unexpected"]:
                    print("Unexpected", case, before, after, file=sys.stderr)
                counts["unexpected"] += 1
        print(mode, options.get("checks", "default"), len(cases), counts["no check"], counts["no correction"],
              counts["unfinished handover"], counts["early result"], counts["unexpected"])
        assert not counts["unexpected"]


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "origin/main"))
