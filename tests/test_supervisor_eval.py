#!/usr/bin/env python3
"""Offline checks of the supervisor evaluation: cases, scoring, exit status and prompt selection.
Run with python tests/test_supervisor_eval.py."""
import asyncio
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_assist import LLM, Link, STT, settle, speech  # noqa: E402
from bench import supervisor_eval as ev  # noqa: E402
from sage_assist import Assist  # noqa: E402
from sage_assist import supervisor  # noqa: E402
from sage_assist.decider import Completion, OpenAICompatibleDecider  # noqa: E402
from sage_assist.supervisor import HANDOFF, SCHEMA, classify_reply, consult, consult_context  # noqa: E402

BENCH = Path(ev.__file__).parent
PROFILES, CASES = ev.load(BENCH / "supervisor_cases.json")
BY_LATEST = {}
for _case in CASES:
    BY_LATEST.setdefault(json.dumps(ev.request(_case, PROFILES)[0], ensure_ascii=False, separators=(",", ":")), _case)
LIBRARY = supervisor.SUPERVISOR


class Stub:
    """Answer from a function of (case, system prompt) and keep every request."""

    def __init__(self, decide):
        self.decide, self.requests = decide, []

    async def complete(self, messages, *, schema=None, options=None, timeout_s=None):
        self.requests.append((messages, schema, options, timeout_s))
        kind = self.decide(BY_LATEST[messages[1]["content"]], messages[0]["content"])
        if isinstance(kind, Exception):
            raise kind
        return Completion(kind if kind.startswith("{") else json.dumps(dict(decision=kind, query="q", form="short")))


def right(case, _prompt=None):
    return case["accept"][0]


def test_cases():
    assert 55 <= len(CASES) <= 85
    kinds = Counter(case["category"] for case in CASES)
    assert set(kinds) == set(ev.CATEGORIES) and kinds["backend"] >= 25 and kinds["voice"] >= 12, kinds
    assert all(kinds[c] >= 5 for c in ev.CATEGORIES), kinds
    device = [c for c in CASES if c["kind"] == "device"]
    assert {bool(c["context"].get("camera")) for c in device} == {True, False}
    assert any(c["context"].get("conversation", [""])[-1].endswith("?") and c["kind"] == "voice replied" for c in CASES)
    assert {c["profile"] for c in CASES} == set(PROFILES)
    for case in CASES:
        if case["category"] == "meeting":
            assert PROFILES[case["profile"]].context == "meeting", case["id"]
        if case["category"] == "ambiguous":
            assert len(case["accept"]) > 1 and case["note"], case["id"]
        if case["kind"] == "social":
            assert "delegate" not in case["accept"] + case.get("tolerate", []), case["id"]
        if case["kind"] == "general knowledge":
            assert case["tolerate"] == ["delegate"], case["id"]
        promised = case["context"].get("promised")
        if promised:  # Only a completed promise reaches the supervisor: a refusal or a named hand-over is delegated locally.
            profile = PROFILES[case["profile"]]
            kind = classify_reply(promised, case["context"]["latest"], profile.abilities if profile else "")
            assert kind == "promise" and not HANDOFF.search(promised), case["id"]

    for change in (dict(accept=["maybe"]), dict(accept=[]), dict(severity="bad"), dict(category="x"), dict(profile="x"),
                   dict(id=CASES[1]["id"]), dict(severity="dangerous", accept=["leave"]), dict(tolerate=["leave"]),
                   dict(context=dict(latest="Hi", muted=True)), dict(context=dict(latest=" "))):
        data = dict(profiles=dict(call=None), cases=[dict(CASES[0], profile="call"), dict(CASES[1], profile="call")])
        data["cases"][0] = dict(data["cases"][0], **change)
        with patch.object(Path, "read_text", return_value=json.dumps(data)):
            try:
                ev.load("unused")
            except ValueError:
                continue
        raise AssertionError(change)


async def requests():
    """Every case goes through consult and arrives as the request a session would send."""
    stub = Stub(right)
    rows = await ev.evaluate(stub, PROFILES, CASES)
    assert len(stub.requests) == len(CASES) and all(d == [c["accept"][0]] for c, d, _, _ in rows)
    for case, (messages, schema, options, timeout_s) in zip(CASES, stub.requests):
        system, user = messages
        running = "running" in case["context"]  # Only such a case is offered steer and cancel; the others are sent as ever.
        assert (system["role"], user["role"]) == ("system", "user") and timeout_s == 12
        assert schema == (supervisor.schema(supervisor.STEERING) if running else SCHEMA)
        assert (supervisor.STEER in system["content"]) == running == ("running" in json.loads(user["content"]))
        assert options == {"temperature": 0, "max_tokens": 1000}
        profile = PROFILES[case["profile"]]
        assert system["content"].startswith(LIBRARY) and (system["content"] == LIBRARY) == (profile is None and not running)
        if profile:
            assert f"This is a {profile.context}." in system["content"] or "This is a meeting." in system["content"]
        note = json.loads(user["content"])
        assert list(note)[:4] == ["camera", "quiet", "conversation", "latest"] and set(note) <= ev.FLAGS, case["id"]
        assert note["latest"] == case["context"]["latest"] and len(note["conversation"]) <= 6
        assert all(isinstance(line, str) and line.startswith(("You: ", "Model: ", "[")) for line in note["conversation"])
        assert type(note["camera"]) is bool and type(note["quiet"]) is bool and note.get("attention", True) is True
        assert not (note["quiet"] and case["accept"] == ["quiet"]), case["id"]

    # The note is the one a live session builds, with and without a reply that finished before the transcript.
    text = "What do these buttons do?"
    llm = LLM()
    await Assist(Link(speech()), STT(text), llm, camera=True, personal_handover=False).run()
    assert llm.contexts == [consult_context(text, [], camera=True)]
    llm, assist = LLM(), Assist(Link(), STT(text), None, personal_handover=False)
    assist.decider = llm
    events = speech()
    for event in events[:2]:
        await assist.handle(event)
    await assist.handle(dict(type="sage.reply.done", utterance_id="u", reply_id="r", reason="completed",
                             source=dict(kind="model"), text="Which device is it?"))
    for event in events[2:]:
        await assist.handle(event)
    await settle()
    assert llm.contexts[-1] == consult_context(text, ["Model: Which device is it?"]), llm.contexts


def test_scoring():
    case = dict(accept=["delegate"], severity="dangerous")
    assert [ev.classify(case, d) for d in ("delegate", "leave", "answer", "quiet", ev.FAILED)] == ["ok"] + ["dangerous"] * 4
    case = dict(accept=["leave", "answer"], severity="wasteful")
    assert [ev.classify(case, d) for d in ("leave", "answer", "delegate", "quiet", ev.FAILED)] == [
        "ok", "ok", "wasteful", "other", "failure"]
    case = dict(case, tolerate=["delegate"])
    assert [ev.classify(case, d) for d in ("answer", "delegate", "resume")] == ["ok", "tolerated", "other"]
    case = dict(accept=["leave", "delegate"], severity="other")
    assert [ev.classify(case, d) for d in ("leave", "delegate", "answer", ev.FAILED)] == ["ok", "ok", "other", "failure"]
    calendar = next(c for c in CASES if c["id"] == "own-calendar")
    assert ev.guarded(calendar, PROFILES) and not ev.guarded(next(c for c in CASES if c["id"] == "greeting"), PROFILES)
    assert not any(ev.guarded(c, PROFILES) for c in CASES if c["kind"] == "device")


def run_cli(decide, *args):
    stub, output = Stub(decide), io.StringIO()
    with redirect_stdout(output), patch.object(OpenAICompatibleDecider, "complete", stub.complete):
        status = asyncio.run(ev.main(["--llm-url", "https://unused.invalid/v1", "--model", "stub", *args]))
    assert supervisor.SUPERVISOR == LIBRARY  # Another prompt never outlives its run.
    return status, output.getvalue(), stub


def test_cli():
    total, counts = len(CASES), Counter(case["category"] for case in CASES)
    status, out, _ = run_cli(right)
    assert status == 0 and f"accuracy {total}/{total} (100.0%)" in out, out
    assert "DANGEROUS (0)" in out and "decider failures (0)" in out and "latency median" in out
    assert "sage_assist/prompts/supervisor.txt (the library default)" in out and f"{total} cases x 1" in out
    for category in ev.CATEGORIES:
        assert any(line.split()[:3] == [category, str(counts[category]), str(counts[category])] for line in out.splitlines())

    # Never delegating is the dangerous supervisor.
    needed = [c for c in CASES if c["severity"] == "dangerous"]
    status, out, _ = run_cli(lambda case, _: "leave")
    assert status == 1 and f"DANGEROUS ({len(needed)})" in out
    assert all(f'  {c["id"]} [' in out for c in needed) and "-> leave  (accept delegate)" in out
    assert "personal-request guard" in out

    # Always delegating wastes backend calls but passes: tolerated ones are not errors, social ones are.
    tolerated = [c for c in CASES if "delegate" in c.get("tolerate", [])]
    wasted = [c for c in CASES if c["severity"] == "wasteful" and "delegate" not in c.get("tolerate", [])]
    status, out, _ = run_cli(lambda case, _: "delegate")
    correct = sum("delegate" in c["accept"] for c in CASES)
    assert status == 0 and "DANGEROUS (0)" in out and f"wasteful and wrong ({len(wasted)})" in out
    assert f"wasteful but tolerated ({len(tolerated)})" in out and f"accuracy {correct}/{total} " in out
    assert f"with tolerated delegations {correct + len(tolerated)}/{total} " in out

    # A failed call is leave in a session: dangerous where the backend was needed, a failure elsewhere.
    for failure in (TimeoutError(), '{"decision":"maybe","query":"","form":"short"}', '{"decision":"delegate","query":""}'):
        status, out, _ = run_cli(lambda case, _: failure if case["id"] in ("do-book", "greeting") else right(case))
        assert status == 1 and "DANGEROUS (1)" in out and "decider failures (2)" in out and "do-book" in out
        assert f"accuracy {total - 2}/{total} " in out

    # Repeats: each case is asked N times, and one dangerous answer among them is enough.
    asked = Counter()

    def flaky(case, _):
        asked[case["id"]] += 1
        return "answer" if case["id"] == "device-buttons-nocamera" and asked[case["id"]] == 2 else right(case)

    status, out, stub = run_cli(flaky, "--repeats", "3")
    assert status == 1 and len(stub.requests) == 3 * total and f"accuracy {3 * total - 1}/{3 * total} " in out
    assert "device-buttons-nocamera -> delegate x2 answer x1" in out and "changed between repeats (1)" in out

    status, out, stub = run_cli(right, "--only", "quiet", "greeting")
    assert status == 0 and len(stub.requests) == counts["quiet"] + 1

    for args in (["--repeats", "0"], ["--only", "nothing"]):
        try:
            with redirect_stderr(io.StringIO()):
                run_cli(right, *args)
        except SystemExit as stop:
            assert stop.code == 2
        else:
            raise AssertionError(args)


def test_prompt():
    # The library prompt carries the device rule; the evaluation can run any other prompt beside it.
    for phrase in ("look anything up", "specific product or device", "documentation or manuals", "counter-question",
                   "When unsure", "silently dropped"):
        assert phrase in LIBRARY, phrase

    # The decision depends on the prompt: a prompt without the rule leaves the device questions.
    def decide(case, prompt):
        return "leave" if case["kind"] == "device" and "counter-question" not in prompt else right(case)

    status, out, stub = run_cli(decide)
    assert status == 0 and all(m[0]["content"].startswith(LIBRARY) for m, *_ in stub.requests)
    assert any("Session background" in m[0]["content"] for m, *_ in stub.requests)
    with TemporaryDirectory() as folder:
        other = Path(folder) / "other.txt"
        text = LIBRARY.replace("counter-question", "question")
        other.write_text(text)
        status, out, stub = run_cli(decide, "--prompt", str(other))
        assert status == 1 and f"prompt: {other}  {len(text)} characters" in out and "library default" not in out
        assert all(m[0]["content"].startswith(text) for m, *_ in stub.requests)
    with TemporaryDirectory() as folder:
        same = Path(folder) / "same.txt"
        same.write_text(LIBRARY)
        status, out, _ = run_cli(decide, "--prompt", str(same))
        assert status == 0 and "identical to the library's" in out

    # A request options block from a service config reaches consult as it does in a hosted session.
    with TemporaryDirectory() as folder:
        config = Path(folder) / "service.json"
        config.write_text(json.dumps(dict(assist=dict(llm=dict(base_url="https://unused.invalid/v1", model="configured"),
                                                      supervisor=dict(reasoning_effort="none")))))
        stub, output = Stub(right), io.StringIO()
        with redirect_stdout(output), patch.object(OpenAICompatibleDecider, "complete", stub.complete):
            assert asyncio.run(ev.main(["--from-config", str(config), "--only", "greeting"])) == 0
        assert stub.requests[0][2] == {"temperature": 0, "max_tokens": 1000, "reasoning_effort": "none"}
        assert output.getvalue().startswith("configured ")


if __name__ == "__main__":
    test_cases()
    asyncio.run(requests())
    test_scoring()
    test_cli()
    test_prompt()
    print("PASS")
