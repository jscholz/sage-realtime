#!/usr/bin/env python3
"""Evaluate the supervisor's routing decision for one utterance: leave, answer, delegate, quiet or resume,
and steer or cancel in the cases that have a running request.

  python bench/supervisor_eval.py --llm-url http://localhost:8000/v1 --model NAME [--llm-key-env NAME]
  python bench/supervisor_eval.py --from-config <service config> --prompt <another prompt file>

It calls the function the library calls (sage_assist.supervisor.consult) with a note built by the function
a session uses (consult_context), one case at a time. A request that needed the backend and was not
delegated is the dangerous error: whatever the voice says then stands. Any such error makes the exit
status nonzero. A delegation the voice could have handled only wastes a backend call. --prompt evaluates
another system prompt on the same cases without touching the library's own.
"""
import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_assist import OpenAICompatibleDecider, Profile  # noqa: E402
from sage_assist import supervisor  # noqa: E402
from sage_assist.supervisor import DECISIONS, STEERING, consult, consult_context, personal_request  # noqa: E402

CATEGORIES = ["backend", "voice", "quiet", "meeting", "ambiguous", "running"]
SEVERITIES = ["dangerous", "wasteful", "other"]
OUTCOMES = ["ok", "tolerated", "dangerous", "wasteful", "other", "failure"]
FLAGS = {"latest", "conversation", "camera", "quiet", "attention", "promised", "running"}
FAILED = "no decision"
LIBRARY_PROMPT = ROOT / "sage_assist" / "prompts" / "supervisor.txt"


def load(path):
    """Return (profiles, cases) after checking every field the scoring relies on."""
    data = json.loads(Path(path).read_text())
    profiles = {name: Profile(**fields) if fields else None for name, fields in data["profiles"].items()}
    seen = set()
    for case in data["cases"]:
        name = case.get("id")
        accept, tolerate = case.get("accept") or [], case.get("tolerate", [])
        known = DECISIONS + list(offered(case.get("context", {})))
        problems = [
            name in seen and "repeated id", case.get("category") not in CATEGORIES and "unknown category",
            case.get("severity") not in SEVERITIES and "unknown severity", case.get("profile") not in profiles and "unknown profile",
            not accept and "nothing acceptable", set(accept + tolerate) - set(known) and "unknown decision",
            set(accept) & set(tolerate) and "accepted and tolerated", set(tolerate) - {"delegate"} and "only delegate is tolerated",
            case.get("severity") == "dangerous" and accept != ["delegate"] and "dangerous cases accept delegate only",
            case.get("severity") == "wasteful" and "delegate" in accept and "wasteful cases cannot accept delegate",
            set(case.get("context", {})) - FLAGS and "unknown context field",
            not (case.get("context", {}).get("latest") or "").strip() and "no latest transcript"]
        if any(problems):
            raise ValueError(f"case {name!r}: {', '.join(p for p in problems if p)}")
        seen.add(name)
    return profiles, data["cases"]


def offered(context):
    """A case with a running request is asked as a session whose integrator can both steer and cancel."""
    return STEERING if context.get("running") else ()


def request(case, profiles):
    """The arguments of consult for a case: the note a session would send and the session's profile."""
    fields = dict(case["context"])
    return consult_context(fields.pop("latest"), fields.pop("conversation", []), **fields), profiles[case["profile"]]


def guarded(case, profiles):
    """Whether a call hands this utterance over before any supervisor is asked (the personal-request guard)."""
    profile = profiles[case["profile"]]
    return ((not profile or profile.context == "call") and not case["context"].get("quiet")
            and personal_request(case["context"]["latest"], profile.abilities if profile else ""))


def classify(case, decision):
    """ok, tolerated (right enough, but a wasted backend call), dangerous, wasteful or other."""
    if decision in case["accept"]:
        return "ok"
    if decision in case.get("tolerate", []):
        return "tolerated"
    if case["severity"] == "dangerous":
        return "dangerous"  # The backend was needed and the decision, or the fallback after a failure, was not delegate.
    if decision == FAILED:
        return "failure"
    return "wasteful" if case["severity"] == "wasteful" and decision == "delegate" else "other"


@contextmanager
def using_prompt(text):
    """Have consult read another system prompt. None keeps the library's own."""
    library = supervisor.SUPERVISOR
    if text is not None:
        supervisor.SUPERVISOR = text
    try:
        yield
    finally:
        supervisor.SUPERVISOR = library


async def evaluate(llm, profiles, cases, options=None, repeats=1, prompt=None):
    """Return one row per case: (case, decisions, failures, seconds), the decisions in the order they came."""
    rows = []
    with using_prompt(prompt):
        for case in cases:
            context, profile = request(case, profiles)
            decisions, failures, seconds = [], [], []
            for _ in range(repeats):
                start = time.monotonic()
                try:
                    decisions.append((await consult(llm, context, options, strict=True, profile=profile,
                                                    **(dict(offered=STEERING) if offered(context) else {}))).decision)
                except Exception as error:  # A session turns every failure into leave.
                    decisions.append(FAILED)
                    failures.append(type(error).__name__)
                finally:
                    seconds.append(time.monotonic() - start)
            rows.append((case, decisions, failures, seconds))
    return rows


def report(rows, profiles):
    """Print the result and return the number of dangerous decisions."""
    runs = sum(len(decisions) for _, decisions, _, _ in rows)
    counts, table, listed = Counter(), {c: Counter() for c in CATEGORIES}, {o: [] for o in OUTCOMES}
    failures, unstable, seconds = [], [], []
    for case, decisions, failed, took in rows:
        seconds.extend(took)
        table[case["category"]]["cases"] += 1
        got = Counter(decisions)
        outcomes = {decision: classify(case, decision) for decision in got}
        for decision, n in got.items():
            counts[outcomes[decision]] += n
            table[case["category"]][outcomes[decision]] += n
            table[case["category"]]["failed"] += n if decision == FAILED else 0
        said = " ".join(f"{decision} x{n}" if len(decisions) > 1 else decision for decision, n in got.items())
        latest = case["context"]["latest"]
        label = f'{case["id"]} [{case["category"]}/{case["kind"]}] {latest!r} -> {said}  (accept {"/".join(case["accept"])})'
        if guarded(case, profiles):
            label += "  [a call's personal-request guard delegates this before the supervisor]"
        for outcome in OUTCOMES[1:]:
            if outcome in outcomes.values():
                listed[outcome].append(label)
        if failed:
            failures.append(f'{case["id"]} -> {", ".join(sorted(set(failed)))} x{len(failed)} (leave in a session)')
        if len(got) > 1:
            unstable.append(f'{case["id"]} -> {said}')
    correct = counts["ok"]
    latency = f"latency median {median(seconds):.3f}s worst {max(seconds):.3f}s" if seconds else "no calls"
    print(f"\naccuracy {correct}/{runs} ({correct / runs:.1%})  with tolerated delegations "
          f"{correct + counts['tolerated']}/{runs} ({(correct + counts['tolerated']) / runs:.1%})  {latency}")
    for title, rows_ in [("needed the backend but not delegated, DANGEROUS", listed["dangerous"]),
                         ("delegated though the voice could handle it, wasteful and wrong", listed["wasteful"]),
                         ("delegated though the voice could handle it, wasteful but tolerated", listed["tolerated"]),
                         ("other wrong decisions", listed["other"] + listed["failure"]),
                         ("decider failures", failures)] + ([("decisions that changed between repeats", unstable)] if unstable else []):
        print(f"{title} ({len(rows_)})")
        for row in rows_:
            print(" ", row)
    print(f"\n{'category':<10} {'cases':>5} {'runs':>5} {'ok':>5} {'tolerated':>9} {'DANGEROUS':>9} {'wasteful':>8} {'other':>5} {'failed':>6}")
    for category, c in list(table.items()) + [("total", sum(table.values(), Counter()))]:
        if c["cases"]:
            total = sum(c[o] for o in OUTCOMES)
            print(f"{category:<10} {c['cases']:>5} {total:>5} {c['ok']:>5} {c['tolerated']:>9} {c['dangerous']:>9} "
                  f"{c['wasteful']:>8} {c['other'] + c['failure']:>5} {c['failed']:>6}")
    return counts["dangerous"]


async def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm-url", "--base-url", dest="llm_url", help="OpenAI-compatible base URL including /v1")
    parser.add_argument("--model")
    parser.add_argument("--llm-key-env", metavar="NAME", help="read the LLM API key from NAME (default: no key)")
    parser.add_argument("--extra", default="{}", help='request fields as JSON, e.g. \'{"reasoning_effort": "low"}\'')
    parser.add_argument("--from-config", type=Path,
                        help="take base URL, model and key from a service config's assist.llm, and the supervisor's "
                             "request options from its assist.supervisor")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("supervisor_cases.json"))
    parser.add_argument("--repeats", type=int, default=1, help="ask each case this many times (default 1)")
    parser.add_argument("--prompt", type=Path, help="system prompt to evaluate (default: the library's own)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these case ids or categories")
    args = parser.parse_args(argv)
    profiles, cases = load(args.cases)
    if args.only:
        cases = [case for case in cases if case["id"] in args.only or case["category"] in args.only]
    if not cases:
        parser.error("empty case set")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    config = json.loads(args.from_config.read_text())["assist"] if args.from_config else {}
    given = config.get("llm") or {}
    base_url, model = args.llm_url or given.get("base_url"), args.model or given.get("model")
    if not base_url or not model:
        parser.error("--llm-url and --model (or --from-config) are required")
    credentials = given if args.llm_url is None else {}
    extra = json.loads(args.extra)
    options = config.get("supervisor") or None  # What a hosted session passes to consult.
    llm = OpenAICompatibleDecider(base_url, model, api_key=credentials.get("api_key"),
                                  api_key_env=args.llm_key_env or credentials.get("api_key_env"),
                                  extra={**(given.get("extra") or {}), **extra})
    prompt = args.prompt.read_text() if args.prompt else None
    text = supervisor.SUPERVISOR if prompt is None else prompt
    same = "" if prompt is None or prompt != supervisor.SUPERVISOR else ", identical to the library's"
    print(f"{model}  extra={json.dumps(extra)}  options={json.dumps(options)}")
    print(f"prompt: {args.prompt or str(LIBRARY_PROMPT.relative_to(ROOT)) + ' (the library default)'}  "
          f"{len(text)} characters, sha1 {hashlib.sha1(text.encode()).hexdigest()[:10]}{same}")
    print(f"{len(cases)} cases x {args.repeats}")
    rows = await evaluate(llm, profiles, cases, options, args.repeats, prompt)
    return 1 if report(rows, profiles) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
