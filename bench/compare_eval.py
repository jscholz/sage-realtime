#!/usr/bin/env python3
"""Evaluate the comparison that decides whether a backend answer is still spoken after the voice's own reply.

  python bench/compare_eval.py --llm-url http://localhost:8000/v1 --model NAME [--llm-key-env NAME]

It calls the function the library calls (sage_assist.supervisor.adds_to_reply), local guard included,
one case at a time. A withheld answer that should have been spoken is the dangerous error, and any
such error makes the exit status nonzero. A spoken answer that was redundant is only annoying.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_assist import OpenAICompatibleDecider  # noqa: E402
from sage_assist.supervisor import adds_to_reply, substantive  # noqa: E402


class Observed:
    """Record what the decider did: the library itself turns every failure into "speak"."""

    def __init__(self, llm):
        self.llm, self.calls, self.failure, self.text, self.seconds = llm, 0, None, None, []

    async def complete(self, messages, **kwargs):
        self.calls += 1
        start = time.monotonic()
        try:
            result = await self.llm.complete(messages, **kwargs)
            self.text = result.text
            return result
        except BaseException as error:  # a timeout arrives as a cancellation
            self.failure = type(error).__name__
            raise
        finally:
            self.seconds.append(time.monotonic() - start)


async def evaluate(llm, cases, options=None):
    """Return (dangerous, annoying, failures, guarded, seconds)."""
    dangerous, annoying, failures, guarded, seconds = [], [], [], 0, []
    for i, case in enumerate(cases, 1):
        observed = Observed(llm)
        speak = await adds_to_reply(observed, case["question"], case["voice"], case["backend"], options)
        seconds.extend(observed.seconds)
        local = not observed.calls
        assert local == (not substantive(case["question"], case["voice"]))
        guarded += local
        label = f'{i} [{case["kind"]}] {case["question"]} / {case["voice"]} / {case["backend"]}'
        note = "local guard" if local else observed.failure or repr(observed.text)
        if observed.failure:
            failures.append(f"{label} -> {observed.failure} (spoken by default)")
        if speak != case["speak"]:
            (annoying if speak else dangerous).append(f"{label} -> {note}")
    return dangerous, annoying, failures, guarded, seconds


def report(cases, dangerous, annoying, failures, guarded, seconds):
    total = len(cases)
    correct = total - len(dangerous) - len(annoying)
    latency = f"latency median {median(seconds):.3f}s worst {max(seconds):.3f}s" if seconds else "no model calls"
    print(f"\naccuracy {correct}/{total} ({correct / total:.1%})  {latency}")
    print(f"decided by the local guard, without the model: {guarded}/{total}")
    for title, rows in [("withheld but should speak, DANGEROUS", dangerous), ("spoke but redundant, annoying", annoying),
                        ("decider failures", failures)]:
        print(f"{title} ({len(rows)})")
        for row in rows:
            print(" ", row)


async def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm-url", "--base-url", dest="llm_url", help="OpenAI-compatible base URL including /v1")
    parser.add_argument("--model")
    parser.add_argument("--llm-key-env", metavar="NAME", help="read the LLM API key from NAME (default: no key)")
    parser.add_argument("--extra", default="{}", help='request fields as JSON, e.g. \'{"reasoning_effort": "low"}\'')
    parser.add_argument("--from-config", type=Path, help="take base URL, model and key from a service config's assist.llm")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("compare_cases.json"))
    args = parser.parse_args(argv)
    cases = json.loads(args.cases.read_text())
    if not cases:
        parser.error("empty case set")
    given = json.loads(args.from_config.read_text())["assist"]["llm"] if args.from_config else {}
    base_url, model = args.llm_url or given.get("base_url"), args.model or given.get("model")
    if not base_url or not model:
        parser.error("--llm-url and --model (or --from-config) are required")
    credentials = given if args.llm_url is None else {}
    extra = json.loads(args.extra)
    llm = OpenAICompatibleDecider(base_url, model, api_key=credentials.get("api_key"),
                                  api_key_env=args.llm_key_env or credentials.get("api_key_env"),
                                  extra={**(given.get("extra") or {}), **extra})
    print(f"{model}  extra={json.dumps(extra)}")
    dangerous, annoying, failures, guarded, seconds = await evaluate(llm, cases)
    report(cases, dangerous, annoying, failures, guarded, seconds)
    return 1 if dangerous else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
