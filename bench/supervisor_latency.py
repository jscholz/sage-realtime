#!/usr/bin/env python3
"""How fast (and what) does a supervisor endpoint decide? Times the
supervisor's call on typical utterances, with the reference assist's prompt.

  python bench/supervisor_latency.py --from-config <service config> [--extra '{"reasoning_effort": "none"}'] [--repeat 2]

Uses the config's assist.llm and assist.supervisor. Prints each decision and
the median / worst time.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_assist import OpenAICompatibleDecider  # noqa: E402
from sage_assist.supervisor import consult  # noqa: E402

UTTERANCES = [
    ([], "Hey, are you there?"),
    (["You: Hey, are you there?", "Model: Yes, I'm here."], "What's the capital of Australia?"),
    ([], "Can you write me a short poem about the sea?"),
    ([], "Hang on a second, I need to take this call."),
    ([], "What's the weather going to be like in London tomorrow?"),
    (["You: What is 17 times 23?", "Model: 419."], "Are you sure about that?"),
    ([], "Okay, thanks, that's enough."),
    ([], "How many legs does a spider have?"),
    ([], "Ask the agent to book me a table for two at eight."),
    ([], "I'm just testing the microphone, one two three."),
]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-config", type=Path, required=True)
    ap.add_argument("--extra", default=None, help="request fields as JSON (default: the config's)")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    cfg = json.loads(args.from_config.read_text())
    assist = cfg["assist"]
    extra = json.loads(args.extra) if args.extra is not None else assist.get("supervisor")
    llm = OpenAICompatibleDecider(**assist["llm"])
    times = []
    for _ in range(args.repeat):
        for conversation, latest in UTTERANCES:
            context = dict(camera=False, quiet=False, conversation=conversation, latest=latest)
            start = time.monotonic()
            decision = await consult(llm, context, extra, strict=True)
            times.append(time.monotonic() - start)
            query = f" -> {decision.query!r}" if decision.query else ""
            print(f"{times[-1]:5.2f} s  {decision.decision:8s} {latest!r}{query}", flush=True)
    print(f"extra={json.dumps(extra)}: median {statistics.median(times):.2f} s, worst {max(times):.2f} s over {len(times)} calls")


if __name__ == "__main__":
    asyncio.run(main())
