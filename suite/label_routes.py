#!/usr/bin/env python3
"""Ask the supervisor (the second model, with sage_assist/prompts/supervisor.txt)
what it would decide after each utterance of each recorded case, and store the
decision in case.json (`route`). Replays then apply exactly these decisions, so
a suite run stays repeatable while reflecting the real supervisor.

Also sets expectations from them: "delegate" where it would hand over, "none"
for utterances made while quiet mode is on.
  label_routes.py [--base-url http://127.0.0.1:8000/v1] [--model qwen4-35b-a3b] [case ...]
"""
import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_assist import OpenAICompatibleDecider  # noqa: E402
from sage_assist.supervisor import consult  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args()
    llm = OpenAICompatibleDecider(args.base_url, args.model)
    for case_dir in sorted((ROOT / "suite/cases").iterdir()):
        path = case_dir / "case.json"
        if not path.exists() or (args.cases and case_dir.name not in args.cases):
            continue
        case = json.loads(path.read_text())
        if case["source"]["kind"] != "recorded":
            continue
        lines, quiet, counts = [], False, {}
        for u in case["utterances"]:
            context = dict(camera=bool(case.get("camera")), quiet=quiet, conversation=lines, latest=u["text"])
            decision = asdict(await consult(llm, context, strict=True))
            u["route"] = decision
            kind = decision["decision"]
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "delegate":
                u["expect"], quiet = "delegate", False
            elif kind == "quiet":
                u["expect"], quiet = "none", True
            elif kind == "resume":
                u["expect"], quiet = "reply", False
            elif quiet:
                u["expect"] = "none"
            lines.append(f"You: {u['text']}")
            if kind == "delegate":
                lines.append(f"[asked backend: {decision['query']}]")
        path.write_text(json.dumps(case, indent=1, ensure_ascii=False))
        print(case_dir.name, counts)


if __name__ == "__main__":
    asyncio.run(main())
