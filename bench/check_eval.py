#!/usr/bin/env python3
"""Compare answer checks, one request at a time.

  python bench/check_eval.py --base-url http://localhost:8000/v1 --model NAME
  Repeat with --no-thinking to disable thinking on endpoints that support it.

Score the decision to confirm or correct, not the factual quality of the correction.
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
from sage_assist import OpenAICompatibleDecider, Request  # noqa: E402
from sage_assist.agent import answer  # noqa: E402
from sage_assist.supervisor import CHECK, check_verdict  # noqa: E402


PROMPTS = {
    "current": (
        '{q}\n\nThe voice model has already answered the person: "{a}"\n'
        "If that answer is correct and good enough as a spoken reply, reply with exactly the word CONFIRMED. "
        'Otherwise reply only with the correction, in one or two short sentences to be spoken, starting with words like "Actually," or "Not quite,".'
    ),
    "answer_first": (
        '{q}\n\nThe voice model has already answered the person: "{a}"\n'
        "Write two lines in the content field. On the first line, independently answer the question in a few words. "
        "On the last line, write exactly CONFIRMED if the voice answer agrees in meaning. "
        "Reasonable rounding and loose wording are fine. If anything is wrong, even an extra detail, "
        'write only a short spoken correction on the last line, starting with "Actually," or "Not quite,".'
    ),
}


async def evaluate(backend, variant, cases):
    wrong_confirm, wrong_correct, errors, seconds = [], [], [], []
    for i, case in enumerate(cases, 1):
        text = PROMPTS[variant].format(q=case["q"], a=case["a"])
        start = time.monotonic()
        try:
            content = await answer(backend, Request(f"check_{i}", text, None), CHECK)
        except Exception as error:
            errors.append(f"{i} -> {error}")
            continue
        finally:
            seconds.append(time.monotonic() - start)
        label = f'{i} [{case["kind"]}] {case["q"]} / {case["a"]}'
        confirmed, correction = check_verdict(content)
        if not (confirmed or correction):
            errors.append(f'{label} -> empty verdict')
        elif confirmed != case["right"]:
            misses = wrong_confirm if confirmed else wrong_correct
            misses.append(f"{label} -> {content!r}")

    # Errors count against accuracy but aren't decisions. Latency includes all attempts.
    total = len(cases)
    correct = total - len(wrong_confirm) - len(wrong_correct) - len(errors)
    print(f"\n{variant}  accuracy {correct}/{total} ({correct / total:.1%})  "
          f"latency median {median(seconds):.3f}s worst {max(seconds):.3f}s")
    for title, rows in [("wrongly confirmed", wrong_confirm), ("wrongly corrected", wrong_correct), ("errors", errors)]:
        print(f"{title} ({len(rows)})")
        for row in rows:
            print(" ", row)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--extra", default="{}", help='request fields as JSON, e.g. \'{"reasoning_effort": "none"}\'')
    parser.add_argument("--from-config", type=Path, help="take base URL, model and key from a service config's assist.llm (keeps a token off the command line)")
    parser.add_argument("--variants", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("check_cases.json"))
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases:
        parser.error("empty case set")
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    extra.update(json.loads(args.extra))
    given = json.loads(args.from_config.read_text())["assist"]["llm"] if args.from_config else {}
    base_url, model = args.base_url or given.get("base_url"), args.model or given.get("model")
    if not base_url or not model:
        parser.error("--base-url and --model (or --from-config) are required")
    credentials = given if args.base_url is None else {}
    backend = OpenAICompatibleDecider(base_url, model, api_key=credentials.get("api_key"),
                                      api_key_env=credentials.get("api_key_env"),
                                      extra={**(given.get("extra") or {}), **extra})
    print(f"{model}  thinking={'off' if args.no_thinking else 'endpoint default'}  extra={json.dumps(extra)}")
    for variant in args.variants:
        await evaluate(backend, variant, cases)


if __name__ == "__main__":
    asyncio.run(main())
