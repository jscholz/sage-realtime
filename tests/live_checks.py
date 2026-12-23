#!/usr/bin/env python3
"""End-to-end checks against a RUNNING service (page/server path, supervisor
included), one conversation per check.

  python tests/live_checks.py --url ws://127.0.0.1:18080/ws --cases tests/live_cases.json

A case: {"name", "wav", "expect": "request" | "answer" | "none",
         "within": seconds after the utterance ends, "mentions": [words the request should contain]}

"request": the question must be handed to the backend (a request event) within
`within` seconds — the 20 Dec bug was a spoken "I'll ask the backend…" with no
request. "answer": the model must start a reply within `within` seconds.
Each case also reports whether the model PROMISED a hand-over without making one.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402

RECORD = False
PROMISE = re.compile(r"\b(i'?ll|let me|i will)\b.{0,20}\b(ask|check|look)", re.I)


async def run_case(url: str, case: dict, base: Path) -> dict:
    audio, rate = sf.read(base / case["wav"], dtype="float32")
    assert rate == 16000
    lead, tail = 2, int(case.get("within", 10)) + 6
    total = np.concatenate([np.zeros(lead * 16000, np.float32), audio, np.zeros(tail * 16000, np.float32)])
    total = total[: len(total) // 16000 * 16000]
    spoken_end = lead + len(audio) / 16000
    said, requests, first_reply = [], [], None
    async with DuplexClient(url, record=RECORD) as call:
        start = time.monotonic()
        for k in range(len(total) // 16000):
            await asyncio.sleep(max(0.0, start + k + 1 - time.monotonic()))
            await call.send_audio(total[k * 16000 : (k + 1) * 16000])
            for e in call.poll():
                at = time.monotonic() - start
                if e["type"] == "request":
                    requests.append((round(at - spoken_end, 1), e["query"], e.get("by")))
                elif e["type"] == "unit" and e["action"] == "speak" and e["text"]:
                    said.append(e["text"])
                    if first_reply is None and at > spoken_end - 1:
                        first_reply = round(at - spoken_end, 1)
    text = "".join(said).strip()
    within = case.get("within", 10)
    if case["expect"] == "request":
        ok = any(t <= within and all(w.lower() in q.lower() for w in case.get("mentions", [])) for t, q, _ in requests)
    elif case["expect"] == "answer":
        ok = first_reply is not None and first_reply <= within
    else:
        ok = not requests and first_reply is None
    return dict(name=case["name"], ok=ok, expect=case["expect"], requests=requests, first_reply_s=first_reply,
                promised_without_request=bool(PROMISE.search(text)) and not requests, said=text[:200])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--record", action="store_true", help="ask the service to keep a log of each conversation")
    args = ap.parse_args()
    global RECORD
    RECORD = args.record
    path = Path(args.cases)
    cases = [c for c in json.loads(path.read_text()) if not args.only or c["name"] in args.only]
    results = []
    for _ in range(args.repeat):
        for case in cases:
            r = await run_case(args.url, case, path.parent)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    passed = sum(r["ok"] for r in results)
    print(f"{passed}/{len(results)} passed; promised without a request: {sum(r['promised_without_request'] for r in results)}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    asyncio.run(main())
