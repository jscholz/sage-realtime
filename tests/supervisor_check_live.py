#!/usr/bin/env python3
"""Live check: when the voice model has already answered and the supervisor
would hand the question over, the second model CHECKS the answer instead, and
the listener does not hear the answer twice.

  python tests/supervisor_check_live.py ws://127.0.0.1:18080/ws [--fast] [question ...]

Types each question (as the page's text box does), streams silence, and prints
what the model said (with the time each reply started), the hand-over cards (check / confirmed / correction) and
whether the model spoke again after a confirmation.
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402

QUESTIONS = [a for a in sys.argv[2:] if a != "--fast"] or ["What is the capital of France?", "How many legs does a spider have?", "What year did the Berlin Wall fall?",
                             "What is the boiling point of water in Fahrenheit?"]


FAST = "--fast" in sys.argv                      # fast (no-thinking) answer checks for this conversation


async def ask(url: str, question: str) -> dict:
    said, cards = [], []
    async with DuplexClient(url, record=True, options=dict(check_thinking=not FAST)) as call:
        silence = np.zeros(16000, np.float32)
        for _ in range(2):
            await call.send_audio(silence)
            await asyncio.sleep(1)
        await call.send_text(question)
        start = time.monotonic()
        reply = ""
        while time.monotonic() - start < 25:
            await call.send_audio(silence)
            await asyncio.sleep(1)
            for e in call.poll():
                if e["type"] == "unit" and e["action"] == "speak":
                    if not reply:
                        began = round(time.monotonic() - start, 1)
                    reply += e["text"]
                    if e["end_of_turn"]:
                        said.append((began, reply.strip()))          # (when the reply STARTED, its words)
                        reply = ""
                elif e["type"] in ("request", "answer"):
                    cards.append((round(time.monotonic() - start, 1), e["type"], e.get("check", False), e.get("confirmed"), e.get("by"), e.get("query") if e["type"] == "request" else e.get("content")))
    return dict(question=question, said=said, cards=cards)


async def main():
    url = sys.argv[1]
    ok = True
    for q in QUESTIONS:
        r = await ask(url, q)
        checked = [c for c in r["cards"] if c[1] == "answer" and c[2]]
        plain = [c for c in r["cards"] if c[1] == "request" and not c[2]]
        confirmed = any(c[3] for c in checked)
        after = [s for s in r["said"] if checked and s[0] > checked[0][0]]
        # twice: spoke again after a confirmation, or answered and was then handed over anyway
        answered_first = plain and any(s[0] <= plain[0][0] for s in r["said"])
        twice = (confirmed and bool(after)) or bool(answered_first)
        ok &= not twice
        print(f"{'FAIL' if twice else 'ok  '} {q}\n     said: {r['said']}\n     cards: {r['cards']}\n     "
              f"{'checked, ' + ('confirmed' if confirmed else 'corrected') if checked else 'handed over' if plain else 'no hand-over'}"
              f"{'; ANSWER REPEATED' if twice else ''}", flush=True)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    asyncio.run(main())
