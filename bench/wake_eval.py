#!/usr/bin/env python3
"""How well does "speak when addressed" hear its name? Plays labelled scenes
through a running service (/ws, held to listening) and scores what its own
speech-to-text heard against the labels, with both name rules.

  python bench/wake_eval.py --url ws://127.0.0.1:18080/ws --media <dir with labels.tsv> --names Robin [--json out.json]

labels.tsv: scene_file, event_id, label (address | mention | near), start_s, end_s, ...
An address event is caught when an utterance overlapping it counts as an
address; a mention or near-miss is a false wake when one does. Utterances that
count as an address but overlap no event are reported as stray wakes.
"""
import argparse
import asyncio
import csv
import difflib
import re
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402
from sage_assist.wake import addressed  # noqa: E402


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


async def transcribe_scene(url: str, path: Path, names, speed: float) -> list[dict]:
    a, r = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if r != 16000:
        a = np.interp(np.arange(0, len(a), r / 16000), np.arange(len(a)), a).astype(np.float32)
    a = np.concatenate([a, np.zeros(16000 * 4 - len(a) % 16000, np.float32)])
    heard = []
    async with DuplexClient(url, options=dict(speak="never", names=list(names), supervisor=False)) as call:
        start = time.monotonic()
        for k in range(len(a) // 16000):
            await asyncio.sleep(max(0.0, start + k / speed - time.monotonic()))
            await call.send_audio(a[k * 16000:(k + 1) * 16000])
            heard += [e for e in call.poll() if e["type"] == "heard"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            heard += [e for e in call.poll() if e["type"] == "heard"]
    return heard


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--speed", type=float, default=2.0, help="seconds of audio sent per second")
    ap.add_argument("--json")
    ap.add_argument("--transcripts", help="score the utterances saved in an earlier --json report instead of playing the scenes")
    args = ap.parse_args()
    media = Path(args.media)
    rows = list(csv.DictReader(open(media / "labels.tsv"), delimiter="\t"))
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene_file"]].append(row)
    report = dict(names=args.names, scenes={}, results={})
    tally = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))     # rule -> set -> label -> count
    detail = []
    for scene, events in sorted(by_scene.items()):
        heard = (json.loads(Path(args.transcripts).read_text())["scenes"][scene] if args.transcripts
                 else await transcribe_scene(args.url, media / scene, args.names, args.speed))
        group = "noisy" if "noisy" in scene else "clean"
        report["scenes"][scene] = [dict(n=h["n"], to=h["to"], text=h["text"]) for h in heard]
        # The service decides per utterance, but one utterance can hold several people's
        # sentences (no pause between speakers): score each labelled line against the
        # transcribed sentence that matches it best (among utterances overlapping it in time).
        sentences = []                                   # (start, end, sentence)
        for h in heard:
            vocative = ""
            for sentence in re.split(r"(?<=[.!?])\s+", h["text"]):
                sentence = sentence.strip()
                if not sentence:
                    continue
                # A name said on its own ("Robin. Start a timer...", as Deepgram writes "Robin, ...")
                # belongs to the sentence after it, as it does when the service reads the whole utterance.
                if addressed(sentence, args.names, "mention") and len(sentence.split()) <= 3:
                    vocative = sentence + " "
                    continue
                sentences.append(((h["n"] - 1) - 1.0, h["to"] + 1.0, vocative + sentence))
                vocative = ""
            if vocative:
                sentences.append(((h["n"] - 1) - 1.0, h["to"] + 1.0, vocative.strip()))
        claimed = {}
        for e in events:
            s, f = float(e["start_s"]), float(e["end_s"])
            near = [(difflib.SequenceMatcher(None, _plain(e["text"]), _plain(t)).ratio(), i) for i, (a, b, t) in enumerate(sentences) if a < f and b > s]
            best = max(near, default=(0.0, None))
            claimed[e["event_id"]] = sentences[best[1]][2] if best[0] >= 0.5 else None
        for rule in ("address", "mention"):
            matched = set()
            for e in events:
                said = claimed[e["event_id"]]
                woke = bool(said) and addressed(said, args.names, rule)
                if said:
                    matched.add(said)
                tally[rule][group][e["label"] + " events"] += 1
                tally[rule][group][e["label"] + " woke"] += woke
                tally[rule][group][e["label"] + " not transcribed"] += said is None
                if rule == "address" and ((e["label"] == "address") != woke):
                    detail.append(f"{'MISSED' if e['label'] == 'address' else 'FALSE '} {group} {e['event_id']} {e['label']}: said {e['text']!r} — heard {said!r}")
            tally[rule][group]["stray wakes"] += sum(1 for a, b, t in sentences if t not in matched and addressed(t, args.names, rule))
        print(f"{scene}: {len(heard)} utterances heard", flush=True)
    for rule in ("address", "mention"):
        for group in ("clean", "noisy"):
            t = tally[rule][group]
            if not t:
                continue
            line = (f"rule {rule:8s} {group:5s}: address caught {t['address woke']}/{t['address events']}, "
                    f"false wakes on mentions {t['mention woke']}/{t['mention events']}, near-misses {t['near woke']}/{t['near events']}, stray {t['stray wakes']} "
                    f"(lines not found in the transcript: {t['address not transcribed'] + t['mention not transcribed'] + t['near not transcribed']})")
            print(line)
            report["results"][f"{rule}/{group}"] = dict(t)
    print("\n".join(detail))
    report["detail"] = detail
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
