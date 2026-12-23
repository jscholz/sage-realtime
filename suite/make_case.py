#!/usr/bin/env python3
"""Turn a conversation into a test case.

  make_case.py --session <recorded session folder> --name <case> [--flag "what went wrong"] ...
  make_case.py --scenario <scripted scenario.json> --name <case>

A case is a folder under suite/cases/:
    case.json    what is expected (see below) — EDIT THIS to say what should happen
    input.wav    the listener's side, 16 kHz
    frames/      camera frames, NNNNNN.jpg = shown with that second (optional)
    input.words.json   speech-to-text of input.wav (run tools/ears/transcribe.py first)

case.json: name, source, camera, seconds, flagged (notes), backend (how requests
are answered during a replay), and `utterances` — each thing the listener said,
with start/end in seconds, the words, and `expect`:
    "reply"  the model must start answering (or ask the backend) soon after
    "none"   the model must NOT speak in response
    "any"    not judged
Recorded sessions get "reply" for anything containing a question mark.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

CASES = Path(__file__).parent / "cases"


def utterances_from_words(words_file: Path, gap: float = 0.8) -> list[dict]:
    words = [w for s in json.loads(words_file.read_text())["segments"] for w in s["words"]]
    out, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] >= gap:
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    result = []
    for group in out:
        text = " ".join(w["word"] for w in group)
        # a sentence ending inside a long group still marks a separate question: split on ? followed by a pause >= 0.35 s
        start = 0
        for i, w in enumerate(group):
            last = i == len(group) - 1
            if last or (w["word"].endswith("?") and group[i + 1]["start"] - w["end"] >= 0.35):
                part = group[start : i + 1]
                t = " ".join(x["word"] for x in part)
                result.append(dict(start=part[0]["start"], end=part[-1]["end"], text=t, expect="reply" if "?" in t else "any"))
                start = i + 1
    return result


def from_session(folder: Path, name: str, flags: list[str]) -> None:
    case = CASES / name
    case.mkdir(parents=True, exist_ok=False)
    shutil.copy(folder / "input.wav", case / "input.wav")
    if (folder / "frames").is_dir():
        shutil.copytree(folder / "frames", case / "frames")
    meta = json.loads((folder / "meta.json").read_text())
    events = [json.loads(line) for line in (folder / "events.jsonl").open() if line.strip()]
    answers = [dict(content=e["content"], seconds=e["seconds"]) for e in events
               if e.get("type") == "answer" and e.get("dir") in ("out", "assist")
               and e.get("status") == "ok" and not e.get("check")]
    words = folder / "input.words.json"
    if not words.exists():
        raise SystemExit(f"run tools/ears/transcribe.py on {folder}/input.wav first")
    shutil.copy(words, case / "input.words.json")
    seconds = int(sf.info(str(case / "input.wav")).duration)
    (case / "case.json").write_text(json.dumps(dict(
        name=name, source=dict(kind="recorded", session=folder.name, started_at=meta.get("started_at"), frames_kept=(folder / "frames").is_dir()),
        camera=bool(meta.get("camera")) and (folder / "frames").is_dir(), seconds=seconds, flagged=flags,
        backend=dict(mode="recorded", answers=answers, fallback=dict(content="I don't have access to that information.", seconds=1.2)),
        utterances=utterances_from_words(words)), indent=1, ensure_ascii=False))
    print("wrote", case)


def from_scenario(path: Path, name: str, flags: list[str]) -> None:
    scenario = json.loads(path.read_text())
    case = CASES / name
    case.mkdir(parents=True, exist_ok=False)
    total = int(scenario["duration"] * 16000)
    audio = (np.random.default_rng(7).standard_normal(total) * scenario.get("noise_rms", 0.0005)).astype(np.float32)
    utterances = []
    for ev in scenario["events"]:
        wav, _ = sf.read(str(path.parent / ev["wav"]), dtype="float32")
        start = int(ev["t"] * 16000)
        audio[start : start + len(wav)] += wav[: total - start]
        label = ev.get("label", "")
        utterances.append(dict(start=float(ev["t"]), end=round(ev["t"] + len(wav) / 16000, 2), text=f"({label})", expect=ev.get("expect_reply", "any" if "barge" in label else "reply")))
    sf.write(str(case / "input.wav"), np.clip(audio, -1, 1), 16000, subtype="FLOAT")
    frames = scenario.get("frames") or []
    if frames:
        (case / "frames").mkdir()
        for second in range(1, int(scenario["duration"]) + 1):
            current = [f for f in frames if f["t"] <= second - 1]
            if current:
                shutil.copy(path.parent / current[-1]["jpg"], case / "frames" / f"{second:06d}.jpg")
    (case / "case.json").write_text(json.dumps(dict(
        name=name, source=dict(kind="scripted", scenario=path.name, about=scenario.get("about", "")), camera=bool(frames), seconds=int(scenario["duration"]),
        flagged=flags, backend=dict(mode="rules"), utterances=utterances), indent=1, ensure_ascii=False))
    print("wrote", case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--scenario")
    ap.add_argument("--name", required=True)
    ap.add_argument("--flag", action="append", default=[])
    args = ap.parse_args()
    if args.session:
        from_session(Path(args.session), args.name, args.flag)
    elif args.scenario:
        from_scenario(Path(args.scenario), args.name, args.flag)
    else:
        raise SystemExit("give --session or --scenario")


if __name__ == "__main__":
    main()
