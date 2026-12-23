#!/usr/bin/env python3
"""Are two suite runs the same? Per case: every second's action and words,
the requests made, and the audio sample by sample.

  python suite/compare_runs.py <run A> <run B>

Timings are ignored. Note: two runs of the SAME code can differ by one unit in
the last place in a handful of audio samples (GPU convolution kernels are not
bit-reproducible run to run), so "audio ≤1 LSB in a few samples" counts as the
same.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def units(run: Path, case: str) -> list[tuple]:
    out = []
    for line in (run / case / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "unit":
            out.append((e["n"], e["action"], e["text"], e["end_of_turn"]))
        elif e.get("type") == "request":
            out.append(("request", e["query"]))
    return out


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    cases = sorted(p.name for p in a.iterdir() if (p / "events.jsonl").exists() and (b / p.name / "events.jsonl").exists())
    same_all = True
    for case in cases:
        ua, ub = units(a, case), units(b, case)
        first = next((i for i, (x, y) in enumerate(zip(ua, ub)) if x != y), None)
        words_same = ua == ub
        wa, _ = sf.read(a / case / "output.wav", dtype="int16")
        wb, _ = sf.read(b / case / "output.wav", dtype="int16")
        n = min(len(wa), len(wb))
        d = np.abs(wa[:n].astype(int) - wb[:n].astype(int))
        audio = "identical" if len(wa) == len(wb) and not d.any() else (
            f"{int((d > 0).sum())} samples differ, max {int(d.max())}" + ("" if len(wa) == len(wb) else f", lengths {len(wa)} vs {len(wb)}"))
        near = len(wa) == len(wb) and int(d.max()) <= 1 and int((d > 0).sum()) <= 20
        same = words_same and near
        same_all &= same
        where = "" if words_same else f" — first difference at event {first}: {ua[first] if first is not None and first < len(ua) else '(end)'} vs {ub[first] if first is not None and first < len(ub) else '(end)'}"
        print(f"{'SAME ' if same else 'DIFF '} {case:32s} words {'identical' if words_same else 'differ'}; audio {audio}{where}")
    print("all the same" if same_all else "differences found")
    sys.exit(0 if same_all else 1)


if __name__ == "__main__":
    main()
