#!/usr/bin/env python3
"""Score a suite run (or any recorded session) against its cases.

  score.py --cases suite/cases --run <run dir> [--baseline suite/baseline.json] [--set-baseline]

Per case, from the trace (events.jsonl + output.wav) and the case's utterances:

  answered        of the utterances that expect a reply, how many got one: a
                  reply or backend request starting no more than 6 s after
                  the utterance ended (and not before it ended)
  delay           seconds from the end of the utterance to the first SOUND of
                  the reply (median and worst over answered utterances)
  spoke over      replies that started while the listener was still talking
  clipped         replies whose audio stops abruptly (energy in the last 30 ms)
  words lost      replies whose final word is missing from a speech-to-text of
                  that reply's audio (needs output.words.json next to output.wav)
  babble          replies with two or more extra words heard after their text
  gaps            silent gaps between consecutive pieces of one reply, as the
                  page would have played them
  cut off         replies stopped by the "talked over" rule or by the model
  repeats         the same reply given twice within 15 s
  handed over     utterances that should go to the backend (per the supervisor's
                  recorded decision) and did, within 10 s
  kept talking    seconds the model went on speaking while the listener was
                  clearly talking over it (not counting the first second)
  compute         worst seconds of compute for one second of audio
  memory          most tokens held

Lower is better for everything except answered.
"""
import argparse
import difflib
import json
import re
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

ANSWER_WITHIN = 6.0
LEAD = 0.2              # the page starts a reply this long after its first piece arrives (web/app.js)
DIGITS = "zero one two three four five six seven eight nine".split()
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())


def load(run: Path):
    events = [json.loads(line) for line in (run / "events.jsonl").open() if line.strip()]
    wav, rate = sf.read(str(run / "output.wav"), dtype="float32") if (run / "output.wav").exists() and (run / "output.wav").stat().st_size > 100 else (np.zeros(0, dtype=np.float32), 24000)
    return events, wav


def score_case(case: dict, run: Path) -> dict:
    events, wav = load(run)
    units = [e for e in events if e.get("type") == "unit"]
    when = {u["n"]: u["n"] + u["compute"]["total"] for u in units}          # when a unit's results went out, on the input's clock
    # replies: runs of speaking units; pieces of audio attached in order
    replies, cur, position, last_n = [], None, 0, 0
    responses = []                                                           # (time, kind, reply or None)
    for e in events:
        kind = e.get("type")
        if kind == "unit":
            last_n = e["n"]
            if e["action"] == "speak" and (e["text"] or e["speech_tokens"]):
                if cur is None:
                    cur = dict(start_n=e["n"], text="", pieces=[], cut=False, over=bool(e["user_speaking"]))
                    replies.append(cur)
                    responses.append((when[e["n"]], "reply", cur))
                cur["text"] += e["text"]
                if e["end_of_turn"]:
                    cur["end_n"] = e["n"]
                    cur = None
        elif kind == "audio" and e.get("dir", "out") == "out":
            n = int(round(e["seconds"] * 24000))
            piece = dict(at=when.get(last_n, last_n), a=position, n=n)
            position += n
            target = cur or (replies[-1] if replies else None)
            if target is not None:
                target["pieces"].append(piece)
        elif kind == "interrupt":
            if replies:
                replies[-1]["cut"] = True
            cur = None
        elif kind == "request":
            responses.append((when.get(last_n, last_n), "request", None))
    # sound onset, endings, gaps
    for r in replies:
        r["onset"] = None
        gaps, end = [], 0.0
        for p in r["pieces"]:
            seg = wav[p["a"] : p["a"] + p["n"]]
            loud = np.flatnonzero(np.abs(seg) > 0.003)
            start = max(end, p["at"] + (LEAD if not end or p["at"] - end > 0.5 else 0.0))
            if r["onset"] is None and len(loud):
                r["onset"] = start + loud[0] / 24000
            if end and start - end > 0.02:
                gaps.append(round(start - end, 3))
            end = start + p["n"] / 24000
        r["gaps"] = gaps
        r["clipped"] = False
        # a reply still being spoken when the recording stops is not a clipped reply
        r["open"] = "end_n" not in r or r["end_n"] >= len(units) - 2 or (r["pieces"] and r["pieces"][-1]["at"] >= len(units) - 1.5)
        if r["pieces"] and not r["cut"] and not r["open"]:
            last = r["pieces"][-1]
            tail = wav[last["a"] + last["n"] - 720 : last["a"] + last["n"]]
            r["clipped"] = bool(len(tail)) and float(np.sqrt(np.mean(tail**2))) > 0.01
    # which utterances were answered
    expecting = [u for u in case["utterances"] if u.get("expect") == "reply"]
    used, answered, delays, missed = set(), 0, [], []
    for u in expecting:
        hit = next((i for i, (t, kind, r) in enumerate(responses) if i not in used and u["end"] - 0.6 <= t <= u["end"] + ANSWER_WITHIN), None)
        if hit is None:
            missed.append(dict(at=u["start"], text=u["text"]))
            continue
        used.add(hit)
        answered += 1
        t, kind, r = responses[hit]
        delays.append(round(((r["onset"] if r and r["onset"] else t)) - u["end"], 2))
    # handed to the backend where the supervisor (or the case) says it should be
    to_delegate = [u for u in case["utterances"] if u.get("expect") == "delegate"]
    request_times = [t for t, kind, _ in responses if kind == "request"]
    taken, delegated = set(), 0
    for u in to_delegate:
        hit = next((i for i, t in enumerate(request_times) if i not in taken and u["end"] - 0.6 <= t <= u["end"] + 10.0), None)
        if hit is not None:
            taken.add(hit)
            delegated += 1
    # seconds in which the model went on speaking although the listener was clearly talking (after the first such second)
    over, streak = 0, 0
    for u in units:
        g = u.get("gate") or {}
        clear = u["user_speaking"] and g.get("rms", 0) >= 0.02 and g.get("plain_probability", 1.0) >= 0.9
        streak = streak + 1 if (clear and u["action"] == "speak" and (u["text"] or u["speech_tokens"])) else 0
        over += streak >= 2
    forbidden = [u for u in case["utterances"] if u.get("expect") == "none"]
    wrongly = sum(1 for u in forbidden if any(u["end"] - 0.6 <= t <= u["end"] + ANSWER_WITHIN for t, _, _ in responses))
    # speech-to-text of what was played, reply by reply (each reply's place in output.wav is known):
    # is its last word there, and how many words were heard after the reply's text was over?
    lost = stray = None
    words_file = run / "output.words.json"
    if words_file.exists():
        heard = [(w["start"], w["end"], norm(w["word"])) for s in json.loads(words_file.read_text())["segments"] for w in s["words"] if norm(w["word"])]
        same = lambda a, b: a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.7
        lost, stray = dict(count=0, replies=[]), dict(count=0, replies=[])
        for r in replies:
            want = [norm(w) for w in r["text"].split() if norm(w)]
            if r["cut"] or r["open"] or not want or not r["pieces"]:
                continue
            a, b = r["pieces"][0]["a"] / 24000, (r["pieces"][-1]["a"] + r["pieces"][-1]["n"]) / 24000
            inside = [w for (s0, e0, w) in heard if s0 >= a - 0.25 and s0 < b - 0.05]
            # anchor: the last plain word of the text (numbers, units and names with symbols are written and said differently)
            raw = [w.strip(".,!?;:'\"()") for w in r["text"].split()]
            plain = [k for k, w in enumerate(raw) if w.isalpha() and len(w) >= 3]
            if not plain:
                continue
            last, trailing = norm(raw[plain[-1]]), len(raw) - 1 - plain[-1]
            # A standalone final digit is itself checkable. Whisper can hear
            # "train nine" for "PLATFORM 9": the noun differs but the ending
            # survived. Match exactly (fuzzy "nine" also matches "mine").
            # Keep the existing allowance for complex numbers and prices.
            if trailing == 1 and re.fullmatch("[0-9]", raw[-1]):
                digit = raw[-1]
                after = max((k for k, w in enumerate(inside) if w == last), default=-1)
                where = max((k for k, w in enumerate(inside) if k > after and w in (digit, DIGITS[int(digit)])), default=None)
                trailing = 0
            else:
                where = max((k for k, w in enumerate(inside) if same(w, last)), default=None)
            if where is None:
                lost["count"] += 1
                lost["replies"].append(r["text"].strip()[-40:])
            elif len(inside) - 1 - where >= 2 + 4 * trailing:  # clearly more heard after the last word than the text accounts for
                stray["count"] += 1
                stray["replies"].append(r["text"].strip()[-30:] + " + " + " ".join(inside[where + 1:])[:40])
    # the same reply given again within 15 s (the model answering its own echo looks like this)
    repeats = sum(1 for a, b in zip(replies, replies[1:]) if norm(a["text"]) and norm(a["text"]) == norm(b["text"]) and when[b["start_n"]] - when[a["start_n"]] <= 15)
    compute = sorted(u["compute"]["total"] for u in units)
    silent = 0.0
    if expecting:                                   # longest stretch in which the listener spoke and nothing came back
        times = sorted(t for t, _, _ in responses)
        for u in expecting:
            nxt = next((t for t in times if t >= u["end"] - 0.6), case["seconds"])
            silent = max(silent, nxt - u["end"])
    return dict(
        seconds=len(units), camera=bool(case.get("camera")), expected=len(expecting), answered=answered, missed=missed,
        delay=dict(median=round(statistics.median(delays), 2), worst=max(delays)) if delays else None,
        longest_unanswered_wait=round(silent, 1), replied_when_it_should_not=wrongly, to_delegate=len(to_delegate), delegated=delegated, talked_over_seconds=over,
        replies=len(replies), requests=sum(1 for _, k, _ in responses if k == "request"),
        spoke_over=sum(1 for r in replies if r["over"] and any(u["start"] < when[r["start_n"]] - 0.3 < u["end"] - 0.8 for u in case["utterances"])),
        clipped=sum(r["clipped"] for r in replies), clipped_replies=[r["text"].strip()[-40:] for r in replies if r["clipped"]],
        words_lost=lost, stray_words=stray, gaps=dict(count=sum(len(r["gaps"]) for r in replies), worst=max((g for r in replies for g in r["gaps"]), default=0.0)),
        cut_off=sum(r["cut"] for r in replies), repeats=repeats,
        compute=dict(median=round(compute[len(compute) // 2], 3), worst=round(compute[-1], 3)) if compute else None,
        memory_tokens=max((u["context_tokens"] for u in units), default=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--set-baseline", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    report = dict(run=str(run), info=json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}, cases={})
    for case_dir in sorted(Path(args.cases).iterdir()):
        if (case_dir / "case.json").exists() and (run / case_dir.name / "events.jsonl").exists():
            report["cases"][case_dir.name] = score_case(json.loads((case_dir / "case.json").read_text()), run / case_dir.name)
    c = report["cases"].values()
    report["total"] = dict(expected=sum(x["expected"] for x in c), answered=sum(x["answered"] for x in c), clipped=sum(x["clipped"] for x in c),
                           words_lost=sum((x["words_lost"] or {}).get("count", 0) for x in c), stray=sum((x.get("stray_words") or {}).get("count", 0) for x in c), gaps=sum(x["gaps"]["count"] for x in c),
                           spoke_over=sum(x["spoke_over"] for x in c), cut_off=sum(x["cut_off"] for x in c), repeats=sum(x.get("repeats", 0) for x in c), to_delegate=sum(x.get("to_delegate", 0) for x in c), delegated=sum(x.get("delegated", 0) for x in c),
                           talked_over_seconds=sum(x.get("talked_over_seconds", 0) for x in c), unwanted=sum(x["replied_when_it_should_not"] for x in c),
                           worst_compute=max((x["compute"]["worst"] for x in c if x["compute"]), default=0),
                           worst_delay=max((x["delay"]["worst"] for x in c if x["delay"]), default=None))
    (run / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    base = json.loads(Path(args.baseline).read_text()) if args.baseline and Path(args.baseline).exists() else None

    def was(name, key, value):
        if not base or name not in base["cases"]:
            return ""
        old = base["cases"][name]
        old = old[key[0]] if len(key) == 1 else (old[key[0]] or {}).get(key[1])
        return "" if old == value or old is None else f" (was {old})"

    print(f"{'case':<26}{'answered':<16}{'delay med/worst':<19}{'clipped':<11}{'words lost':<13}{'babble':<9}{'gaps':<9}{'over':<7}{'cut':<6}{'worst s':<10}{'memory':<8}{'unwanted':<10}{'repeats':<9}{'handed over':<13}{'kept talking (s)'}")
    for name, x in report["cases"].items():
        d = f"{x['delay']['median']}/{x['delay']['worst']}" if x["delay"] else "-"
        lost = "-" if x["words_lost"] is None else str(x["words_lost"]["count"])
        print(f"{name:<26}{str(x['answered']) + '/' + str(x['expected']) + was(name, ('answered',), x['answered']):<16}{d:<19}"
              f"{str(x['clipped']) + was(name, ('clipped',), x['clipped']):<11}{lost:<13}{(x['stray_words'] or {}).get('count', '-'):<9}{x['gaps']['count']:<9}{x['spoke_over']:<7}{x['cut_off']:<6}{x['compute']['worst']:<10}{x['memory_tokens']:<8}{x['replied_when_it_should_not']}/{sum(1 for u in json.loads((Path(args.cases) / name / 'case.json').read_text())['utterances'] if u.get('expect') == 'none'):<7}   {x.get('repeats', 0):<8} {str(x.get('delegated', 0)) + '/' + str(x.get('to_delegate', 0)):<12} {x.get('talked_over_seconds', 0)}")
    t = report["total"]
    print(f"{'TOTAL':<26}{str(t['answered']) + '/' + str(t['expected']):<16}{'worst ' + str(t['worst_delay']):<19}{t['clipped']:<11}{t['words_lost']:<13}{t['stray']:<9}{t['gaps']:<9}{t['spoke_over']:<7}{t['cut_off']:<6}{t['worst_compute']:<10}")
    print(f"  handed over {t['delegated']}/{t['to_delegate']} · unwanted replies {t['unwanted']} · kept talking over the listener {t['talked_over_seconds']} s · repeats {t['repeats']}")
    for name, x in report["cases"].items():
        for m in x["missed"]:
            print(f"  not answered  [{name} @{m['at']:.0f}s] {m['text'][:90]}")
        for text in x["clipped_replies"]:
            print(f"  clipped       [{name}] …{text}")
        for text in (x["words_lost"] or {}).get("replies", []):
            print(f"  ending lost   [{name}] …{text}")
        for text in (x.get("stray_words") or {}).get("replies", []):
            print(f"  babble after  [{name}] …{text}")
    if args.set_baseline and args.baseline:
        Path(args.baseline).write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print("baseline saved to", args.baseline)


if __name__ == "__main__":
    main()
