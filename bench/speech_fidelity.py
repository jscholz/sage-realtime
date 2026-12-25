"""Measure realtime speech against the server's own reply text."""
import argparse
import asyncio
import base64
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile

import httpx
import numpy as np
from websockets.exceptions import InvalidStatus

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.speech_score import transcribe
from bench.speech_pacing import fill_trace, pacing
from bench.uplink import Uplink
from sage_bench.capture import Capture
from sage_bench.runner import run
from sage_bench.speech import RATE
from sage_bench.transport import SageRealtimeTransport
from sage_bench.tts import PiperCommand

PUBLIC = Path(__file__).with_name("speech_cases.json")
QUERY = "Read the entire result aloud exactly as written. Do not summarize or add an introduction."


class ReplyCapture(Capture):
    """Retain wire PCM even when playback is cleared or the clock runs out."""
    def __init__(self):
        super().__init__()
        self.audio = []

    def receive(self, event):
        super().receive(event)
        if event["type"] == "response.output_audio.delta":
            self.audio.append(base64.b64decode(event["delta"]))

    def collect(self):
        replies = defaultdict(lambda: dict(units=[], deltas=[], chunks=[], reason=None,
                                           audio_after_text_ended=0))
        session = None
        chunks = iter(zip(self.replies, self.audio))
        for e in self.events:
            kind = e["type"]
            if kind in ("session.created", "session.updated"):
                session = e.get("session", {}).get("id") or e.get("session_id") or session
            rid = e.get("reply_id") or e.get("item_id")
            if not rid:
                continue
            if kind == "sage.unit":
                replies[rid]["units"].append(e)
                if e.get("end_of_turn"):
                    replies[rid].setdefault("closing_unit", len(replies[rid]["units"])-1)
            elif kind == "sage.reply.done":
                replies[rid]["reason"] = e["reason"]
            elif kind in ("response.output_audio_transcript.delta", "response.output_text.delta",
                          "response.audio_transcript.delta", "response.text.delta"):
                replies[rid]["deltas"].append(e)
            elif kind == "response.output_audio.delta":
                meta, data = next(chunks)
                r = replies[rid]
                # The closing unit can contain both the last text and audio.
                unit = len(r["units"])-1
                tail = unit > r.get("closing_unit", unit)
                r["audio_after_text_ended"] += int(tail)
                r["chunks"].append(dict(meta, unit=unit, tail=tail, data=data))
        return session, replies


def timeline(reply):
    pcm = bytearray()
    positions = []
    for c in reply["chunks"]:
        at = c["start_sample"] if c["start_sample"] is not None else c["at_sample"]
        origin = reply.setdefault("origin_sample", at)
        offset = max(len(pcm)//2, at-origin)
        c["offset"] = offset
        pcm.extend(bytes(offset*2-len(pcm)))
        pcm.extend(c.pop("data"))
        if c["unit"] >= 0:
            unit = reply["units"][c["unit"]]
            records = unit.get("speech") or [unit]
            if isinstance(records, dict):
                records = [records]
            for record in records:
                if isinstance(record, dict) and record.get("speech_position") is not None:
                    positions.append((offset/RATE, record["speech_position"]))
                    break
    return np.frombuffer(pcm, "<i2"), positions


async def capture(case, args, tts):
    scenario = dict(settings=dict(speak="always", input=dict(echo="cancelled")),
                    acoustics=dict(mode="none"), lines=[],
                    seconds=args.timeout or max(120, case.get("min_seconds", 0)*2+30))
    if case["kind"] == "result":
        scenario["inject"] = dict(at=0, query=QUERY, content=case["text"])
    else:
        scenario["lines"].append(dict(at=0, text=case["text"]))
    while True:
        recorder = ReplyCapture()
        try:
            await run(scenario, SageRealtimeTransport(args.url), tts=tts, voice=args.tts_voice,
                      capture=recorder, stop_after_reply=True,
                      uplink=Uplink(args.uplink, args.seed, args.uplink_always, args.room_noise))
            return recorder.collect()
        except InvalidStatus as exc:
            if exc.response.status_code != 503:
                raise
            await busy(exc.response.headers)


async def busy(headers):
    delay = headers.get("Retry-After", "")
    seconds = max(5, int(delay)) if delay.isdigit() else 10
    print(f"Server busy, retrying in {seconds}s", file=sys.stderr)
    await asyncio.sleep(seconds)


async def health(url):
    async with httpx.AsyncClient() as client:
        while True:
            response = await client.get(url)
            if response.status_code != 503:
                return response.raise_for_status().json()
            await busy(response.headers)


def evaluate(reply, case, args, model, tts):
    deltas = reply["deltas"]
    transcript = [d for d in deltas if "transcript" in d["type"]]
    text = "".join(d["delta"] for d in transcript or deltas)
    if not deltas:
        text = "".join(u.get("text") or "" for u in reply["units"])
    audio, positions = timeline(reply)
    reply.update(transcribe(audio, text, model, args.window, positions))
    reply["pcm16le"] = base64.b64encode(audio).decode()
    pacing(reply)
    reply["short"] = reply["speech_seconds"] < case.get("min_seconds", 0)
    if args.reference_tts and text.strip():
        clean = tts.synthesize(text, args.tts_voice)
        samples = (clean.clip(-1, 1)*32767).astype("<i2")
        reply["reference"] = transcribe(samples, text, model, args.window)


def checkpoint(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(f.name, path)


async def benchmark(args, model=None, tts=None):
    cases = json.loads(args.cases.read_text())
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case id")
    cases = [c for c in cases if not args.only or args.only in (c["id"], c["kind"])]
    if not cases:
        raise ValueError("No matching cases")
    for c in cases:
        if c["kind"] not in ("prompt", "result") or not c["text"].strip():
            raise ValueError(c["id"])
        if c["kind"] == "result" and len(c["text"]) > 700:
            raise ValueError("Server truncates results over 700 characters")
        if c["kind"] == "prompt" and c["min_seconds"] <= 0:
            raise ValueError("Expected positive min_seconds")
    config = dict(label=f"{args.label} [{args.uplink}]", uplink=args.uplink,
                  uplink_always=args.uplink_always, seed=args.seed, room_noise=args.room_noise,
                  trace_dir=str(args.trace_dir) if args.trace_dir else None,
                  stt_model=args.stt_model, window=args.window,
                  rate=RATE, tts_voice=args.tts_voice, reference_tts=args.reference_tts,
                  timeout=args.timeout, route="sage.inject", query=QUERY)
    data = dict(**config, runs=[])
    if args.output.exists():
        data = json.loads(args.output.read_text())
        if any(data.get(k) != v for k, v in config.items()):
            raise ValueError("Run configuration changed, use a new output")
    done = {(r["case"]["id"], r["repeat"]): r["case"] for r in data["runs"]}
    tts = tts or PiperCommand()
    for case in cases:
        for repeat in range(1, args.repeats+1):
            key = case["id"], repeat
            if key in done:
                if done[key] != case:
                    raise ValueError("Case changed, use a new output")
                continue
            if model is None:
                from faster_whisper import WhisperModel
                model = WhisperModel(args.stt_model, device="cpu", compute_type="int8",
                                     local_files_only=True)
            if args.health and "health" not in data:
                data["health"] = await health(args.health)
            print(*key, file=sys.stderr)
            session, replies = await capture(case, args, tts)
            fill_trace(args.trace_dir, session, replies)
            for reply in replies.values():
                evaluate(reply, case, args, model, tts)
            data["runs"].append(dict(case=case, repeat=repeat, session_id=session, replies=replies))
            checkpoint(args.output, data)
    return data


def groups(data):
    rows = defaultdict(list)
    for run in data["runs"]:
        for reply in run["replies"].values():
            for source, r in (("server", reply), ("reference", reply.get("reference"))):
                if r is None:
                    continue
                rows[source, "all", -1].append(r)
                kind = run["case"]["kind"]
                rows[source, kind, -1].append(r)
                for b in r["buckets"]:
                    rows[source, kind, b["start"]].append(b)
    return rows


def number(value):
    return "-" if value is None else f"{value:.1f}"


def stats(rows):
    def total(field):
        return sum(r[field] for r in rows)
    seconds = sum(r.get("speech_seconds", r["seconds"]) for r in rows)
    wer = f'{total("errors")/total("words"):.1%}' if total("words") else "-"
    slips = f'{60*total("slips")/seconds:.2f}' if seconds else "-"
    rates = [r["chars_per_second"] for r in rows if r.get("chars_per_second") is not None]
    pace = [sum(rates)/len(rates), min(rates), max(rates)] if rates else [None]*3
    zero = sum(r["zero_text_units"] for r in rows) if rates else "-"
    peak = max((r for r in rows if r.get("max_lag_chars") is not None),
               key=lambda r: r["max_lag_chars"], default={})
    return (f'{len(rows):4} {seconds:7.1f} {wer:>7} {slips:>8} {total("derails"):7} '
            + " ".join(f"{number(x):>6}" for x in pace) + f" {zero:>5}"
            + "".join(f" {number(peak.get(key)):>8}" for key in ("max_lag_chars", "max_lag_seconds", "max_lag_at")))


def details(data):
    bands = {"pace": ["<9", "9-12", "12-16.5", ">16.5"], "lag(chars)": ["<15", "15-30", ">=30"]}
    pooled = defaultdict(list)
    print(data["label"], "error spans (preceding 10s)")
    print("case repeat reply source kind start end chars/s max_lag_chars")
    for run in data["runs"]:
        for rid, reply in run["replies"].items():
            for source, r in (("server", reply), ("reference", reply.get("reference") or {})):
                for span in r.get("spans", []):
                    print(run["case"]["id"], run["repeat"], rid, source, span["kind"],
                          number(span["start"]), number(span["end"]),
                          number(span.get("prior_chars_per_second")), number(span.get("prior_max_lag_chars")))
            for w in reply.get("window_metrics", []):
                rate, lag = w["chars_per_second"], w["lag_chars"]
                if rate is not None:
                    index = (rate >= 9) + (rate >= 12) + (rate > 16.5)
                    pooled["pace", index].append(w)
                if lag is not None:
                    index = (lag >= 15) + (lag >= 30)
                    pooled["lag(chars)", index].append(w)
    for field, labels in bands.items():
        cells = []
        for i, label in enumerate(labels):
            rows = pooled[field, i]
            words = sum(w["words"] for w in rows)
            errors = sum(w["errors"] for w in rows)
            wer = f"{errors/words:.1%}" if words else "-"
            cells.append(f"{label} {wer} (n={len(rows)})")
        print(data["label"], "window WER by", field, " | ".join(cells))


def table(*datasets):
    for d in datasets:
        replies = [r for run in d["runs"] for r in run["replies"].values()]
        missing = sum(not r["replies"] for r in d["runs"])
        incomplete = sum(r["reason"] != "completed" for r in replies)
        print(d["label"], f'{missing} missing, {incomplete} incomplete,',
              sum(r["short"] for r in replies), "short,",
              sum(r["audio_after_text_ended"] for r in replies), "tail chunks")
    tables = list(map(groups, datasets))
    print("Pace in chars/s, zero-text units with audio, peak lag and its playback time")
    header = "   n seconds     WER slip/min derails   mean    min    max  zero  lag(ch)   lag(s)    at(s)"
    width = len(header)
    print(" "*25, " | ".join(f'{d["label"]:^{width}}' for d in datasets))
    print(f'{"source / kind / second":25}', " | ".join([header]*len(tables)))
    for key in sorted(set().union(*tables)):
        source, kind, t = key
        label = f'{source} {kind} {t if t >= 0 else ""}'
        print(f'{label:25}', " | ".join(stats(rows[key]) if key in rows else " "*width for rows in tables))
    for d in datasets:
        details(d)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--cases", type=Path, default=PUBLIC)
    p.add_argument("--only")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int)
    p.add_argument("--window", type=float, default=15)
    p.add_argument("--label", default="baseline")
    p.add_argument("--output", type=Path, default=Path("runs/fidelity.json"))
    p.add_argument("--health")
    p.add_argument("--url", default="ws://127.0.0.1:18080/v1/realtime")
    p.add_argument("--stt-model", default=os.getenv("SAGE_BENCH_STT_MODEL", "small.en"))
    p.add_argument("--tts-voice", default=os.getenv("SAGE_BENCH_TTS_VOICE"))
    p.add_argument("--reference-tts", action="store_true")
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--uplink", default="clean", metavar="MODE",
                   help="clean, loss:P:MS, conceal:P:MS or jitter:MS during playback")
    p.add_argument("--uplink-always", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--room-noise", type=float, metavar="DB")
    args = p.parse_args(argv)
    try:
        Uplink(args.uplink, args.seed, args.uplink_always, args.room_noise)
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))
    if args.window < 1 or args.repeats < 1 or (args.timeout is not None and args.timeout < 1):
        p.error("window, repeats and timeout must be at least one")
    return args


if __name__ == "__main__":
    options = parse()
    if options.compare:
        table(*(json.loads(f.read_text()) for f in options.compare))
    else:
        table(asyncio.run(benchmark(options)))
