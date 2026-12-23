#!/usr/bin/env python3
"""Replay every test case through the runtime and record what it did.

Each case's audio (and frames) goes through the same Session + Dialogue the
live server uses, faster than real time, with a simulated clock (one second of
input per step, a fixed 0.25 s of compute, playback as on the page) and fixed
random seeds, so a run is repeatable. Backend requests are answered from the
case's script. Output per case, in the live server's trace format:
    <out>/<case>/events.jsonl, output.wav, meta.json

The token-to-waveform stage is still the original package, so: sandbox + GPU.
  run_suite.py --cases <dir> --out <dir> --checkpoint <dir> --voice <wav> --vad <onnx> [--only name ...] [--bits 8] [--tail oneshot]
"""
import argparse
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sage_realtime.dialogue import Dialogue  # noqa: E402
from sage_realtime.engine import Runtime, Session  # noqa: E402

ROUTE_DELAY = 2.0       # seconds from the end of an utterance to the supervisor's decision, measured live 20 Dec: ~1 s until a silent second ends the utterance + 0.1 s speech-to-text (GPU) + ~1.1 s decision
COMPUTE = 0.25          # simulated seconds between a second of audio arriving and its results going out


class Backend:
    """Answers requests as the case says: mock rules, or what was recorded."""

    def __init__(self, spec: dict):
        self.spec, self.count = spec, 0
        if spec.get("mode") == "rules":
            m = importlib.util.spec_from_file_location("mock_backend", Path(__file__).resolve().parent / "mock_rules.py")
            module = importlib.util.module_from_spec(m)
            m.loader.exec_module(module)
            self.rules, self.fallback = module.DEFAULT_RULES, module.FALLBACK

    def answer(self, query: str) -> tuple[str, str, float]:
        self.count += 1
        if self.spec.get("mode") == "rules":
            rule = next((r for r in self.rules if all(w.lower() in query.lower() for w in r["match"])), self.fallback)
            fail = rule.get("fail", "")
            if fail:
                return "error", "The backend did not answer. Please try again.", float(rule.get("delay", 4)) if fail != "timeout" else 30.0
            return "ok", rule.get("content") or "I don't have that information.", float(rule["delay"])
        recorded = self.spec.get("answers") or []
        if self.count <= len(recorded):
            a = recorded[self.count - 1]
            return "ok", a["content"], float(a["seconds"])
        f = self.spec.get("fallback") or dict(content="I don't have access to that information.", seconds=1.2)
        return "ok", f["content"], float(f["seconds"])


def run_case(rt, case_dir: Path, out: Path, prompt: str, args) -> dict:
    """Replay one case, one second after another, directly."""
    from sage_realtime.thinker import drive

    runner = run_case_g(rt, case_dir, out, prompt, args)
    try:
        step = next(runner)
        while True:
            step = runner.send(drive(step, rt.llm))
    except StopIteration as stop:
        return stop.value


def run_cases_together(rt, cases: list[tuple[Path, Path]], prompt: str, args) -> list[dict]:
    """Replay several cases at the same time, second by second, with their
    language-model steps batched (server/batcher.py) — as concurrent callers."""
    from sage_realtime.server.batcher import Batcher

    batcher = Batcher()
    batcher.llm = rt.llm
    runners = {i: run_case_g(rt, case_dir, out, prompt, args) for i, (case_dir, out) in enumerate(cases)}
    pending, results = {}, {}
    for i, r in list(runners.items()):
        try:
            pending[i] = next(r)
        except StopIteration as stop:
            results[i] = stop.value
    while pending:
        futures = {i: batcher.step(lambda g=g: g) for i, g in pending.items()}
        answers = {i: f.result() for i, f in futures.items()}
        torch.cuda.synchronize()
        for i, messages in answers.items():
            try:
                pending[i] = runners[i].send(messages)
            except StopIteration as stop:
                results[i] = stop.value
                del pending[i]
    return [results[i] for i in range(len(cases))]


def run_case_g(rt, case_dir: Path, out: Path, prompt: str, args):
    """The replay of one case as a generator: yields each second's step (a
    Dialogue.step_g generator) and receives its messages."""
    from PIL import Image

    case = json.loads((case_dir / "case.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    audio, rate = sf.read(str(case_dir / "input.wav"), dtype="float32")
    assert rate == 16000
    now = [0.0]
    ids = iter(range(1, 10**6))
    routes = [u for u in case["utterances"] if u.get("route") and u["route"]["decision"] != "leave"] if args.supervisor else []
    session = Session(rt, prompt, **{k: float(v) for k, v in (kv.split('=', 1) for kv in args.session_opt)}, tail=args.tail, seed=args.seed, speech_seed=args.seed, barge_in=not args.no_barge_in, assist_bias=args.assist_bias, assist_units=args.assist_units, assist_after=args.assist_after, assist_min_speech_ms=args.assist_min_speech_ms, frames_when=args.frames_when, allow_interruption=not args.native_turns, frame_memory=args.frame_memory or None,
                      decision=dict(decode=args.decode, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, listen_scale=args.listen_scale, listen_top_k=args.listen_top_k))
    dialogue = Dialogue(session, camera=bool(case.get("camera")), tail_interrupt=not args.no_barge_in, clock=lambda: now[0], new_id=lambda: f"task_{next(ids):04d}")
    backend = Backend(case.get("backend") or dict(mode="recorded"))
    due = []                                  # (time, task_id, query, status, content, seconds)
    events = (out / "events.jsonl").open("w")
    played = sf.SoundFile(str(out / "output.wav"), "w", samplerate=24000, channels=1, subtype="PCM_16")

    def log(direction, message):
        events.write(json.dumps(dict(t=round(now[0], 3), dir=direction, **{k: v for k, v in message.items() if k != "samples"}), ensure_ascii=False, default=str) + "\n")

    started = time.perf_counter()
    wall = []
    for i in range(len(audio) // 16000):
        now[0] = i + 1 + COMPUTE
        for item in [d for d in due if d[0] <= now[0]]:
            due.remove(item)
            _, task_id, query, status, content, seconds = item
            dialogue.offer(task_id, query, content, status)
            log("out", dict(type="answer", task_id=task_id, status=status, content=content, seconds=seconds))
        for u in [u for u in routes if u["end"] + ROUTE_DELAY <= now[0]]:          # the supervisor's decision, a moment after the utterance
            routes.remove(u)
            r = u["route"]
            if r["decision"] == "delegate":
                dialogue.supervise(delegate=r["query"], quiet=False)
            else:
                dialogue.supervise(quiet=r["decision"] == "quiet")
            log("out", dict(type="supervisor", decision=r["decision"], query=r["query"], quiet=dialogue.quiet))
        frames = []
        frame_file = case_dir / "frames" / f"{i + 1:06d}.jpg"
        if case.get("camera") and frame_file.exists() and args.frame_every and i % args.frame_every == 0:
            frames = [Image.open(io.BytesIO(frame_file.read_bytes())).convert("RGB")]
        t0 = time.perf_counter()
        messages = yield dialogue.step_g(audio[i * 16000 : (i + 1) * 16000], frames=frames, seq=i + 1)
        torch.cuda.synchronize()
        wall.append(time.perf_counter() - t0)
        for m in messages:
            log("out", m)
            if m["type"] == "audio":
                played.write(np.clip(m["samples"], -1, 1))
            elif m["type"] == "request":
                status, content, seconds = backend.answer(m["query"])
                due.append((now[0] + seconds, m["task_id"], m["query"], status, content, seconds))
    session.close()
    events.close()
    played.close()
    meta = dict(case=case["name"], camera=bool(case.get("camera")), tail=args.tail, seed=args.seed, units=len(wall), runtime=rt.details,
                wall_seconds=round(time.perf_counter() - started, 1), reason="suite")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    for name in ("cases", "out", "checkpoint", "voice", "vad"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--together", type=int, default=1, help="replay N cases at the same time, batched (concurrent callers)")
    ap.add_argument("--attention", default="expand", choices=["expand", "gqa"])
    ap.add_argument("--no-batch-speech", action="store_true", help="with --together: batch only the language model")
    ap.add_argument("--no-batch-speech-decode", action="store_true", help="with --together: speech-token decoding steps (one token) run on their own")
    ap.add_argument("--no-batch", action="store_true", help="with --together: interleave the cases but run every step on its own (the control)")
    ap.add_argument("--sound-cache", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--tail", default="spread")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--session-opt", action="append", default=[], metavar="NAME=NUMBER", help="extra numeric Session option, e.g. word_end_floor=0.4 (repeatable)")
    ap.add_argument("--assist-bias", type=float, default=3.0)          # defaults = the service's defaults (server/app.py)
    ap.add_argument("--assist-units", type=int, default=3)
    ap.add_argument("--assist-after", type=int, default=1)
    ap.add_argument("--assist-min-speech-ms", type=int, default=300)
    ap.add_argument("--frames-when", default="always")
    ap.add_argument("--no-supervisor", dest="supervisor", action="store_false", help="ignore the cases' recorded supervisor decisions")
    ap.add_argument("--no-barge-in", action="store_true")
    ap.add_argument("--decode", default="greedy", choices=["greedy", "sampling"], help="sampling = the model's own default")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--listen-scale", type=float, default=1.0, help="the model's listen_prob_scale")
    ap.add_argument("--listen-top-k", type=int, default=None)
    ap.add_argument("--train-envelope", action="store_true", help="results wrapped with the final newline of the training format (default: as the released demo, without)")
    ap.add_argument("--frame-memory", type=int, default=30, help="camera frames kept in memory (newest N; 0 = all)")
    ap.add_argument("--native-turns", action="store_true", help="as the model's own loop: it cannot give way in the middle of a reply")
    ap.add_argument("--frame-every", type=int, default=1, help="use every Nth camera frame (0 = none); experiments only")
    args = ap.parse_args()
    if args.train_envelope:
        import sage_realtime.results as _results
        _results.ENVELOPE_END = "<|im_end|>\n"
    torch.set_num_threads(1)
    rt = Runtime.load(args.checkpoint, voice_wav=args.voice, vad_model=args.vad, bits=args.bits, sound_cache=args.sound_cache)
    rt.llm.attention = args.attention
    rt.speaker.batch = not (args.no_batch_speech or args.no_batch)
    rt.speaker.batch_single_tokens = not args.no_batch_speech_decode
    rt.llm.batch = not args.no_batch
    prompt = (ROOT / "sage_realtime/prompts/frontend.txt").read_text()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = [c for c in sorted(Path(args.cases).iterdir()) if (c / "case.json").exists() and not (args.only and c.name not in args.only)]
    if args.together > 1:
        # Concurrent callers: cases in groups of N, replayed at the same time with batching.
        for k in range(0, len(chosen), args.together):
            group = chosen[k : k + args.together]
            for case_dir, meta in zip(group, run_cases_together(rt, [(c, out / c.name) for c in group], prompt, args)):
                print(f"{case_dir.name}: {meta['units']} s of audio in {meta['wall_seconds']} s (together with {len(group) - 1})", flush=True)
    else:
        for case_dir in chosen:
            meta = run_case(rt, case_dir, out / case_dir.name, prompt, args)
            print(f"{case_dir.name}: {meta['units']} s of audio in {meta['wall_seconds']} s", flush=True)
    (out / "run.json").write_text(json.dumps(dict(runtime=rt.details, tail=args.tail, seed=args.seed, bits=args.bits, assist_bias=args.assist_bias, assist_units=args.assist_units, assist_after=args.assist_after, assist_min_speech_ms=args.assist_min_speech_ms, frame_every=args.frame_every, frames_when=args.frames_when, supervisor=args.supervisor, barge_in=not args.no_barge_in, decode=args.decode, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, listen_scale=args.listen_scale, listen_top_k=args.listen_top_k, native_turns=args.native_turns, frame_memory=args.frame_memory, finished=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1))


if __name__ == "__main__":
    main()
