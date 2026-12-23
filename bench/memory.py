#!/usr/bin/env python3
"""Where the GPU memory goes: the runtime, then per conversation.

  python bench/memory.py --weights <dir> [--bits 8] [--sessions 3] [--wav question.wav]

Creates N sessions one after another and drives each through a spoken question
(so it listens, replies and renders speech), reporting allocated memory after
loading, after each session is created, and the peak while each one speaks.
Also breaks one session's long-lived state down by part.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import Runtime, Session  # noqa: E402

GiB = 2**30


def size(obj, seen=None) -> int:
    """Bytes of CUDA tensors reachable from obj (dicts, lists, attributes)."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size() if obj.is_cuda else 0
    if isinstance(obj, dict):
        return sum(size(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(size(v, seen) for v in obj)
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(size(v, seen) for k, v in vars(obj).items() if k not in ("rt", "llm", "w", "flow", "vocoder", "encoder", "speaker"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--voice")
    args = ap.parse_args()
    w = Path(args.weights)
    voice = args.voice or str(sorted((w / "voices").glob("*.safetensors"))[0])
    rt = Runtime.load(str(w / "checkpoint"), voice_wav=voice, vad_model=str(w / "vad/silero_vad.onnx"), bits=args.bits)
    prompt = (Path(__file__).resolve().parents[1] / "sage_realtime/prompts/frontend.txt").read_text()
    q, _ = sf.read(args.wav, dtype="float32")
    audio = np.concatenate([np.zeros(16000, np.float32), q, np.zeros(10 * 16000, np.float32)])
    audio = audio[: len(audio) // 16000 * 16000]
    torch.cuda.synchronize()
    report = dict(bits=args.bits, after_load_gib=round(torch.cuda.memory_allocated() / GiB, 2), sessions=[])
    sessions = []
    for i in range(args.sessions):
        before = torch.cuda.memory_allocated()
        s = Session(rt, prompt)
        sessions.append(s)
        torch.cuda.synchronize()
        created = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        said = ""
        for k in range(len(audio) // 16000):
            unit = s.step(audio[k * 16000 : (k + 1) * 16000])
            said += unit.text or ""
        torch.cuda.synchronize()
        after = torch.cuda.memory_allocated()
        parts = dict(language_model_cache=size(s.thinker.cache), speech_tokens_cache=size(s.speech_cache),
                     sound_stream=size(s.vocoder.cache) + size(s.vocoder.hift), listener=size(s.listener))
        report["sessions"].append(dict(created_gib=round((created - before) / GiB, 2), after_reply_gib=round((after - before) / GiB, 2),
                                       peak_while_speaking_gib=round((torch.cuda.max_memory_allocated() - before) / GiB, 2),
                                       parts_gib={k: round(v / GiB, 3) for k, v in parts.items()}, said=said.strip()[:80]))
        report["total_allocated_gib"] = round(torch.cuda.memory_allocated() / GiB, 2)
        report["total_reserved_gib"] = round(torch.cuda.memory_reserved() / GiB, 2)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
