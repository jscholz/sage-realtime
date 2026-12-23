#!/usr/bin/env python3
"""Local speech-to-text for recorded sessions ("ears" for testing).

Runs Whisper through faster-whisper on this machine (GPU if there is one);
nothing leaves the machine once the model is present. Writes <wav>.words.json
next to each file: segments and words with start/end times.

  transcribe.py [--model <dir or name>] <wav> [<wav> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

MODEL = "large-v3-turbo"


def main():
    args = sys.argv[1:]
    model_name = MODEL
    if args[:1] == ["--model"]:
        model_name, args = args[1], args[2:]
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
    except Exception:
        model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=16)
    for name in args:
        path = Path(name)
        samples, rate = sf.read(str(path), dtype="float32", always_2d=True)       # decoded here; the library wants 16 kHz mono
        samples = samples.mean(axis=1)
        if rate != 16000:
            samples = np.interp(np.arange(0, len(samples), rate / 16000), np.arange(len(samples)), samples).astype(np.float32)
        segments, info = model.transcribe(samples, language="en", word_timestamps=True, vad_filter=True,
                                          vad_parameters=dict(min_silence_duration_ms=400), condition_on_previous_text=False, beam_size=5)
        out = []
        for s in segments:
            out.append(dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip(),
                            words=[dict(start=round(w.start, 2), end=round(w.end, 2), word=w.word.strip()) for w in (s.words or [])]))
        path.with_suffix(".words.json").write_text(json.dumps(dict(model=MODEL, seconds=round(info.duration, 1), segments=out), indent=1, ensure_ascii=False))
        print(f"== {path}  ({info.duration:.0f} s)")
        for s in out:
            print(f"  [{s['start']:6.1f}–{s['end']:6.1f}] {s['text']}")


if __name__ == "__main__":
    main()
