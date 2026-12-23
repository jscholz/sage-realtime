"""What a session leaves behind, and for how long.

Per session, in <root>/sessions/<id>/:
    events.jsonl   every message in either direction (without audio/image
                   payloads) and every model step, with timings
    input.wav      what the microphone sent (16 kHz, 32-bit float: exactly the
                   samples the model was given, so a session can be replayed)
    output.wav     what was sent to be played (24 kHz)
    frames/        the camera frames, one JPEG per second they arrived in
                   (000017.jpg = with the 17th second), if frame keeping is on
    meta.json      who/when/how it ended

Nothing is kept longer than `ttl_days` (session folders are removed by a sweep
at start-up and once an hour).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf


class Trace:
    def __init__(self, folder: Path, meta: dict, keep_frames: bool = False):
        folder.mkdir(parents=True, exist_ok=False)
        self.keep_frames = keep_frames
        self.folder, self.meta, self.started = folder, dict(meta, started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")), time.monotonic()
        self._events = (folder / "events.jsonl").open("a", buffering=1)
        self._in = sf.SoundFile(str(folder / "input.wav"), "w", samplerate=16000, channels=1, subtype="FLOAT")
        self._out = sf.SoundFile(str(folder / "output.wav"), "w", samplerate=24000, channels=1, subtype="PCM_16")
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=1))

    def event(self, direction: str, message: dict) -> None:
        row = {k: v for k, v in message.items() if k not in ("data", "frame", "samples")}
        self._events.write(json.dumps(dict(t=round(time.monotonic() - self.started, 3), dir=direction, **row), ensure_ascii=False, default=str) + "\n")

    def heard(self, samples: np.ndarray) -> None:
        self._in.write(np.clip(samples, -1, 1))

    def saw(self, unit: int, jpeg: bytes) -> None:
        if self.keep_frames:
            (self.folder / "frames").mkdir(exist_ok=True)
            (self.folder / "frames" / f"{unit:06d}.jpg").write_bytes(jpeg)

    def played(self, samples: np.ndarray) -> None:
        self._out.write(np.clip(samples, -1, 1))

    def close(self, **facts) -> None:
        for handle in (self._events, self._in, self._out):
            try:
                handle.close()
            except Exception:
                pass
        self.meta.update(facts, ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.monotonic() - self.started, 1))
        (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=1, default=str))


class NoTrace:
    """A conversation that keeps no log: nothing is written anywhere."""

    folder = None

    def event(self, direction: str, message: dict) -> None:
        pass

    def heard(self, samples) -> None:
        pass

    def saw(self, unit: int, jpeg: bytes) -> None:
        pass

    def played(self, samples) -> None:
        pass

    def close(self, **facts) -> None:
        pass


class Store:
    def __init__(self, root: str, ttl_days: float = 7.0, also_sweep: tuple[str, ...] = (), keep_frames: bool = False):
        """also_sweep: glob patterns of OTHER session folders to expire by the
        same rule (e.g. recordings of the earlier demo)."""
        self.root = Path(root)
        (self.root / "sessions").mkdir(parents=True, exist_ok=True)
        self.ttl_days, self.also_sweep, self.keep_frames = ttl_days, tuple(also_sweep), keep_frames

    def open(self, session_id: str, meta: dict, record: bool = True) -> "Trace | NoTrace":
        if not record:
            return NoTrace()
        return Trace(self.root / "sessions" / session_id, meta, self.keep_frames)

    def sweep(self) -> list[str]:
        """Remove session folders whose newest file is older than the limit."""
        limit = time.time() - self.ttl_days * 86400
        folders = list((self.root / "sessions").glob("*"))
        for pattern in self.also_sweep:
            base = Path(pattern.split("*", 1)[0])
            folders += [p for p in Path("/").glob(pattern.lstrip("/")) if base in p.parents or p == base]
        removed = []
        for folder in folders:
            if not folder.is_dir() or folder.is_symlink() or folder.parent.name != "sessions":
                continue                                   # only ever remove <something>/sessions/<id>
            files = [f for f in folder.rglob("*") if f.is_file()]
            newest = max((f.stat().st_mtime for f in files), default=folder.stat().st_mtime)
            if newest < limit:
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(str(folder))
        return removed
