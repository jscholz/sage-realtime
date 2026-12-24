"""Private device-clock recordings. Keep disk I/O outside the timed loop."""
import base64
import json
import os
import time
import wave
from collections import deque
from pathlib import Path

from sage_protocol.events import RESPONSE_OUTPUT_AUDIO_DELTA, playback_event
from .speech import RATE


class Capture:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else None
        if self.directory is not None:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.mic = bytearray()
        self.reference = bytearray()
        self.events = []
        self.replies = []
        self.pending = deque()
        self.playout = []

    @property
    def sent(self):
        return len(self.mic) // 2

    def receive(self, event):
        stamp = dict(received_at=time.time(), at_sample=self.sent)
        row = dict(event, **stamp)
        if event["type"] == RESPONSE_OUTPUT_AUDIO_DELTA:
            size = len(base64.b64decode(row.pop("delta")))
            row["audio_bytes"] = size
            self.reply(event["item_id"], size // 2, stamp)
        elif event["type"] == "audio":
            pcm = row.pop("pcm")
            row["audio_bytes"] = pcm.nbytes
            self.reply(event["reply_id"], len(pcm), stamp)
        elif isinstance(row.get("audio"), str):
            row["audio_bytes"] = len(base64.b64decode(row.pop("audio")))
        self.events.append(row)

    def reply(self, rid, samples, stamp):
        chunk = dict(reply_id=rid, samples=samples, start_sample=None, start_ms=None,
                     played_samples=0, **stamp)
        self.replies.append(chunk)
        self.pending.append(chunk)

    def played(self, chunk, start, count):
        if chunk["start_sample"] is None:
            chunk.update(start_sample=start, start_ms=start * 1000 / RATE)
        chunk["played_samples"] += count

    def report(self, args):
        self.playout.append(dict(playback_event(*args), sent_sample=self.sent))

    def append(self, pcm, rendered):
        self.mic.extend(pcm.tobytes())
        self.reference.extend((rendered * 32768).astype("<i2").tobytes())

    def save(self, result):
        def private(path, flags):
            return os.open(path, flags, 0o600)

        for name, data in (("mic-as-sent", self.mic), ("reference", self.reference)):
            with open(self.directory / (name + ".wav"), "xb", opener=private) as file:
                with wave.open(file, "wb") as wav:
                    wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    wav.writeframes(data)
        for name, rows in (("events", self.events), ("replies", self.replies), ("playout", self.playout)):
            with open(self.directory / (name + ".jsonl"), "x", opener=private) as file:
                for row in rows:
                    print(json.dumps(row), file=file)
        with open(self.directory / "result.json", "x", opener=private) as file:
            json.dump(result, file, indent=2)
