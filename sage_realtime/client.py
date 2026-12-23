"""A small Python client for Sage Realtime.

    import asyncio, numpy as np
    from sage_realtime.client import SageClient

    async def main():
        async with SageClient("ws://127.0.0.1:18080/ws", voice="default") as call:
            for second in my_microphone_seconds():          # float32, 16 kHz, 16000 samples each
                await call.send_audio(second)               # paced by you: one per second, as it is spoken
                for event in call.poll():                   # what came back meanwhile
                    if event["type"] == "audio":
                        speaker.play(event["samples"])      # float32, 24 kHz
                    elif event["type"] == "interrupt":
                        speaker.flush()                     # stop what is queued: the reply was cut
                    elif event["type"] == "request":
                        print("handed to the backend:", event["query"])

The protocol is documented in DESIGN.md §2. The client tracks the
playback clock it reports to the server ("queued": seconds of reply audio
still waiting to be played) from the audio it has received; if you play
audio yourself with a different lead or speed, pass `queued=` to send_audio.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time

import numpy as np

IN_RATE, OUT_RATE = 16000, 24000


class SageClient:
    def __init__(self, url: str, *, camera: bool = False, voice: str | None = None, record: bool = False,
                 token: str | None = None, options: dict | None = None):
        """options: further hello fields (tail, assist, echo, barge, supervisor)."""
        self.url = url
        self._headers = {"Authorization": f"Bearer {token}"} if token else None
        self.hello = dict(type="hello", camera=camera, record=record, **({"voice": voice} if voice else {}), **(options or {}))
        self.events: asyncio.Queue = asyncio.Queue()
        self.ready: dict | None = None
        self.epoch = 0
        self.play_until = 0.0
        self.seq = 0
        self._ws = None
        self._reader = None

    async def __aenter__(self) -> "SageClient":
        import websockets

        self._ws = await websockets.connect(self.url, additional_headers=self._headers, max_size=2**23)
        await self._ws.send(json.dumps(self.hello))
        first = json.loads(await self._ws.recv())
        if first.get("type") != "ready":
            await self._ws.close()
            raise ConnectionError(f"not accepted: {first}")
        self.ready = first
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            await self._ws.send(json.dumps(dict(type="stop")))
            await asyncio.wait_for(self._reader, timeout=5)
        except Exception:
            pass
        await self._ws.close()

    async def _read(self) -> None:
        async for raw in self._ws:
            m = json.loads(raw)
            if m["type"] == "audio":
                m["samples"] = np.frombuffer(base64.b64decode(m.pop("data")), dtype="<i2").astype(np.float32) / 32768.0
                if m["epoch"] < self.epoch:
                    continue                                # left over from a reply that was cut off
                now = time.monotonic()
                self.play_until = max(self.play_until, now + 0.2) + m["samples"].size / OUT_RATE
            elif m["type"] == "interrupt":
                self.epoch, self.play_until = m["epoch"], 0.0
            await self.events.put(m)
            if m["type"] in ("bye", "error"):
                return

    async def send_audio(self, samples: np.ndarray, *, frame_jpeg: bytes | None = None, queued: float | None = None) -> None:
        """One second of microphone audio (float32 mono 16 kHz, 16000 samples)."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size != IN_RATE:
            raise ValueError("send exactly one second (16000 samples) at a time")
        self.seq += 1
        if queued is None:
            queued = max(0.0, self.play_until - time.monotonic())
        message = dict(type="audio", seq=self.seq, data=base64.b64encode(samples.astype("<f4").tobytes()).decode(), queued=round(queued, 3))
        if frame_jpeg is not None:
            message["frame"] = base64.b64encode(frame_jpeg).decode()
        await self._ws.send(json.dumps(message))

    async def send_text(self, text: str) -> None:
        """Typed input, in place of a second of audio."""
        await self._ws.send(json.dumps(dict(type="text", text=text)))

    def poll(self) -> list[dict]:
        """Everything received since the last poll, in order."""
        out = []
        while not self.events.empty():
            out.append(self.events.get_nowait())
        return out

    async def next(self, timeout: float | None = None) -> dict:
        return await asyncio.wait_for(self.events.get(), timeout)


DuplexClient = SageClient  # Backward-compatible import.
