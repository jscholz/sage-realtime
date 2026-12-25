"""Normalized event dictionaries. One consumer per session."""
import asyncio
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

import numpy as np

from sage_assist.observations import project_events
from sage_assist import Assist, ExternalTranscripts, Transcript, Decider
from .speech import RATE


class Transport(Protocol):
    async def connect(self, settings: dict): ...
    async def send_audio(self, pcm_int16: np.ndarray, rate: int): ...
    def events(self) -> AsyncIterator[dict]: ...
    async def send_playback(self, reply_id, played_ms, at_sample, queued_ms): ...
    async def answer_call(self, call_id, text): ...
    async def send_control(self, event): ...
    async def close(self): ...


@runtime_checkable
class TranscriptSink(Protocol):
    def submit(self, uid: str, text: str) -> None: ...


@runtime_checkable
class DeciderSink(Protocol):
    def default_decider(self, decider: Decider) -> None: ...


def normalize(event):
    """Compatibility projection for callers expecting a single record."""
    return next((e for e in project_events(event) if e["type"] != "unit"), None)


class SageRealtimeTransport:
    def __init__(self, url="ws://127.0.0.1:18080/v1/realtime", decider=None, *, log=None, active_assist=False):
        self.url, self.decider, self.log = url, decider, log
        self.active_assist = active_assist
        self.capture = None
        self.transcripts = ExternalTranscripts()

    def default_decider(self, decider):
        if self.decider is None:
            self.decider = decider

    async def connect(self, settings):
        options = settings.copy()
        self.names = options.pop("names", [])
        if options.get("speak") == "when_addressed":
            options["speak"] = "never"
        wake = options.get("speak") == "never"
        active = wake or self.active_assist
        self.queue = asyncio.Queue()

        def log(event):
            if self.log:
                self.log(event)
            if event["type"] in ("assist.decision", "assist.error"):
                self.queue.put_nowait(event)

        self.assist = await Assist.connect(
            self.url, self.transcripts, self.decider if active else None,
            names=self.names if wake else (), settings=options,
            supervisor=active, promises=active, checks=None if active else False,
            on_receive=self.capture.receive if self.capture else None,
            on_event=self.queue.put_nowait, log=log)
        self.link = self.assist.link

    async def events(self):
        reader = asyncio.create_task(self.assist.run())
        reader.add_done_callback(lambda _: self.queue.put_nowait(None))
        try:
            while (raw := await self.queue.get()) is not None:
                for event in project_events(raw):
                    yield event
            await reader
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    def submit(self, uid, text):
        self.assist.observe_transcript(Transcript(uid, text))

    async def send_audio(self, pcm_int16, rate):
        if rate != RATE:
            raise ValueError(rate)
        await self.assist.append(pcm_int16.astype("<i2", copy=False).tobytes())

    async def send_control(self, event):
        await self.assist.send_control(event)

    async def answer_call(self, call_id, text):
        return await self.assist.answer_call(call_id, text)

    async def send_playback(self, reply_id, played_ms, at_sample, queued_ms):
        await self.assist.playback(reply_id, played_ms, at_sample, queued_ms)

    async def close(self):
        await self.assist.aclose()
