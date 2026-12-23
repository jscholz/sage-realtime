"""Normalized event dictionaries. One consumer per session."""
import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np

from sage_protocol import events as wire
from sage_assist import Assist, ExternalTranscripts, RealtimeLink, Transcript
from .speech import RATE


class Transport(Protocol):
    async def connect(self, settings: dict): ...
    async def send_audio(self, pcm_int16: np.ndarray, rate: int): ...
    def events(self) -> AsyncIterator[dict]: ...
    async def send_playback(self, reply_id, played_ms, at_sample, queued_ms): ...
    async def answer_call(self, call_id, text): ...
    async def send_control(self, event): ...
    async def close(self): ...


def normalize(event):
    kind = event["type"]
    if kind == wire.RESPONSE_OUTPUT_AUDIO_DELTA:
        return dict(type="audio", reply_id=event["item_id"],
                    pcm=np.frombuffer(base64.b64decode(event["delta"]), "<i2"))
    if kind == wire.RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DELTA:
        return dict(type="transcript", reply_id=event["item_id"], delta=event["delta"])
    if kind == wire.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE:
        return dict(type="call", call_id=event["call_id"], query=wire.call_request(event))
    if kind == wire.SAGE_UNIT and event.get("reply_id"):
        for source in event.get("admitted", []):
            if source["kind"] == "result":
                return dict(type="result", reply_id=event["reply_id"], call_id=source["id"])
    if kind == wire.SAGE_UTTERANCE:
        return dict(event, type="utterance_end" if "ended_seq" in event else "utterance_start")
    mapping = {wire.SAGE_REPLY_DONE: "done", wire.SAGE_REPLY_HELD: "held", wire.SAGE_REPLY_DROPPED: "dropped",
               wire.OUTPUT_AUDIO_BUFFER_CLEARED: "cleared", "assist.decision": "decision",
               "assist.error": "error"}
    if kind in mapping:
        return dict(event, type=mapping[kind])
    if kind == wire.ERROR:
        raise RuntimeError(event)


class SageRealtimeTransport:
    def __init__(self, url="ws://127.0.0.1:18080/v1/realtime", decider=None):
        self.url, self.decider = url, decider
        self.transcripts = ExternalTranscripts()

    async def connect(self, settings):
        options = settings.copy()
        names = options.pop("names", [])
        if options.get("speak") == "when_addressed":
            options["speak"] = "never"
        self.names = names
        self.link = await RealtimeLink.connect(self.url, **options)

    async def events(self):
        if self.link.settings["speak"] != "never":
            async for raw in self.link.events():
                if event := normalize(raw):
                    yield event
            return
        queue = asyncio.Queue()

        def log(event):
            # Assist also logs some wire events, already delivered via on_event.
            if event["type"] in ("assist.decision", "assist.error"):
                queue.put_nowait(event)

        assist = Assist(self.link, self.transcripts, self.decider, names=self.names,
                        on_event=queue.put_nowait, log=log)   # library defaults, as an integrator runs it
        reader = asyncio.create_task(assist.run())
        reader.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (raw := await queue.get()) is not None:
                if event := normalize(raw):
                    yield event
            await reader
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    def submit(self, uid, text):
        self.transcripts.submit(Transcript(uid, text))

    async def send_audio(self, pcm_int16, rate):
        if rate != RATE:
            raise ValueError(rate)
        await self.link.append(pcm_int16.astype("<i2", copy=False).tobytes())

    async def send_control(self, event):
        await self.link.send(event)

    async def answer_call(self, call_id, text):
        item = wire.output_item(call_id, dict(reply=text))
        await self.send_control(dict(type=wire.CONVERSATION_ITEM_CREATE, item=item))

    async def send_playback(self, reply_id, played_ms, at_sample, queued_ms):
        await self.send_control(wire.playback_event(reply_id, played_ms, at_sample, queued_ms))

    async def close(self):
        await self.link.aclose()
