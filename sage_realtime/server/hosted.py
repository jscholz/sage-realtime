"""Reference client for callers without their own assists. No model state here."""
import asyncio
import json
import logging
import time
from uuid import uuid4

from ..config import HostedConfig
from sage_assist.assist import HostedSettings
from sage_assist import Assist, OpenAICompatibleDecider, Transcript, WhisperTranscriber, reference_agent


class Reference:
    """Share the models, never the conversation."""

    def __init__(self, config: dict | HostedConfig, *, decider_factory=OpenAICompatibleDecider,
                 transcriber_factory=WhisperTranscriber):
        self.config = config
        cfg = reference_options(config)
        if not cfg.get("llm"):
            raise ValueError("assist.llm is required")
        self.llm = decider_factory(**cfg["llm"])
        self.stt = transcriber_factory(**cfg["whisper"]) if cfg.get("whisper") else None

    def describe(self):
        return dict(model=reference_options(self.config)["llm"]["model"])


def reference_options(config: dict | HostedConfig) -> dict:
    return config if isinstance(config, dict) else config.model_dump(exclude_unset=True)


class LocalLink:
    profile_receipts = True

    def __init__(self, send):
        self._send = send
        self.incoming = asyncio.Queue(maxsize=256)
        self.off = False

    def offer(self, event):
        # A stalled subscriber must not block the driver or miss part of a turn.
        if self.off:
            return
        if self.incoming.full():
            self.off = True
            while not self.incoming.empty():
                self.incoming.get_nowait()
            self.incoming.put_nowait(None)
            return
        self.incoming.put_nowait(event)

    async def send(self, event):
        await self._send(event)

    async def events(self):
        while (event := await self.incoming.get()) is not None:
            yield event

    async def aclose(self):
        if self.incoming.full():
            self.incoming.get_nowait()
        self.incoming.put_nowait(None)


class Hosted:
    def __init__(self, reference, link, display, *, demo, camera, names, supervised, careful, fast_options, checks=None,
                 clock=time.monotonic, uuid_factory=uuid4):
        self.clock = clock
        self.link = link
        self.display = display
        self.demo = demo
        self.careful = careful
        self.closing = self.restarted = False
        self.started = {}
        self.messages = asyncio.Queue()
        cfg = reference_options(reference.config)
        self.assist = Assist(link, reference.stt, reference.llm, clock=clock, uuid_factory=uuid_factory,
                             agent=reference_agent(reference.llm) if demo else None,
                             audit=cfg.get("audit", "separate"), auditor=cfg.get("auditor"),
                             rate=16000 if demo else 24000, float32=demo, camera=camera, names=names,
                             supervisor=supervised, promises=supervised, supervisor_options=cfg.get("supervisor"),
                             checks=cfg.get("checks") if checks is None else checks,
                             early_handoff=cfg.get("early_handoff", False),
                             judged_address=cfg.get("judged_address", False),
                             check_options=None if careful else fast_options,
                             on_event=self.observe, log=self.log)
        self.assist.observe_grant_delay(cfg.get("plain_grant_delay_s", 1.))
        self.start_reader()
        self.writer = asyncio.create_task(self.write())
        self.writer.add_done_callback(self.finished)

    async def settings(self, *, names=None, wake_enabled=None, **metadata):
        await self.assist.observe_settings(HostedSettings(metadata), names=names, wake_enabled=wake_enabled)

    def start_reader(self):
        self.reader = asyncio.create_task(self.assist.run())
        self.reader.add_done_callback(self.finished)

    def finished(self, task):
        if self.closing:
            return
        reader = task is self.reader
        error = None if task.cancelled() else task.exception()
        logging.getLogger(__name__).error("Hosted assist %s stopped", "reader" if reader else "writer", exc_info=error)
        if reader and not self.restarted and not self.link.off:
            self.restarted = True
            self.start_reader()
        elif reader:
            self.link.off = True
            self.messages.put_nowait(dict(type="assist.off"))

    async def observe(self, event):
        kind = event["type"]
        if kind == "sage.utterance" and event.get("source") == "text" and "ended_seq" in event:
            await self.assist.transcript(Transcript(event["utterance_id"], event["text"]))
        elif kind == "response.function_call_arguments.done" and self.demo:
            key = event["call_id"]
            self.started[key] = self.clock()
            by = "supervisor" if event["sage"]["origin"] == "handover" else "model"
            query = json.loads(event["arguments"])["request"]
            sage = {k: v for k, v in event["sage"].items() if k != "command_id"}
            self.messages.put_nowait(dict(type="request", task_id=key, query=query, by=by, sage=sage))

    def log(self, event):
        """Translate client diagnostics to the page's existing cards."""
        try:
            self.translate(event)
        except Exception as error:
            self.messages.put_nowait(dict(type="assist.error", error=str(error)))

    def translate(self, event):
        kind = event["type"]
        if kind == "assist.transcript":
            if event["started_seq"] != event["ended_seq"]:
                self.messages.put_nowait(dict(type="heard", utterance_id=event["utterance_id"], text=event["text"],
                                              n=event["started_seq"], to=event["ended_seq"], voice_ms=event["voice_ms"]))
        elif kind == "assist.decision":
            decision = event["decision"]
            quiet = decision == "quiet" or (decision not in ("resume", "delegate") and self.assist.quiet)
            self.messages.put_nowait(dict(event, type="supervisor", quiet=quiet))
        elif kind == "assist.check_started":
            key = event["call_id"]
            self.started[key] = self.clock()
            self.messages.put_nowait(dict(type="request", task_id=key, query=event["query"], answer=event["answer"],
                                          by="supervisor", check=True))
        elif kind == "assist.check":
            self.answer(event["call_id"], event["correction"], check=True, confirmed=event["confirmed"], careful=self.careful)
        elif kind == "assist.command" and event["event"]["type"] == "conversation.item.create":
            item = event["event"]["item"]
            value = json.loads(item["output"])
            self.answer(item["call_id"], value.get("reply", ""), error=value.get("error"))
        elif kind in ("assist.audit_shadow", "assist.audit"):
            self.messages.put_nowait(event)
        elif kind == "assist.error":
            self.messages.put_nowait(event)

    def answer(self, key, content, error=None, **fields):
        started = self.started.pop(key, None)
        seconds = self.clock() - started if started is not None else 0
        ok = content or fields.get("confirmed")
        self.messages.put_nowait(dict(type="answer", task_id=key, seconds=seconds, status="ok" if ok else "error",
                                      content=content if ok else error or "No answer.", **fields))

    async def write(self):
        while True:
            await self.display(await self.messages.get())

    async def close(self):
        self.closing = True
        await self.link.aclose()
        self.reader.cancel()
        self.writer.cancel()
        await asyncio.gather(self.reader, self.writer, return_exceptions=True)
