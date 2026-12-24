"""One ordered stream and command receipts for one sage.2 session."""
import asyncio
import json
from collections.abc import AsyncIterator
from typing import Protocol
from urllib.parse import urlsplit
from uuid import uuid4

from ._contract import events as wire


class SageLink(Protocol):
    # True for links that correlate profile updates by event_id.
    profile_receipts: bool = False

    def events(self) -> AsyncIterator[dict]:
        """Yield server events in sequence order."""
        ...

    async def send(self, event: dict) -> None: ...
    async def aclose(self) -> None: ...


class RealtimeLink:
    """Connect with await RealtimeLink.connect(url). One consumer reads events."""

    profile_receipts = True

    def __init__(self, socket, *, consume_events=True):
        self.socket = socket
        self.queue = asyncio.Queue() if consume_events else None
        self.settings = {}
        self.outcomes: dict[str, dict] = {}
        self.changed = asyncio.Condition()
        self.failure = None
        self.closed = False
        self.last_seq = 0
        self.reader = None
        self.on_receive = None

    @classmethod
    async def connect(cls, url: str, *, token=None, consume_events=True, on_receive=None, **settings):
        """on_receive observes each wire event synchronously, including the handshake."""
        import websockets

        parts = urlsplit(url)
        if parts.path in ("", "/"):
            url = parts._replace(path="/v1/realtime").geturl()
        headers = {"Authorization": f"Bearer {token}"} if token else None
        socket = await websockets.connect(url, additional_headers=headers, max_size=2**23)
        link = cls(socket, consume_events=consume_events)
        link.on_receive = on_receive
        try:
            async with asyncio.timeout(30):
                created = await link._receive()
                sage = created.get("session", {}).get("sage", {})
                if sage.get("protocol") != wire.PROTOCOL or "client" not in sage.get("assists", []):
                    raise ValueError("Server needs sage.2 client assists")
                requested = dict(settings, assists="client", units=True)
                await link.send(dict(type=wire.SESSION_UPDATE, session=dict(sage=requested)))
                updated = await link._receive()
                actual = updated.get("session", {}).get("sage", {})
                if "profile" in requested:
                    del requested["profile"]
                    requested["profile_set"] = True
                # Input receipts include effective defaults the client may have omitted.
                if "input" in requested and "input" in actual:
                    audio = dict(requested["input"])
                    if audio.get("echo") == "raw":
                        audio.pop("echo_warmup_ms", None)
                    requested["input"] = {**actual["input"], **audio}
                if any(actual.get(k) != v for k, v in requested.items()):
                    raise ValueError(f"Settings refused: {updated}")
            link.settings = actual
            link.reader = asyncio.create_task(link._read())
            return link
        except BaseException:
            await link.aclose()
            raise

    async def _receive(self):
        event = json.loads(await self.socket.recv())
        if event["seq"] <= self.last_seq:
            raise ValueError("Out of order server event")
        self.last_seq = event["seq"]
        if self.on_receive:
            self.on_receive(event)
        if self.queue is not None:
            self.queue.put_nowait(event)
        return event

    async def _read(self):
        from websockets.exceptions import ConnectionClosedOK

        try:
            while True:
                event = await self._receive()
                key = None
                if event.get("type") == wire.SAGE_COMMAND:
                    key = event.get("id")
                elif event.get("type") == wire.ERROR:
                    key = wire.error_id(event)
                if key:
                    async with self.changed:
                        self.outcomes.pop(key, None)
                        self.outcomes[key] = event
                        if len(self.outcomes) > 500:
                            del self.outcomes[next(iter(self.outcomes))]
                        self.changed.notify_all()
        except ConnectionClosedOK:
            pass
        except Exception as error:
            self.failure = error
        finally:
            async with self.changed:
                self.closed = True
                self.changed.notify_all()
            if self.queue is not None:
                self.queue.put_nowait(None)

    async def events(self) -> AsyncIterator[dict]:
        if self.queue is None:
            raise RuntimeError("Event consumption disabled")
        while (event := await self.queue.get()) is not None:
            yield event
        await self.reader
        if self.failure:
            raise ConnectionError("Realtime reader failed") from self.failure

    async def send(self, event: dict) -> None:
        await self.socket.send(json.dumps({"event_id": uuid4().hex, **event}))

    async def append(self, pcm: bytes) -> None:
        await self.send(wire.append_event(pcm))

    async def wait(self, event_id: str, *, final: bool = True, timeout_s: float = 17) -> dict:
        """Wait for a receipt, skipping queued acknowledgements by default."""
        async with asyncio.timeout(timeout_s), self.changed:
            while True:
                outcome = self.outcomes.get(event_id)
                if outcome and outcome.get("type") == wire.ERROR:
                    raise ValueError(outcome.get("error"))
                if outcome and (not final or outcome["status"] != "queued"):
                    return outcome
                if self.closed:
                    raise ConnectionError("Session ended before the command completed") from self.failure
                await self.changed.wait()

    async def command(self, event: dict, *, final: bool = True, timeout_s: float | None = None) -> dict:
        event = {"event_id": uuid4().hex, **event}
        if timeout_s is None:
            ttl = event.get("expires_ms", 600000) if event.get("type") == wire.SAGE_INJECT else event.get("ttl_ms", 12000)
            timeout_s = ttl / 1000 + 5
        async with asyncio.timeout(timeout_s):
            await self.send(event)
            return await self.wait(event["event_id"], final=final, timeout_s=timeout_s)

    async def aclose(self) -> None:
        try:
            await self.socket.close()
        finally:
            if self.reader:
                await asyncio.gather(self.reader, return_exceptions=True)
