"""Exercise deployment and admission on CPU with independent devices."""
import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_protocol import PROTOCOL
from sage_realtime.server import app, realtime
from sage_realtime.server.admission import WorkerSnapshot

GIB = 2**30


class Device:
    device_index = 3
    free = 16 * GIB
    peak = 8 * GIB

    def is_available(self):
        return True

    def memory_allocated(self):
        return 8 * GIB

    def memory_reserved(self):
        return 8 * GIB

    def max_memory_allocated(self):
        return self.peak

    def reset_peak_memory_stats(self):
        self.peak = self.memory_allocated()

    def mem_get_info(self):
        return self.free, self.total_memory()

    def total_memory(self):
        return 24 * GIB


def runtime(cfg, index):
    assert index == 3
    return SimpleNamespace(vocoder=SimpleNamespace(fork=True), details=dict(language_model_bits=cfg.bits))


def worker(name, seats=1, **kwargs):
    cfg = dict(voice="fake", max_conversations=seats, precision_switch=True)
    return app.Service(cfg, worker_id=name, telemetry=Device(), store_factory=Mock(),
                       runtime_factory=kwargs.pop("runtime_factory", runtime), **kwargs)


def endpoint(server, path):
    return next(route.endpoint for route in server.routes if route.path == path)


class Seats(set):
    releases = 0

    def discard(self, seat):
        self.releases += 1
        super().discard(seat)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def refuse(self, service, reason):
        sock = SimpleNamespace(headers={}, query_params={}, accept=AsyncMock(), send_denial_response=AsyncMock())
        await realtime.serve_realtime(service, sock, "", lambda _: True)
        sock.accept.assert_not_awaited()
        self.assertEqual(sock.send_denial_response.await_args.args[0].status_code, 503)
        health = await service.health()
        self.assertEqual(health["busy_reason"], reason)
        self.assertFalse(health["worker"]["accepting"])

    async def test_handshake_and_affinity(self):
        a, b = worker("a"), worker("b")
        a.active = Seats()
        for service in (a, b):
            service.load()
        before = a.snapshot()
        self.assertIsInstance(before, WorkerSnapshot)
        self.assertEqual((before.worker_id, before.protocol, before.model, before.precision),
                         ("a", PROTOCOL, "sage-interaction", 16))
        self.assertEqual(before.capabilities, tuple(realtime._created(a)["sage"]["capabilities"]))
        self.assertEqual(dict(before.load), dict(busy=0, worst_wait_s=0, reserved_gib=8, total_gib=24))
        with self.assertRaises(TypeError):
            before.load["busy"] = 1

        accepting = asyncio.Event()

        async def pause():
            accepting.set()
            await asyncio.Event().wait()

        sock = SimpleNamespace(headers={}, query_params={}, accept=pause)
        first = asyncio.create_task(realtime.serve_realtime(a, sock, "", lambda _: True))
        try:
            await asyncio.wait_for(accepting.wait(), 2)
            await self.refuse(a, "full")
            server = app.create_app(a.cfg, service_factory=lambda cfg: a)
            demo = SimpleNamespace(headers={}, query_params={}, client=None, accept=AsyncMock(),
                                   send_text=AsyncMock(), close=AsyncMock())
            await endpoint(server, "/ws")(demo)
            self.assertEqual(json.loads(demo.send_text.await_args.args[0]), dict(type="busy", seq=1, reason="full"))
            demo.close.assert_awaited_once_with(code=1013)
            self.assertEqual(a.active.releases, 0)
            held = a.snapshot()
            self.assertEqual((held.seats_total, held.seats_reserved, held.seats_free), (1, 1, 0))
            self.assertTrue(b.snapshot().accepting)
            with b.reservation("other") as decision:
                self.assertEqual(decision, (True, ""))
                self.assertEqual(b.snapshot().seats_reserved, 1)
            self.assertEqual(a.snapshot(), held)
        finally:
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
        self.assertEqual(a.active.releases, 1)
        self.assertEqual(a.snapshot(), before)
        self.assertTrue(before.accepting and before.seats_free == 1)

    async def test_health(self):
        service = worker("a")
        starting = await service.health()
        self.assertEqual((starting["ready"], starting["busy"], starting["busy_reason"]), (False, False, "starting"))
        service.load()
        health = await service.health()
        self.assertEqual(health.pop("worker"), service.snapshot().as_dict())
        self.assertEqual(set(health), {
            "ready", "busy", "busy_reason", "reloading", "memory", "precision_switch", "conversations",
            "max_conversations", "name", "runtime", "camera", "backend", "limits", "wake_names", "checks", "voices",
            "voice", "load", "transcribes_listener", "supervisor", "assist_bias", "tail", "served", "up_seconds",
            "token_required",
        })
        self.assertEqual((health["ready"], health["busy"], health["busy_reason"]), (True, False, None))
        with service.reservation("setup"):
            full = await service.health()
            self.assertEqual((full["conversations"], full["served"], full["max_conversations"]), (1, 0, 1))
            self.assertEqual((full["ready"], full["busy"], full["busy_reason"]), (True, True, "full"))
            self.assertEqual(full["worker"], service.snapshot().as_dict())

    async def test_pressure(self):
        service = worker("a", seats=3)
        service.load()
        service.telemetry.free = GIB
        await self.refuse(service, "memory")
        health = await service.health()
        self.assertEqual(health["memory"], dict(total_gib=9, others_gib=15, per_conversation_gib=4.5, peak_gib=8))
        self.assertEqual(health["worker"]["seats_free"], 3)
        service.telemetry.free = 16 * GIB
        service.note_wait(1)
        with service.reservation("first") as decision:
            self.assertTrue(decision[0])
            await self.refuse(service, "loaded")
            self.assertEqual(service.snapshot().load["worst_wait_s"], 1)
        service.runtime.vocoder = object()
        self.assertEqual(service.snapshot().seats_total, 1)

    async def test_lifespan_and_reload(self):
        loading, resume = threading.Event(), threading.Event()

        def load(cfg, index):
            if cfg.bits == 8:
                loading.set()
                assert resume.wait(5)
            return runtime(cfg, index)

        service = worker("a", runtime_factory=load, sweeper_factory=None)
        server = app.create_app(service.cfg, service_factory=lambda cfg: service)
        self.assertFalse(service.snapshot().accepting)
        async with server.router.lifespan_context(server):
            self.assertTrue(service.snapshot().accepting)
            request = SimpleNamespace(headers={}, query_params={}, json=AsyncMock(return_value=dict(bits=8)))
            switch = asyncio.create_task(endpoint(server, "/api/precision")(request))
            try:
                self.assertTrue(await asyncio.to_thread(loading.wait, 3))
                await self.refuse(service, "starting")
            finally:
                resume.set()
            self.assertEqual((await switch).status_code, 200)
            health = json.loads((await endpoint(server, "/api/health")()).body)
            self.assertEqual(health["worker"]["load"], health["load"])
            self.assertTrue(health["worker"]["accepting"])
            self.assertEqual(health["worker"]["precision"], 8)
        service.store.sweep.assert_not_called()

    async def test_factories(self):
        swept = asyncio.Event()
        stopped = asyncio.Event()

        async def sweep(store):
            self.assertIs(store, service.store)
            swept.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        make = Mock()
        reference = Mock(config={}, stt=None)
        service = app.Service(dict(voice="fake", assist=dict(names=["wake"])), telemetry=Device(), runtime_factory=runtime,
                              hosted_factory=make, reference_factory=lambda cfg: reference,
                              store_factory=Mock(), sweeper_factory=sweep)
        server = app.create_app(service.cfg, service_factory=lambda cfg: service)
        async with server.router.lifespan_context(server):
            await asyncio.wait_for(swept.wait(), 1)
            driver = app.SessionDriver(service, SimpleNamespace(realtime=True), {}, "")
            await driver.set_hosted(True, [])
            self.assertIs(driver.hosted, make.return_value)
            self.assertIs(make.call_args.args[0], reference)
            self.assertFalse(make.call_args.kwargs["demo"])
            self.assertIn("assist_hosted", service.snapshot().capabilities)
        self.assertTrue(stopped.is_set())


if __name__ == "__main__":
    unittest.main()
