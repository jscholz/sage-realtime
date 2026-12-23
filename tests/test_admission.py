#!/usr/bin/env python3
"""Who gets in: the fixed ceiling and the measured-load check (no GPU needed).

  python tests/test_admission.py
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.server import app, realtime  # noqa: E402
from sage_realtime.server.app import Service  # noqa: E402


class MeasuredService(Service):
    def __init__(self, *, active=0, busy=0., wait=0., cap=6, memory=None, ready=True, **cfg):
        runtime = SimpleNamespace(vocoder=SimpleNamespace(fork=True), details={}) if ready else None
        settings = dict(app.DEFAULTS, voice="fake", max_conversations=cap, **cfg)
        super().__init__(settings, runtime=runtime, store_factory=Mock())
        self.active.update(range(active))
        self.figure = dict(busy=busy, worst_wait_s=wait)
        self.memory = memory or {}

    def load_figure(self):
        return self.figure

    def memory_figure(self):
        return self.memory


def service(**kw):
    return MeasuredService(admit_busy_max=.9, admit_wait_max=.5, admit_memory_margin_gib=.3, **kw).admission()


CASES = [
    # (description, arguments, expected)
    ("first conversation, whatever the load", dict(active=0, busy=0.99), (True, "")),
    ("at the ceiling", dict(active=6, busy=0.1), (False, "full")),
    ("4 using 70%: a 5th projects to 87.5%", dict(active=4, busy=0.70), (True, "")),
    ("5 using 80%: a 6th projects to 96%", dict(active=5, busy=0.80), (False, "loaded")),
    ("1 using 50%: a 2nd projects to 100%", dict(active=1, busy=0.50), (False, "loaded")),
    ("audio waited 0.8 s in the last minute", dict(active=2, busy=0.3, wait=0.8), (False, "loaded")),
    ("16-bit, 3 talking: peak 30.2 GB + 2.2 > 31.4 - 0.3", dict(active=3, busy=0.5, memory=dict(peak_gib=30.2, per_conversation_gib=2.2, total_gib=31.36)), (False, "memory")),
    ("first caller, but other programs left 1 GB", dict(active=0, busy=0.0, memory=dict(peak_gib=17.0, per_conversation_gib=2.2, total_gib=17.8)), (False, "memory")),
    ("16-bit, 2 talking: peak 28.0 GB + 2.2 fits", dict(active=2, busy=0.4, memory=dict(peak_gib=28.0, per_conversation_gib=2.2, total_gib=31.36)), (True, "")),
    ("checks switched off", dict(active=5, busy=0.95, wait=2.0, cap=6, ), None),
]


async def concurrent_handshakes():
    s = MeasuredService(cap=1, precision_switch=True)
    server = app.create_app(s.cfg, service_factory=lambda cfg: s)
    precision = next(route.endpoint for route in server.routes if route.path == "/api/precision")
    accepting = asyncio.Event()

    async def pause():
        accepting.set()
        await asyncio.Event().wait()

    first = SimpleNamespace(headers={}, query_params={}, accept=pause)
    second = SimpleNamespace(headers={}, query_params={}, accept=AsyncMock(), send_denial_response=AsyncMock())
    task = asyncio.create_task(realtime.serve_realtime(s, first, "", lambda _: True))
    try:
        await asyncio.wait_for(accepting.wait(), 1)
        await realtime.serve_realtime(s, second, "", lambda _: True)
        second.accept.assert_not_awaited()
        assert second.send_denial_response.await_args.args[0].status_code == 503
        request = SimpleNamespace(headers={}, query_params={}, json=AsyncMock(return_value=dict(bits=8)))
        assert (await precision(request)).status_code == 409
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not s.active and s.admission()[0]


def main():
    asyncio.run(concurrent_handshakes())
    ok = True
    for text, kw, want in CASES:
        if want is None:   # the switched-off case: both thresholds None
            s = MeasuredService(**kw, admit_busy_max=None, admit_wait_max=None, admit_memory_margin_gib=None,
                                memory=dict(peak_gib=31, per_conversation_gib=3, total_gib=31.36))
            got, want = s.admission(), (True, "")
        else:
            got = service(**kw)
        good = got == want
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {text}: {got}")
    s = MeasuredService(ready=False)
    good = s.admission() == (False, "starting")
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} still loading: {s.admission()}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
