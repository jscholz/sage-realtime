"""Batched execution of several conversations' seconds on one GPU.

Without batching, the server runs each conversation's second (Dialogue.step)
to the end before the next one starts. With batching, each second runs as a
generator (Dialogue.step_g) that yields every language-model request it makes;
this thread keeps all seconds in progress, collects the pending requests of
all of them and runs them in ONE call (LanguageModel.forward_many: the weights
are read once for everybody, attention runs per conversation), then resumes
each with its result. Everything else (speech gate, audio encoder, speech
tokens, sound) still runs per conversation, between rounds, on this thread.

With one second in progress the request goes to LanguageModel.forward exactly
as without batching, so a lone conversation behaves bit for bit the same.
New seconds join at the next round; no round waits for stragglers.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future


class Batcher:
    def __init__(self, on_busy=None):
        self.jobs: queue.Queue = queue.Queue()
        self.llm = None                      # (kept for callers; requests name their own model)
        self.on_busy = on_busy               # callback(start, end) for the load figure
        self.rounds = 0
        self.batched_rows: list[int] = []    # sessions per round (recent), for the load figure
        self.thread = threading.Thread(target=self._loop, name="gpu-batcher", daemon=True)
        self.thread.start()

    # ---- submitting ----------------------------------------------------------
    def call(self, fn, *args, **kwargs) -> Future:
        """Run fn on the GPU thread (session set-up, close, voice changes...)."""
        f: Future = Future()
        self.jobs.put(("call", lambda: fn(*args, **kwargs), f))
        return f

    def step(self, make_generator) -> Future:
        """Run one second: make_generator() is called on the GPU thread when the
        second starts and must return a generator (e.g. Dialogue.step_g)."""
        f: Future = Future()
        self.jobs.put(("step", make_generator, f))
        return f

    # ---- the GPU thread -------------------------------------------------------
    def _loop(self) -> None:
        import torch

        with torch.inference_mode():
            active: dict = {}                # generator -> (pending request, future)
            while True:
                try:
                    job = self.jobs.get() if not active else self.jobs.get_nowait()
                except queue.Empty:
                    job = None
                while job is not None:
                    self._admit(job, active)
                    try:
                        job = self.jobs.get_nowait()
                    except queue.Empty:
                        job = None
                if active:
                    self._round(active)

    def _timed(self, fn):
        start = time.monotonic()
        try:
            return fn()
        finally:
            if self.on_busy:
                self.on_busy(start, time.monotonic())

    def _admit(self, job, active) -> None:
        kind, fn, future = job
        if kind == "call":
            try:
                future.set_result(self._timed(fn))
            except BaseException as error:  # noqa: BLE001 — handed to the caller
                future.set_exception(error)
            return
        try:
            gen = fn()
            request = self._timed(lambda: next(gen))
        except StopIteration as stop:
            future.set_result(stop.value)
            return
        except BaseException as error:  # noqa: BLE001
            future.set_exception(error)
            return
        active[gen] = (request, future)

    def _round(self, active) -> None:
        # Requests are (model, embeds, cache): the language model's and the speech-token
        # model's are batched separately, each in one call.
        groups: dict = {}
        for gen, (request, future) in active.items():
            groups.setdefault(id(request[0]), []).append((gen, request, future))
        self.rounds += 1
        self.batched_rows = (self.batched_rows + [len(active)])[-200:]
        for members in groups.values():
            model = members[0][1][0]
            try:
                hiddens = self._timed(lambda: model.forward_many([(r[1], r[2]) for _, r, _ in members]))
            except BaseException as error:  # noqa: BLE001 — fail these seconds, keep serving
                for gen, _, future in members:
                    active.pop(gen, None)
                    future.set_exception(error)
                continue
            self._resume([(gen, future) for gen, _, future in members], hiddens, active)

    def _resume(self, members, hiddens, active) -> None:
        for (gen, future), hidden in zip(members, hiddens):
            try:
                request = self._timed(lambda: gen.send(hidden))
                active[gen] = (request, future)
            except StopIteration as stop:
                active.pop(gen, None)
                future.set_result(stop.value)
            except BaseException as error:  # noqa: BLE001
                active.pop(gen, None)
                future.set_exception(error)
