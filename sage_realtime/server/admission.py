"""Worker-local capacity. Reservations run synchronously on the service event loop."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Mapping, Protocol


class DeviceTelemetry(Protocol):
    """Memory values are bytes. None selects the current CUDA device."""

    device_index: int | None

    def is_available(self) -> bool: ...
    def memory_allocated(self) -> int: ...
    def memory_reserved(self) -> int: ...
    def max_memory_allocated(self) -> int: ...
    def reset_peak_memory_stats(self) -> None: ...
    def mem_get_info(self) -> tuple[int, int]: ...
    def total_memory(self) -> int: ...


class CudaTelemetry:
    def __init__(self, device_index: int | None = None):
        import torch

        self.cuda = torch.cuda
        self.device_index = device_index

    def is_available(self):
        return self.cuda.is_available()

    def memory_allocated(self):
        return self.cuda.memory_allocated(self.device_index)

    def memory_reserved(self):
        return self.cuda.memory_reserved(self.device_index)

    def max_memory_allocated(self):
        return self.cuda.max_memory_allocated(self.device_index)

    def reset_peak_memory_stats(self):
        self.cuda.reset_peak_memory_stats(self.device_index)

    def mem_get_info(self):
        return self.cuda.mem_get_info(self.device_index)

    def total_memory(self):
        return self.cuda.get_device_properties(self.device_index).total_memory


@dataclass(frozen=True)
class WorkerSnapshot:
    worker_id: str
    protocol: str
    capabilities: tuple[str, ...]
    seats_total: int
    seats_free: int
    seats_reserved: int
    load: Mapping[str, float]
    model: str
    precision: int
    accepting: bool

    def as_dict(self):
        return dict(vars(self), capabilities=list(self.capabilities), load=dict(self.load))


class Admission:
    """One worker's runtime state, measurements and reservation authority."""

    def __init__(self, cfg, runtime=None, telemetry: DeviceTelemetry | None = None):
        self.cfg = cfg
        self.runtime = runtime
        self.telemetry = telemetry if telemetry is not None else CudaTelemetry()
        self.reloading = False
        self.active: set[str] = set()  # includes handshakes
        self.served = 0
        self.busy: list[tuple[float, float]] = []
        self.worst_wait = self.worst_wait_at = 0.0

    @contextmanager
    def reservation(self, slot):
        """Check and claim before any await. Only the successful caller releases."""
        admit, why = self.admission()
        if not admit:
            yield admit, why
            return
        self.active.add(slot)
        try:
            yield admit, why
        finally:
            self.active.discard(slot)

    def capacity(self) -> int:
        """Conversations at once: as configured with our sound stage; one with the
        original (it has a single global stream)."""
        if self.runtime is not None and not hasattr(self.runtime.vocoder, "fork"):
            return 1
        return max(1, int(self.cfg.max_conversations))

    def admission(self) -> tuple[bool, str]:
        """Read-only preview (ok, reason). Only reservation claims a seat. A fixed ceiling
        (max_conversations: memory) and a check on measured load (compute): the
        GPU's busy share over the last 10 s, scaled by (n + 1) / n, must stay under
        admit_busy_max, and no second of audio may have waited more than
        admit_wait_max for the GPU in the last minute; and the recent memory peak
        plus one more conversation must fit what this process can use (other
        programs on the GPU subtracted). The load check does not apply to the
        first conversation. All measured, so the same settings hold on any GPU,
        precision or batching choice."""
        n = len(self.active)
        if self.runtime is None or self.reloading:
            return False, "starting"
        if n >= self.capacity():
            return False, "full"
        # Memory, for every caller including the first: the GPU may be shared with other
        # programs that can allocate memory between calls.
        memory = self.memory_figure()
        margin = self.cfg.admit_memory_margin_gib
        if margin is not None and memory and memory["peak_gib"] + memory["per_conversation_gib"] > memory["total_gib"] - margin:
            return False, "memory"
        if n == 0:
            return True, ""
        figure = self.load_figure()
        busy_max, wait_max = self.cfg.admit_busy_max, self.cfg.admit_wait_max
        if busy_max is not None and figure["busy"] * (n + 1) / n > busy_max:
            return False, "loaded"
        if wait_max is not None and figure["worst_wait_s"] > wait_max:
            return False, "loaded"
        return True, ""

    def memory_figure(self) -> dict:
        """GPU memory for admission: the peak allocated over the last 1-2 minutes
        (the batched rounds' working memory included), what one conversation
        holds (measured: allocated now minus allocated with none, per
        conversation; the configured figure until then), and the card's total."""
        device = self.telemetry

        if self.runtime is None or not device.is_available():
            return {}
        now = time.monotonic()
        allocated = device.memory_allocated()
        if not hasattr(self, "base_allocated") or not self.active:
            self.base_allocated = allocated
        n = len(self.active)
        # The peak describes the conversations running now: start it again whenever their
        # number changes (a finished call's peak, counted plus one more conversation, turned
        # the next caller away for minutes).
        key = (n, self.served)                       # (calls come and go between looks: count starts too)
        if key != getattr(self, "peak_key", None):
            device.reset_peak_memory_stats()
            self.peak_previous, self.peak_reset_at, self.peak_key = 0, now, key
        peak = device.max_memory_allocated()
        if now - getattr(self, "peak_reset_at", 0.0) > 60.0:
            self.peak_previous = peak
            device.reset_peak_memory_stats()
            self.peak_reset_at = now
        measured = (allocated - self.base_allocated) / n / 2**30 if n else 0.0
        per = max(float(self.cfg.conversation_gib or 0.0), measured)
        if n == 0:
            # the first conversation also brings the working memory of its steps
            per = max(per, float(self.cfg.first_conversation_gib or 0.0))
        # Other programs on the same GPU hold
        # memory we cannot use: count only what is left for this process.
        free, total = device.mem_get_info()
        others = max(0, total - free - device.memory_reserved())
        return dict(peak_gib=max(peak, getattr(self, "peak_previous", 0)) / 2**30, per_conversation_gib=per,
                    total_gib=(total - others) / 2**30, others_gib=others / 2**30)

    def _busy_add(self, start: float, end: float) -> None:
        self.busy.append((start, end))
        if len(self.busy) > 4000:
            del self.busy[:2000]

    def note_wait(self, seconds: float) -> None:
        now = time.monotonic()
        if seconds >= self.worst_wait or now - self.worst_wait_at > 60:
            self.worst_wait, self.worst_wait_at = seconds, now

    def load_figure(self) -> dict:
        """How hard the GPU is working: share of the last 10 s spent on model calls
        (1.0 = saturated: seconds of audio start to queue), worst wait, memory."""
        device = self.telemetry

        now = time.monotonic()
        busy = sum(max(0.0, min(e, now) - max(s, now - 10.0)) for s, e in self.busy if e > now - 10.0) / 10.0
        memory = dict(reserved_gib=round(device.memory_reserved() / 2**30, 2),
                      total_gib=round(device.total_memory() / 2**30, 2)) if self.runtime is not None and device.is_available() else {}
        return dict(busy=round(busy, 3), worst_wait_s=round(self.worst_wait if now - self.worst_wait_at <= 60 else 0.0, 3), **memory)
