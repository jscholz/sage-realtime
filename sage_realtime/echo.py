"""Per-stream render clock and optional WebRTC AEC3. All positions are mic samples."""
from collections import deque
from statistics import median

import numpy as np

from .config import Policy


def levels(clean, raw=None):
    """Microphone levels before resampling and gating."""
    def rms(samples):
        return round(float(np.sqrt(np.mean(samples ** 2))), 6)

    value = rms(clean)
    return dict(clean_rms=value, raw_rms=value if raw is None else rms(raw), aec=raw is not None)


def _gcc(raw, reference):
    # LiveKit exposes only a delay setter. GCC-PHAT over valid offsets
    # aligns the raw capture even when AEC removes the direct path.
    if not np.any(reference) or not np.any(raw):
        return np.zeros(len(reference) - len(raw) + 1)
    n = 1 << (len(reference) - 1).bit_length()
    cross = np.fft.rfft(reference, n) * np.fft.rfft(raw, n).conj()
    corr = abs(np.fft.irfft(cross / (abs(cross) + 1e-7), n))
    return corr[:len(reference) - len(raw) + 1][::-1]


def _coherence(raw, reference, rate):
    peaks = _gcc(raw, reference)
    lag = peaks.argmax()
    peak = float(peaks[lag])
    start = len(reference) - len(raw) - lag
    aligned = reference[start:start + len(raw)]

    return _msc(raw, aligned, rate), peak, aligned


def _msc(raw, aligned, rate):
    # Welch MSC, 40 ms Hann windows with 50% overlap. Equal bin weights
    # keep loud echo harmonics from masking a quieter second speaker.
    width = rate // 25
    window = np.hanning(width)

    def spectrum(samples):
        frames = np.lib.stride_tricks.sliding_window_view(samples, width)[::width // 2]
        return np.fft.rfft(frames * window)[:, 12:161]  # 300–4000 Hz

    x, y = spectrum(aligned), spectrum(raw)
    power = (abs(x)**2).sum(axis=0) * (abs(y)**2).sum(axis=0)
    msc = abs((x.conj() * y).sum(axis=0))**2 / (power + 1e-15)
    return float(msc.mean())


def _powers(samples):
    # Phone speakers often have little output at voice fundamentals.
    power = 2 * abs(np.fft.rfft(samples) / len(samples))**2  # 1 Hz bins
    return np.array([np.mean(samples**2), power[80:300].sum(), power[300:600].sum()])


def _measure(clean, raw, reference, rate):
    coherence, peak, aligned = _coherence(raw, reference, rate)
    # Integrate a 400 ms moving average of render power into the next
    # second. A sample 100 ms before the boundary spills for 300 of
    # 400 ms. Zero-pad to retain the same frequency bins and power scale.
    width = rate * 4 // 10
    tail = np.zeros_like(aligned)
    tail[-width:] = aligned[-width:] * np.sqrt(np.arange(width) / width)
    return coherence, peak, _powers(raw), _powers(aligned), _powers(clean), _powers(tail)


def double_talk(clean, raw, reference, rate):
    """Score an isolated second with the conservative startup prior."""
    return DoubleTalk().score(*_measure(clean, raw, reference, rate))


def _near_end(coherence, clean_rms, margin_db, *, quiet, cold, unknown=False, raw_rms=0., peak=1., policy=Policy()):
    p = policy
    if quiet:
        return clean_rms > p.near_quiet_clean_rms and margin_db > p.near_quiet_db
    if coherence < p.near_low_coherence and not unknown:
        # With <2 dB cancellation, even pure echo clears the 4 dB
        # startup margin (the prior is half the mic amplitude). Weak
        # phase can mean timing jitter too. Require a loud survivor or
        # strong excess over learned loss before trusting a pass-through.
        if clean_rms < p.near_min_rms:
            return False
        if clean_rms >= p.near_pass_ratio * raw_rms:
            return (clean_rms > p.near_pass_rms and margin_db > p.near_pass_db) or (not cold and margin_db > p.near_pass_trained_db)
        # Before training, the mic prior counts the speaker as echo too.
        # A loud mic with little phase correlation can be double talk even
        # when AEC heavily attenuates the onset. Keep the clean floor.
        weak_echo = cold and raw_rms >= p.near_weak_raw_rms and peak < p.near_weak_peak
        return margin_db > p.near_start_db or weak_echo
    if coherence >= p.near_high_coherence:
        # A quieter second speaker can leave high coherence. Require a
        # large excess over the trained residual in this narrow range.
        return not cold and coherence < p.near_max_coherence and clean_rms > p.near_coherent_rms and margin_db > p.near_coherent_db
    # The startup mic prior gives uncancelled speech about 6 dB
    # of headroom. A trained model can demand a larger excess.
    if cold:
        # Moderately coherent and nothing learned yet: mostly unconverged echo (GPU meeting run: clean .031,
        # coherence .66, margin 5.5, nobody talking). Real early barge-ins measured coherence < .45.
        return clean_rms > p.near_loud_rms and margin_db > p.near_cold_db
    return (clean_rms >= p.near_trained_rms and margin_db > p.near_min_db) or (clean_rms > p.near_clear_rms and margin_db > p.near_clear_db)


class DoubleTalk:
    def __init__(self, policy=Policy()):
        self.policy = policy
        self.loss = None
        self.mic_loss = None
        self.tail = 0.
        self.speech_level = 0.     # clean level of the previous second if it was near-end speech, else 0

    def score(self, coherence, peak, mic, render, residual, next_tail, *, unknown_power=None, observe=False):
        p = self.policy
        cold = self.loss is None
        quiet = unknown_power is None and render[0] < p.near_quiet_rms**2
        if quiet:
            # Without training use a conservative unity gain on render
            # and its tail. The mic itself may now be entirely speech.
            predicted = (1. if cold else self.loss) * (render + self.tail)
        else:
            predicted = mic * p.near_prior_power if cold else self.loss * render
        if cold and unknown_power is not None:
            # Cap the startup mic prior by ALL available render energy.
            # This still allows a loud independent voice to clear 7 dB.
            predicted[0] = min(predicted[0], p.near_unknown_power * unknown_power)
        self.tail = next_tail
        predicted = np.maximum(predicted, p.near_prediction_rms**2)
        margins = 10 * np.log10(np.maximum(residual, 1e-12) / predicted)
        band = int(np.argmax(np.where(residual >= p.near_band_rms**2, margins, -np.inf)))
        near = _near_end(coherence, np.sqrt(residual[0]), margins[band], quiet=quiet,
                         cold=cold, unknown=unknown_power is not None, raw_rms=np.sqrt(mic[0]), peak=peak, policy=p)
        clean = float(np.sqrt(residual[0]))
        # Continuity: speech that was near-end last second and goes on at a similar level is still near-end, even
        # when the reference changes state under it (a reply ending switched the rule and split a question in two).
        if not near and self.speech_level and clean >= max(p.near_continuity_rms, p.near_continuity_ratio * self.speech_level):
            near = True
        self.speech_level = clean if near else 0.
        mic_loss = self.mic_loss
        if not quiet and unknown_power is None and coherence >= (p.near_cold_train_coherence if cold else p.near_train_coherence):
            observed = residual / np.maximum(render, p.near_train_rms**2)
            self.loss = observed if cold else .7 * self.loss + .3 * observed
            if observe:
                # The AEC residual trains loss, but verification passes raw mic
                # audio. Learn its full-band power ratio on the same frames.
                ratio = mic[0] / max(render[0], p.near_train_rms**2)
                self.mic_loss = ratio if mic_loss is None else .7 * mic_loss + .3 * ratio
        extra = {}
        if observe:
            # Use the previous path estimate so a new voice cannot raise its
            # own veto threshold.
            gain = self.mic_loss if mic_loss is None else mic_loss
            if gain is not None:
                power = gain * render[0]
            elif not quiet and unknown_power is None and coherence >= .5:
                # A diffuse path can give a confident delay without reaching
                # the stricter training threshold. Approximate coherent mic
                # power for this second only, without training on the mixture.
                power = coherence * mic[0]
            else:
                power = 0.
            margin = 10 * np.log10(max(mic[0], 1e-12) / max(power, 1e-12))
            extra.update(estimated_echo_rms=float(np.sqrt(power)), mic_margin_db=float(margin))
        return dict(**extra, coherence=round(coherence, 4), echo_fraction=round(coherence, 4),
                    phase_peak=round(peak, 4), near_end=bool(near),
                    residual_band=("full", "80-300", "300-600")[band],
                    predicted_residual_rms=round(float(np.sqrt(predicted[band])), 6),
                    margin_db=round(float(margins[band]), 2))


def available():
    try:
        from livekit import rtc
        return hasattr(rtc, "AudioProcessingModule")
    except (ImportError, OSError):
        return False


class Playback:
    def __init__(self, rate):
        self.rate = rate
        self.cursor = self.length = self.origin = 0
        self.reply_id = self.report = None
        self.flushed = None
        self.offsets = []
        self.shift = self.estimate = 0

    @property
    def client_cursor(self):
        return self.cursor

    def offset_evidence(self, reply_id):
        if reply_id != self.reply_id or not self.offsets:
            return {}
        return dict(playout_offset_ms=round(median(self.offsets) * 1000 / self.rate, 3),
                    playout_offset_reports=len(self.offsets))

    def _placement_shift(self):
        return max(0, round(self.estimate - .16 * self.rate))

    def feed_reference(self, reply_id, pcm, rate=24000):
        if reply_id != self.reply_id:
            self.shift = self._placement_shift()
            self.offsets = []
            self.reply_id, self.report = reply_id, None
            self.origin, self.length = self.client_cursor + self.shift, 0
        self.length += round(len(pcm) * self.rate / rate)

    def _fresh(self, report):
        return report and self.client_cursor - report["at_sample"] <= 1.5 * self.rate

    def note_playback(self, report):
        at = report.get("at_sample")
        ms = report.get("played_ms")
        queue = report.get("queued_ms", 0)
        rid = report.get("reply_id")
        if rid and rid == self.reply_id:
            length, previous = self.length, self.report
        elif self.flushed and rid == self.flushed[0]:
            _, length, previous = self.flushed
        else:
            return False
        if (type(at) is not int or not 0 <= at <= self.client_cursor + self.rate
                or any(type(x) not in (int, float) or not 0 <= x < 2**31 for x in (ms, queue))
                or ms > length * 1000 / self.rate + 1):
            return False
        # A stale high-water mark must not lock out a corrected playhead.
        if previous and (at < previous["at_sample"] or
                         (ms < previous["played_ms"] and self._fresh(previous))):
            return False
        if rid == self.reply_id:
            self.report = dict(at_sample=at, played_ms=ms, queued_ms=queue)
            self.offsets.append(at - self.origin + self.shift - ms * self.rate / 1000)
        else:
            self.flushed = None
        return True

    @property
    def playing(self):
        if self._fresh(self.report):
            age = self.client_cursor - self.report["at_sample"]
            elapsed = max(0, age) * 1000 / self.rate
            played = round((self.report["played_ms"] + elapsed) * self.rate / 1000)
            return self.report["queued_ms"] > elapsed or played < self.length
        return None  # Dialogue falls back to its send-time estimate.

    @property
    def remaining_s(self):
        """Seconds of the current reply the client has not played yet (from its reports), or None."""
        if self._fresh(self.report):
            age = self.client_cursor - self.report["at_sample"]
            elapsed = max(0, age) * 1000 / self.rate
            played_ms = self.report["played_ms"] + elapsed
            return max(0., self.length * 1000 / self.rate - played_ms, self.report["queued_ms"] - elapsed) / 1000
        return None

    def flush(self):
        if self.reply_id:
            self.flushed = (self.reply_id, self.length, self.report)
            self.offsets = []
        self.reply_id = self.report = None
        self.length = self.origin = 0

    def process(self, mic, client_sample_range):
        self.cursor = client_sample_range[1]
        return mic


class _RenderQueue:
    """Bound both PCM and metadata even if capture stops altogether."""
    def __init__(self, rate):
        self.limit = 30 * rate
        self.chunks = deque()
        self.buffered = 0

    def append(self, start, pcm):
        if len(pcm) > self.limit:
            start += len(pcm) - self.limit
            pcm = pcm[-self.limit:].copy()
        self.chunks.append((start, pcm))
        self.buffered += len(pcm)
        while self.buffered > self.limit or len(self.chunks) > 3000:
            self.buffered -= len(self.chunks.popleft()[1])

    def truncate(self, cutoff):
        self.chunks = deque((pos, x[:cutoff-pos].copy()) for pos, x in self.chunks if pos < cutoff)
        self.buffered = sum(len(x) for _, x in self.chunks)

    def read(self, start, end, *, consume=True):
        far = np.zeros(end - start, np.float32)
        for pos, pcm in self.chunks:
            a, b = max(start, pos), min(end, pos + len(pcm))
            if a < b:
                far[a-start:b-start] = pcm[a-pos:b-pos]
        while consume and self.chunks and self.chunks[0][0] + len(self.chunks[0][1]) <= end:
            self.buffered -= len(self.chunks.popleft()[1])
        return far


class EchoCanceller(Playback):
    def __init__(self, rate=24000, delay_ms=None, *, policy=Policy()):
        from livekit import rtc

        super().__init__(rate)
        self.frame = rtc.AudioFrame
        self.policy = policy
        self.delay_ms = policy.aec_delay_ms if delay_ms is None else delay_ms
        self.delays = deque(maxlen=5)
        self.confidence = 0.
        self.max_lag = rate * 3 // 2
        self.last_search = -rate
        self.tap = 0
        self.direct_path = False
        self._reset_apm()
        self.detector = DoubleTalk(self.policy)
        self.reference = np.zeros(self.max_lag, np.float32)
        self.pending = np.empty(0, np.float32)
        self.render_end = 0
        self.dropped = 0
        # Share PCM, but keep the measurement clock independent of AEC
        # placement so even a switch to a shorter route is observable.
        self.sent = _RenderQueue(rate)
        self.placed = _RenderQueue(rate)

    def _placement_shift(self):
        shift = super()._placement_shift()
        # Preserve an adapted short path inside the AEC reset deadband.
        if self.direct_path and shift <= .1 * self.rate:
            return 0
        return shift

    def _reset_apm(self):
        from livekit import rtc

        self.apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=False,
                                             high_pass_filter=False, auto_gain_control=False)
        # Only the delay remaining after placement belongs in the AEC hint.
        shift = self.shift + self.tap
        hint = round((self.estimate - shift) * 1000 / self.rate) if shift else self.delay_ms
        self.apm.set_stream_delay_ms(hint)

    def feed_reference(self, reply_id, pcm, rate=24000):
        # Timestamp once at send time. Gaps and jittery playback reports
        # must never shift previously scheduled audio.
        same = reply_id == self.reply_id
        previous_shift = self.shift + self.tap
        if not same:
            self.tap = 0
            # The echo path belongs to the room and the device, not to the reply: keep the learned loss across
            # replies (a model that splits an answer into several replies otherwise restarts "cold" each time,
            # which let residual echo barge in near the end of one). Only the room tail is per reply.
            self.detector.tail = 0.
        offset = self.length if same else 0
        super().feed_reference(reply_id, pcm, rate)

        # AEC3 can retain the old delay even across long silences.
        if not same and abs(self.shift - previous_shift) > .1 * self.rate:
            self._reset_apm()
        start = max(self.client_cursor + self.shift, self.render_end) if same else self.origin
        if rate != self.rate:
            pcm = np.interp(np.arange(self.length - offset) * rate / self.rate, np.arange(len(pcm)), pcm)
        self.render_end = start + len(pcm)
        if len(pcm):
            self.sent.append(start - self.shift, pcm)
            self.placed.append(start, pcm)

    def flush(self):
        super().flush()
        cutoff = self.client_cursor + self.rate // 2
        self.sent.truncate(cutoff)
        self.placed.truncate(cutoff + self.shift)

    @property
    def chunks(self):
        return self.placed.chunks

    def _render(self, start, end):
        return self.placed.read(start, end)

    @property
    def client_cursor(self):
        # Render timestamps and playback reports include gaps in model input.
        return self.cursor + self.dropped

    def process_capture(self, mic, pad=0, *, preserve_length=False):
        """Return native output, its matching raw samples and a fallback flag."""
        pending = self.pending
        start = self.client_cursor
        end = start + len(mic)
        failed = False
        try:
            clean = self.process(mic, (start, end))
        except Exception:
            # Native processing can fail after advancing the frame buffers.
            capture = np.concatenate((pending, mic))
            size = self.rate // 100
            n = len(capture) // size * size
            clean, self.pending = capture[:n], capture[n:].copy()
            failed = True

        # Keep the partial frame for the next call. Only complete, returned
        # capture samples belong in the detector history and model clock.
        n = len(pending) + len(mic) - len(self.pending)
        if preserve_length and len(clean) != n:
            # A short shadow result must never remove client audio.
            clean = np.concatenate((pending, mic))[:n]
            failed = True
        produced = min(len(clean), n - pad)
        if produced < n:
            self.reference = self.reference[:len(self.reference) - (n - produced)]
        self.dropped += n - pad - produced
        self.cursor = end - pad - self.dropped
        raw = np.concatenate((pending, mic))[:produced] if pending.size else mic[:produced]
        return clean, raw, failed

    def process(self, mic, client_sample_range):
        """Return complete 10 ms frames, retaining a partial append for the next call."""
        start, self.cursor = client_sample_range
        start -= len(self.pending)
        mic = np.concatenate((self.pending, mic))
        size = self.rate // 100
        n = len(mic) // size * size
        self.pending = mic[n:].copy()
        far = self._render(start, start + n)
        # Keep enough for one partial second, this append and the lag search.
        history = self.reference[-(self.rate + self.max_lag):]
        self.reference = np.concatenate((history, self.sent.read(start, start + n)))
        if self.tap:
            far = self.reference[-n-self.tap:-self.tap]
        render = (far.clip(-1, 1) * 32767).astype('<i2')
        capture = (mic[:n].clip(-1, 1) * 32767).astype('<i2')
        for i in range(0, n, size):
            block = slice(i, i + size)
            self.apm.process_reverse_stream(self.frame(memoryview(render[block]), self.rate, 1, size))
            frame = self.frame(memoryview(capture[block]), self.rate, 1, size)
            self.apm.process_stream(frame)
            capture[block] = frame.data
        return capture.astype(np.float32) / 32768

    def _estimate_delay(self, raw, wide):
        # One mic second against 2.5 seconds of render. Require both a
        # prominent phase peak and broadband coherence at the candidate.
        peaks = _gcc(raw, wide)
        threshold = max(.035, 9 * np.sqrt(np.mean(peaks**2)))
        # Repeated syllables can give a slightly taller, incoherent peak.
        for _ in range(2):
            lag = int(peaks.argmax())
            if peaks[lag] < threshold:
                return
            start = self.max_lag - lag
            confidence = _msc(raw, wide[start:start + len(raw)], self.rate)
            if confidence >= .25:
                break
            width = self.rate // 100
            peaks[max(0, lag-width):lag+width] = 0
        else:
            return
        self.delays.append((lag, confidence))
        target = round(median(delay for delay, _ in self.delays))
        if not self.confidence or abs(target - self.estimate) > .04 * self.rate:
            self.estimate = target
        self.confidence = median(score for _, score in self.delays)

    def prepare_levels(self, clean, raw, remaining=0, *, observe=False):
        """Score a completed mic second, excluding subsequent buffered samples."""
        end = len(self.reference) - remaining
        wide = self.reference[end-len(clean)-self.max_lag:end]
        base = levels(clean, raw)
        passthrough = levels(raw) if observe else None
        detector = self.detector
        energy = float(np.sum(wide**2))
        loud = energy >= len(wide) * self.policy.aec_search_rms**2
        if observe and (not loud or base["raw_rms"] < self.policy.near_min_rms):
            return lambda playing: passthrough
        now = self.cursor - len(self.pending) - remaining
        if loud and now - self.last_search >= self.rate:
            self.last_search = now
            self._estimate_delay(raw, wide)
        if observe and not self.confidence:
            return lambda playing: passthrough
        base.update(echo_delay_ms=round(self.estimate * 1000 / self.rate, 3) if self.confidence else None,
                    echo_delay_confidence=round(self.confidence, 4))
        radius = self.rate // 5
        center = self.estimate if self.confidence else radius
        # Include zero when the lower edge is within one Welch hop.
        lo = 0 if center <= radius + self.rate // 50 else center - radius
        hi = min(self.max_lag, center + radius)
        ref = self.reference[end-len(clean)-hi:end-lo]
        measurements = _measure(clean, raw, ref, self.rate)
        if observe and measurements[3][0] < self.policy.near_quiet_rms**2:
            return lambda playing: passthrough
        if not self.shift and measurements[0] >= .70 and base["clean_rms"] < .18 * base["raw_rms"]:
            self.direct_path = True
        if not self.shift and not self.tap and self.estimate > .4 * self.rate:
            # Bootstrap a long first reply from render history. Only the
            # AEC read position changes. Queued samples and the detector
            # clock stay fixed until placement takes over next reply.
            self.tap = self._placement_shift()
            self._reset_apm()
            self.detector = DoubleTalk(self.policy)
        unknown_power = energy / len(raw) if loud and not self.confidence else None

        # Realtime can enqueue several seconds before Dialogue knows
        # playback state. Keep only measurements and the per-reply model.
        # Diagnostic: the reference's own level over the scored second. Near zero while a reply is audibly
        # playing means the reference is missing there (not merely misaligned).
        render_rms = round(float(np.sqrt(np.mean(wide[-len(clean):] ** 2))), 6)

        if observe:
            # The residual drives double-talk scoring, but the model gets raw PCM.
            base.update(passthrough)

        def resolve(playing):
            if not playing:
                return passthrough if observe else base
            return dict(**base, render_rms=render_rms, **detector.score(
                *measurements, unknown_power=unknown_power, observe=observe))

        return resolve

    def levels(self, clean, raw, remaining=0):
        return self.prepare_levels(clean, raw, remaining)(True)


class LinearEcho:
    """Streaming MDF for the transcription tap. All clocks are capture samples.

    Four 80 ms FIR partitions use overlap-save with a 20 ms valid suffix.
    The render history follows the send clock, like EchoCanceller.reference.
    Use the same GCC-PHAT search on shorter windows so the wire branch can
    acquire a path before the first one-second detector decision.
    """

    def __init__(self, rate=24000):
        self.n = n = rate // 50
        self.render = np.zeros(2*rate)
        self.capture = np.zeros(12*n)
        self.search_in = 6*n
        self.lag = None
        self.h = np.zeros((4, 5*n//2 + 1), complex)
        self.weights = np.exp(-np.arange(4)[:, None] / 1.3)
        self.error_ratio = 1.

    def _search(self):
        n = self.n
        y = self.capture
        wide = self.render[-(75*n + len(y)):]  # 1.5 s search plus capture
        # Pairwise sums before decimation retain odd-sample paths. Verify
        # the candidate at full rate, allowing for nearby room reflections.
        peaks = _gcc(y[::2] + y[1::2], wide[::2] + wide[1::2])
        lag = int(peaks.argmax())*2
        if peaks[lag//2] < .035:
            return
        start = 75*n - lag
        x = wide[start:start + len(y)]
        scale = np.linalg.norm(x)*np.linalg.norm(y)
        if not scale:
            return
        corr = np.correlate(np.pad(x, 100), y)
        peak = int(abs(corr).argmax())
        confidence = abs(corr[peak])/scale
        if confidence < .18:
            return

        # Preserve learned taps across small changes in the measured peak.
        if self.lag is not None and abs(lag - self.lag - n//2) <= 2*n:
            return
        self.lag = max(0, lag - n//2)
        self.h.fill(0)
        self.error_ratio = 1.
        delay = lag + 100 - peak - self.lag
        if confidence > .7 and 0 <= delay < 4*n:
            # Seed a strong direct path with its least-squares gain.
            taps = np.zeros(5*n)
            taps[delay] = corr[peak]/(x @ x)
            self.h[0] = np.fft.rfft(taps)
            self.error_ratio = .3

    def _cancel(self, fraction):
        n = self.n
        end = len(self.render) - self.lag
        history = self.render[end-17*n:end]
        if not np.any(history):
            return self.capture[-n:]
        windows = np.lib.stride_tricks.sliding_window_view(history, 5*n)
        x = np.fft.rfft(windows[::-4*n])
        predicted = np.fft.irfft((x*self.h).sum(axis=0))[-n:]
        y = self.capture[-n:]
        error = y - predicted
        raw_energy = y @ y
        residual = error @ error
        echo = predicted @ predicted
        power = (abs(x)**2*self.weights).sum(axis=0)

        # Track the residual floor quickly down and slowly up. Once locked,
        # a rise above that floor is evidence of independent speech. During
        # acquisition also bound adaptation by the available render energy.
        ratio = residual/max(raw_energy, 1e-6)
        if raw_energy > 1e-6:
            speed = .07 if ratio < self.error_ratio else .0002
            self.error_ratio += fraction*speed*(min(1., ratio) - self.error_ratio)
        locked = self.error_ratio < .16
        if locked and ratio > max(.07, 2*self.error_ratio):
            return error if residual < raw_energy else y
        if echo > 20*raw_energy:
            self.h *= .9
            return y
        if residual > 2*echo + .09*power.mean():
            return error if residual < raw_energy else y

        # Iterated normalized block LMS. Project each gradient onto the
        # causal FIR support before finding the least-squares step along it.
        # Use the updated prediction for this block but retain only a small
        # fraction of each correction in the long-lived room estimate.
        step = x.conj()*self.weights / (power + .0001*power.max() + 1e-6)
        padded = np.zeros(5*n)
        for _ in range(2 if locked else 7):
            padded[-n:] = error
            gradient = np.fft.irfft(step*np.fft.rfft(padded))
            gradient[:, -n:] = 0
            delta = np.fft.rfft(gradient)
            change = np.fft.irfft((x*delta).sum(axis=0))[-n:]
            alpha = (error @ change)/(change @ change + 1e-18)
            self.h += fraction*.02*alpha*delta
            error -= alpha*change
        return error if error @ error < raw_energy else y

    def process(self, mic, ref):
        """Return exactly this append, using only current and past samples."""
        out = mic.copy()
        for i in range(0, len(mic), self.n):
            block = slice(i, i + self.n)
            m = len(mic[block])
            self.render[:-m] = self.render[m:]
            self.render[-m:] = ref[block]
            self.capture[:-m] = self.capture[m:]
            self.capture[-m:] = mic[block]
            self.search_in -= m
            if self.search_in <= 0:
                self.search_in += 6*self.n
                if self.capture @ self.capture > .01 and np.any(self.render):
                    self._search()
            if self.lag is not None:
                # Short appends reuse left context, never pad or delay the mic.
                out[block] = self._cancel(m/self.n)[-m:]
        return out.clip(-1, 32767/32768)
