"""Cut mono PCM16 or float32 audio at the boundaries reported by Sage."""
import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    rate: int = 24000
    float32: bool = False


@dataclass(frozen=True)
class Transcript:
    utterance_id: str
    text: str
    confidence: float | None = None


class Transcriber(Protocol):
    async def transcribe(self, audio: AudioChunk, *, utterance_id: str, hints: Sequence[str]) -> Transcript:
        """Return what the listener said in one utterance."""
        ...


class ExternalTranscripts:
    """Push text on the event loop. Each read gets the latest unread revision."""

    def __init__(self):
        self._pending: dict[str, Transcript] = {}
        self._changed = asyncio.Event()

    def submit(self, transcript: Transcript) -> None:
        self._pending[transcript.utterance_id] = transcript
        self._changed.set()
        self._changed = asyncio.Event()

    async def transcribe(self, audio: AudioChunk, *, utterance_id: str, hints: Sequence[str]) -> Transcript:
        while utterance_id not in self._pending:
            await self._changed.wait()
        return self._pending.pop(utterance_id)

    async def updates(self):
        """Read all utterances and revisions in arrival order instead of polling each id."""
        while True:
            if not self._pending:
                await self._changed.wait()
            while self._pending:
                yield self._pending.pop(next(iter(self._pending)))


# What Whisper says for silence, a click or room noise (measured 21 Dec: silence -> "Thank you.",
# hiss -> "You", with no-speech probability 0.00 and better confidence than real speech, so its own
# scores cannot tell). Such a transcript is kept only when the speech detector heard enough voice.
STOCK_PHRASES = {"you", "thank you", "thanks", "thank you very much", "thank you so much", "thanks for watching",
                 "thank you for watching", "bye", "bye bye", "okay", "ok", "so", "the end", "hmm", "um", "uh"}
MIN_VOICE_MS = 150          # clear voice in an utterance below which its transcript is dropped
MIN_VOICE_MS_STOCK = 250    # ... and for a transcript that is only a stock phrase (a quick real "Bye." measured 328 ms)


def plausible_transcript(text: str, voice_ms: float) -> bool:
    """Keep a transcript? voice_ms: clear voice the speech detector heard in
    the utterance (sum of its per-second plain_ms)."""
    words = " ".join(re.sub(r"[^\w' ]+", " ", text.lower()).split())
    if not words or voice_ms < MIN_VOICE_MS:
        return False
    return not (words in STOCK_PHRASES and voice_ms < MIN_VOICE_MS_STOCK)


def without_prompt(text: str, prompt: str) -> str:
    """Remove sentences that only repeat the opening prompt: on silence or
    noise Whisper returns the prompt itself ("The assistant here is called
    Robin.", measured 21 Dec)."""
    import difflib

    plain = lambda s: " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
    given = [plain(p) for p in re.split(r"(?<=[.!?])\s+", prompt) if plain(p)]
    kept = [s for s in re.split(r"(?<=[.!?])\s+", text)
            if plain(s) and not any(difflib.SequenceMatcher(None, plain(s), g).ratio() > 0.75 for g in given)]
    return " ".join(kept).strip()


class WhisperTranscriber:
    """Load faster-whisper once. Run inference off the event loop."""

    def __init__(self, model: str, device: str = "auto", compute_type: str = "default", language: str = "en"):
        from faster_whisper import WhisperModel

        self.language = language
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    async def transcribe(self, audio: AudioChunk, *, utterance_id: str, hints: Sequence[str]) -> Transcript:
        return await asyncio.to_thread(self._decode, audio, utterance_id, hints)

    def _decode(self, audio, uid, hints):
        import numpy as np

        samples = (np.frombuffer(audio.pcm, "<f4") if audio.float32 else
                   np.frombuffer(audio.pcm, "<i2").astype(np.float32) / 32768)
        if not len(samples):
            return Transcript(uid, "")
        if audio.rate != 16000:
            if audio.rate > 16000:
                # Windowed sinc low-pass before decimation, with a transition band below 8 kHz.
                ratio = 16000 / audio.rate
                half = round(48 / ratio)
                taps = np.sinc(.94 * ratio * np.arange(-half, half + 1)) * np.blackman(2 * half + 1)
                samples = np.convolve(np.pad(samples, half, mode="edge"), taps / taps.sum(), mode="valid")
            positions = np.arange(0, len(samples), audio.rate / 16000)
            samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
        names = ", ".join(n.strip() for n in hints if n.strip())[:200]
        prompt = f"This is a meeting. The assistant here is called {names}." if names else ""
        segments, _ = self.model.transcribe(samples, language=self.language, beam_size=1, initial_prompt=prompt or None,
                                            condition_on_previous_text=False, vad_filter=False)
        text = "".join(s.text for s in segments).strip()
        return Transcript(uid, without_prompt(text, prompt) if prompt else text)


@dataclass
class Utterance:
    utterance_id: str
    audio: AudioChunk
    voice_ms: float


class UtteranceCutter:
    """Feed the PCM sent to Sage and its ordered events. Filler consumes no PCM."""

    def __init__(self, rate: int = 24000, *, float32=False):
        self.width = 4 if float32 else 2
        self.rate = rate
        self.buffer = bytearray()
        self.offset = 0
        self.consumed = 0
        self.start = self.end = None
        self.voice_ms = 0.0
        self.uid = None
        self.continuation = False

    def append(self, pcm: bytes) -> None:
        self.buffer.extend(pcm)

    def feed(self, event: dict) -> Utterance | None:
        span = event.get("client_samples")
        if event.get("type") == "sage.utterance" and event.get("source") != "text":
            if "ended_seq" not in event:
                self.uid = event.get("utterance_id")
                self.end = None
                self.continuation = False
                self.start = span[0] if span else None
                self.voice_ms = 0
            else:
                self.end = event["ended_seq"]
        if event.get("type") != "sage.unit":
            return None

        cut = None
        pre = round(.3 * self.rate)
        if self.uid and event.get("user_speaking"):
            self.voice_ms += event.get("voice_ms", 0)
            if self.start is None and span:
                self.start = span[0]
        final = self.end is not None and self.end == event.get("input_seq")
        limit = 20 * self.rate
        full = span and self.start is not None and span[1] - self.start >= limit
        if self.uid and (final or full):
            first = max(self.offset, (self.start or 0) - (0 if self.continuation else pre))
            uid = self.uid
            if final:
                stop = min(span[1], span[0] + pre) if span else self.consumed
                self.uid = None
                self.start = self.end = None
            else:
                stop = self.start + limit
                self.start = stop
                self.continuation = True
            pcm = bytes(self.buffer[self.width * (first - self.offset):self.width * (stop - self.offset)])
            cut = Utterance(uid, AudioChunk(pcm, self.rate, self.width == 4), self.voice_ms)
        if span:
            self.consumed = span[1]
            # Keep unconsumed appends, even if the client streamed ahead.
            keep = 20 * self.rate if self.uid else pre
            discard = max(0, span[1] - keep - self.offset)
            del self.buffer[:self.width * discard]
            self.offset += discard
        return cut
