"""Input gate: is there speech in this second of microphone audio?

The model was trained on clean input. A second of room noise is not silence to
it, and feeding noise changes how it behaves (it starts ignoring questions).
So a whole second with no speech in it is replaced by exact silence before
the model hears it; a second with any speech is passed through untouched —
never partly edited, never amplified.

The speech detector is Silero VAD (a small recurrent network, MIT licence,
shipped as an ONNX file and run on the CPU). It is asked twice per second of
audio: once on the audio as it is and once on a louder copy, so quiet speech
is not thrown away. A second counts as speech when either pass is very sure
at some point (probability ≥ 0.85) or sees speech for ≥ 96 ms in a row.

Same rule and thresholds as the original demo's input filter, so the two can
be compared decision for decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GateResult:
    audio: np.ndarray            # what the model should hear (the input, or zeros)
    speech: bool
    probability: float           # the detector's highest probability (louder pass)
    longest_ms: float
    plain_probability: float = 0.0   # the same two figures at the level the audio actually has:
    plain_ms: float = 0.0            # a voice that is clearly there, not one that had to be amplified to be found


class InputGate:
    def __init__(self, model_file: str, *, probability: float = 0.3, min_speech_ms: float = 96, strong_probability: float = 0.85, gain: float = 10.0):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = onnxruntime.InferenceSession(model_file, sess_options=options, providers=["CPUExecutionProvider"])
        self.probability, self.min_speech_ms, self.strong_probability, self.gain = probability, min_speech_ms, strong_probability, gain

    def _evidence(self, waveform: np.ndarray, gain: float) -> tuple[float, float]:
        """(highest probability, longest run of speech in ms) over 32 ms frames.
        The detector's memory starts empty for every second, so speech in the
        previous second cannot make steady background noise count as speech."""
        memory = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros(64, dtype=np.float32)
        highest, run_ms, longest_ms = 0.0, 0.0, 0.0
        for offset in range(0, len(waveform), 512):
            frame = waveform[offset : offset + 512] * gain
            duration_ms = len(frame) / 16
            frame = np.pad(frame, (0, 512 - len(frame)))
            score, memory = self.model.run(None, dict(input=np.concatenate([context, frame])[None, :], state=memory, sr=np.array(16000, dtype=np.int64)))
            score = float(score.item())
            highest = max(highest, score)
            run_ms = run_ms + duration_ms if score >= self.probability else 0.0
            longest_ms = max(longest_ms, run_ms)
            context = frame[-64:]
        return highest, longest_ms

    def __call__(self, waveform: np.ndarray) -> GateResult:
        waveform = np.asarray(waveform, dtype=np.float32)
        plain = self._evidence(waveform, 1.0)
        loud = self._evidence(waveform, self.gain)
        speech = any(p >= self.strong_probability or ms >= self.min_speech_ms for p, ms in (plain, loud))
        return GateResult(audio=waveform.copy() if speech else np.zeros_like(waveform), speech=speech, probability=loud[0], longest_ms=max(plain[1], loud[1]),
                          plain_probability=plain[0], plain_ms=plain[1])
