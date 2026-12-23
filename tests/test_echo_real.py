"""Optional local iPhone replay. Never store the recording in the repository."""
import json
import os
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.echo import EchoCanceller
from sage_realtime.conditioning import ServerEchoConditioner

CASE = Path(os.environ["SAGE_ECHO_CASE"]).expanduser() if os.getenv("SAGE_ECHO_CASE") else None


def audio(name):
    with wave.open(str(CASE / name)) as stream:
        assert stream.getsampwidth() == 2 and stream.getnchannels() == 1
        data = stream.readframes(stream.getnframes())
        return np.frombuffer(data, "<i2").astype(np.float32) / 32768, stream.getframerate()


def records(name):
    return [json.loads(line) for line in (CASE / name).read_text().splitlines()]


def rms(x):
    return np.sqrt(np.mean(x**2)) + 1e-9


@unittest.skipUnless(CASE and all((CASE / name).is_file() for name in
                         ("mic-as-sent.wav", "reference.wav", "replies.jsonl", "playout.jsonl")),
                     "Set SAGE_ECHO_CASE to the private iPhone capture")
class PhoneReplay(unittest.IsolatedAsyncioTestCase):
    async def test_echo(self):
        mic, rate = audio("mic-as-sent.wav")
        ref, ref_rate = audio("reference.wav")
        self.assertEqual(rate, ref_rate)
        replies = records("replies.jsonl")
        self.assertEqual([r["reply_id"] for r in replies], ["item_7", "item_28", "item_60", "item_81"])
        starts = [round(r["start_ms"] * rate / 1000) for r in replies]
        reports = records("playout.jsonl")
        for report in reports:
            report["reply_id"] = replies[report["reply_id"] - 1]["reply_id"]
        step = rate // 10
        for use_reports in (False, True):
            aec = EchoCanceller(rate)
            conditioned = ServerEchoConditioner(rate)
            output = []
            accepted = 0
            scores = {}
            for i in range(0, len(mic), step):
                end = min(i + step, len(mic))
                for reply, start, stop in zip(replies, starts, starts[1:] + [len(ref)]):
                    # As in the probe, bound each reply to its first four seconds.
                    a, b = max(i, start), min(end, stop, start + 4*rate)
                    if a < b:
                        aec.feed_reference(reply["reply_id"], ref[a:b], rate)
                        await conditioned.feed_reply(reply["reply_id"], ref[a:b], rate)
                if use_reports:
                    for report in reports:
                        if i <= report["at_sample"] < end:
                            ok = aec.note_playback(report)
                            self.assertEqual(await conditioned.note_playback(report), ok)
                            accepted += ok
                output.append(aec.process(mic[i:end], (i, end)))
                observed, events = await conditioned.append(mic[i:end])
                np.testing.assert_array_equal(observed, output[-1])
                self.assertFalse(events)
                seconds = [resolve(True) async for _, resolve in conditioned.seconds()]
                if end % rate == 0:
                    scores[end] = aec.levels(np.concatenate(output[-10:]), mic[end-rate:end])
                    self.assertEqual(seconds, [scores[end]])
            if use_reports:
                self.assertGreater(accepted, 0)
            clean = np.concatenate(output)
            for reply, start in zip(replies, starts):
                rid = reply["reply_id"]
                # Allow 194 ms acoustic delay and 250 ms for AEC convergence.
                a = start + round(.444 * rate)
                b = a + 6 * (rate // 4)
                worst = max(map(rms, np.split(clean[a:b], 6)))
                reduction = 20 * np.log10(rms(mic[a:b]) / rms(clean[a:b]))
                print(f"{rid} reports={use_reports} {reduction:.1f} dB, worst 250 ms RMS {worst:.4f}")
                onset = [score for end, score in scores.items() if start < end <= start + 2*rate]
                detected = [score["near_end"] for score in onset]
                print([(s["coherence"], s["clean_rms"], s["residual_band"], s["margin_db"], s["near_end"]) for s in onset])
                print("near-end seconds", sum(detected), "of", len(onset))
                self.assertEqual(len(onset), 2)
                self.assertEqual(detected, [rid in ("item_60", "item_81")] * 2)
                if rid in ("item_7", "item_28"):
                    with self.subTest(reply=rid, reports=use_reports):
                        echo = [score for end, score in scores.items() if start < end <= start + 4*rate]
                        self.assertEqual(len(echo), 4)
                        self.assertFalse(any(s["near_end"] for s in echo), echo)
                        self.assertLess(worst, .015)
                        self.assertGreaterEqual(reduction, 12)


if __name__ == "__main__":
    unittest.main()
