"""Offline replay of timestamped mono dumps. No audio or transcripts written."""
import argparse
import csv
from pathlib import Path
import sys
import time
import wave

import numpy as np
from scipy.signal import correlate
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.echo import LinearEcho

RATE = 24000


def read(path):
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(np.float32) / 32768


def lag(x, raw):
    n = min(len(x), len(raw))
    return int(correlate(x[:n], raw[:n], method='fft').argmax()) - n + 1


def replay(raw, ref):
    stage = LinearEcho(RATE)
    out = np.empty_like(raw)
    started = time.thread_time()
    for i in range(0, len(raw), 480):
        block = slice(i, i+480)
        out[block] = stage.process(raw[block], ref[block])
    return (out*32768).astype('<i2').astype(np.float32)/32768, time.thread_time() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True, help='CSV with run, start, end (seconds), user (boolean)')
    parser.add_argument('dirs', nargs='+', type=Path)
    parser.add_argument('--words', action='store_true', help='Print anonymous per-word scores with times')
    args = parser.parse_args()
    labels = {}
    with args.labels.open() as f:
        for row in csv.DictReader(f):
            labels.setdefault(row['run'], []).append(row)
    rows, checks = [], []
    paths = sorted({p.parent for root in args.dirs for p in root.rglob('mic-as-sent.wav')})
    if not paths:
        parser.error('No microphone dumps found')
    for path in paths:
        key = path.parents[1].name[0] + path.parent.name[1:]
        raw, old, ref = [read(path / (f + '.wav')) for f in ('mic-as-sent', 'stt-input', 'reference')]
        ref = np.pad(ref, (0, max(0, len(raw)-len(ref))))
        linear, cpu = replay(raw, ref[:len(raw)])
        checks.append((lag(old, raw), lag(linear, raw), cpu, len(raw)/RATE))
        # Reproduce the fixed advance and common support of the label study.
        # New output always uses unshifted client samples.
        n = min(len(raw), len(old)) - 220
        signals = np.stack([raw[:n], old[220:220+n], linear[:n]]).astype(float)
        for word in labels[key]:
            a, b = [round(float(word[k])*RATE) for k in ('start', 'end')]
            db = 10*np.log10(np.maximum(1e-12, np.mean(signals[:, a:b]**2, axis=1)))
            rows.append((word['user'].lower() == 'true', *(db[1:] - db[0])))
            if args.words:
                print(key, a, b, 'USER' if rows[-1][0] else 'ECHO', *np.round(rows[-1][1:], 3))
    user, old, linear = np.array(rows).T
    mask = user.astype(bool)
    for name, values in [('aec3', old), ('linear', linear)]:
        for label, group in [('USER', mask), ('ECHO', ~mask)]:
            if group.any():
                print(name, label, group.sum(), np.percentile(values[group], [0, 10, 50, 90, 100]).round(2))
        u = mask.sum()
        if 0 < u < len(mask):
            print('AUC', round(float((rankdata(values)[mask].sum() - u*(u+1)/2)/(u*(len(mask)-u))), 4))
    a, b, cpu, seconds = np.array(checks).T
    print(f'{len(paths)} runs, lag in samples: AEC3 {a.min():g}..{a.max():g}, linear {b.min():g}..{b.max():g}')
    print(f'Linear CPU: {100*cpu.sum()/seconds.sum():.2f}% of one core, max run {100*max(cpu/seconds):.2f}%')


if __name__ == '__main__':
    main()
