"""CPU convergence and double-talk checks on independent inputs."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import correlate, fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.echo import LinearEcho

RATE = 24000


def test_linear_echo():
    rng = np.random.default_rng(50)
    far = rng.normal(0, .06, 10*RATE).astype(np.float32)
    near = rng.normal(0, .06, len(far)).astype(np.float32)
    start = 6*RATE
    near[:start] = 0
    # Odd-sample transport delay followed by early reflections and a late tap.
    h = np.zeros(7400)
    h[[0, 391, 2011, 7200]] = [.7, .28, -.15, .06]
    h += rng.normal(0, .012, len(h))*np.exp(-np.arange(len(h))/1500)
    echo = np.pad(fftconvolve(far, h), (3601, 0))[:len(far)].astype(np.float32)
    mic = near + echo
    stage = LinearEcho(RATE)
    clean = np.concatenate([stage.process(mic[i:i+480], far[i:i+480]) for i in range(0, len(mic), 480)])
    steady = slice(3*RATE, start)
    erle = 20*np.log10(np.linalg.norm(echo[steady])/np.linalg.norm(clean[steady]))
    gain = 20*np.log10((clean @ near)/(near @ near))
    level = 20*np.log10(np.linalg.norm(clean[start:])/np.linalg.norm(near))
    assert erle > 20, erle
    assert abs(gain) < 1 and abs(level) < 2, (gain, level)
    assert correlate(clean, near).argmax() == len(near)-1
    print(f'ERLE {erle:.1f} dB, near gain {gain:.2f} dB, double-talk level {level:.2f} dB')


def test_speech():
    from acoustics import speech

    far = speech("charcoal", 8)
    near = speech("bread", 8)
    start = 4*RATE
    near[:start] = 0
    echo = .6*np.roll(far, 4501) + .18*np.roll(far, 5103)
    echo[:5103] = 0
    mic = near + echo
    # Short appends exercise overlapping left context.
    stage = LinearEcho(RATE)
    clean = np.concatenate([stage.process(mic[i:i+240], far[i:i+240]) for i in range(0, len(mic), 240)])
    steady = slice(2*RATE, start)
    erle = 20*np.log10(np.linalg.norm(echo[steady])/np.linalg.norm(clean[steady]))
    gain = 20*np.log10((clean @ near)/(near @ near))
    assert erle > 15, erle
    assert abs(gain) < 1, gain
    print(f'Speech ERLE {erle:.1f} dB, near gain {gain:.2f} dB')


if __name__ == '__main__':
    test_linear_echo()
    test_speech()
