import time
import numpy as np
from voxair.fx.smooth import AHEAD, PitchSmoother


def run(x, size=12000, depth=.5):
    s = PitchSmoother(depth)
    return np.concatenate([s.process(b) for b in np.split(x, len(x) // size)])


def voice(n, f0=200., sweep=0.):
    f = f0 * 2 ** (sweep * np.arange(n) / 48000)
    p = 2 * np.pi * np.cumsum(f) / 48000
    return sum(np.sin(k * p) / k for k in range(1, 20)) * .1


def test_noise_between_harmonics_falls_and_voice_stays():
    n = 48000
    v, e = voice(n), np.random.default_rng(0).standard_normal(n) * .01
    y = run(v + e)
    a, b = v[4800:-AHEAD - 4800], y[4800 + AHEAD:-4800]
    assert 20 * np.log10(e.std() / (b - a).std()) > 3
    assert abs(20 * np.log10(b.std() / a.std())) < .1


def test_gliding_pitch_keeps_level():
    v = voice(48000, 180., 1.)
    y = run(v)
    assert abs(20 * np.log10(y[4800 + AHEAD:].std() / v[4800:-AHEAD].std())) < .5


def test_block_size_does_not_change_the_result():
    x = voice(48000, 210., .5) + np.random.default_rng(1).standard_normal(48000) * .02
    x[20000:26000] = np.random.default_rng(2).standard_normal(6000) * .05
    assert np.abs(run(x, 12000) - run(x, 2400)).max() < 1e-6


def test_silence_noise_and_speed():
    assert np.abs(run(np.zeros(24000))).max() == 0
    e = np.random.default_rng(3).standard_normal(48000) * .1
    y = run(e)
    assert abs(20 * np.log10(y[AHEAD:].std() / e[:-AHEAD].std())) < .5
    s = PitchSmoother()
    t = time.perf_counter()
    for b in np.split(e, 4):
        s.process(b)
    assert (time.perf_counter() - t) / 4 < .05
