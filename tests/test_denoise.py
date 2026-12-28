import numpy as np
from voxair.fx.denoise import DELAY, ModelDenoiser, OutputGate, noise_print

rng = np.random.default_rng(0)
SR = 48000


def run(d, x, n):
    return np.concatenate([d.process(x[i:i + n]) for i in range(0, len(x) // n * n, n)])


def test_no_noise_is_transparent_after_15_ms():
    x = rng.normal(size=SR).astype("f") * .1
    y = run(ModelDenoiser(np.zeros(481)), x, 12000)
    assert DELAY == 720 and np.abs(y[DELAY + 960:] - x[960:-DELAY]).max() < 1e-4


def test_block_size_does_not_matter():
    x = rng.normal(size=SR).astype("f") * .01
    p = noise_print(rng.normal(size=SR * 2) * .01)
    assert np.abs(run(ModelDenoiser(p), x, 12000) - run(ModelDenoiser(p), x, 2400)).max() < 1e-6


def test_hiss_drops_and_voice_stays():
    hiss = rng.normal(size=SR * 2).astype("f") * .006
    p = noise_print(rng.normal(size=SR * 2) * .006)
    tone = sum(np.sin(2 * np.pi * 220 * k * np.arange(SR * 2) / SR) / k for k in range(1, 20)).astype("f") * .1
    q = run(ModelDenoiser(p, 1.5, -24), hiss, 12000)[SR // 2:]
    assert 20 * np.log10(q.std() / hiss.std()) < -18
    y = run(ModelDenoiser(p, 1.5, -24), tone + hiss, 12000)
    err = y[DELAY + SR // 2:] - tone[SR // 2:-DELAY]
    assert err.std() < hiss.std() and abs(20 * np.log10(y[SR // 2:].std() / tone.std())) < .1


def test_gate_opens_before_the_word_even_across_blocks():
    g = OutputGate()
    ones = np.ones(12000, "f")
    a, b = np.zeros(25, bool), np.zeros(25, bool)
    a[22:] = True  # word at 220 ms of block one; heard from 60 ms into block two
    b[:5] = True
    y = np.concatenate([g.process(ones, a), g.process(ones, b), g.process(ones, np.zeros(25, bool))])
    start, end = int(.31 * SR), int(.39 * SR)
    assert y[:int(.24 * SR)].max() < .004
    assert np.all(y[start - 2400:end] > .999)
    assert y[int(.65 * SR):].max() < .004


def test_known_future_gives_the_same_sound_without_delay():
    from voxair.fx.smooth import PitchSmoother
    t = np.arange(SR * 2) / SR
    x = (sum(np.sin(2 * np.pi * 210 * k * t + .3 * np.sin(5 * t)) / k for k in range(1, 15)) * .1
         + rng.normal(size=len(t)) * .004).astype("f")
    p = noise_print(rng.normal(size=SR * 2) * .004)
    n = 4800
    a, b, s, z = ModelDenoiser(p, 1.5), ModelDenoiser(p, 1.5), PitchSmoother(.3), PitchSmoother(.3)
    slow, fast = [], []
    for i in range(0, len(x) - n - 1200 + 1, n):
        slow.append(s.process(a.process(x[i:i + n])))
        y = b.process(x[i:i + n], x[i + n:i + n + 1200])
        assert len(y) == n + 480
        fast.append(z.process(y[:n], y[n:]))
    slow, fast = np.concatenate(slow)[DELAY + 480:], np.concatenate(fast)[:-DELAY - 480]
    assert np.abs(slow - fast)[SR // 4:].max() < 2e-3 and fast.std() > .05


def _gate(block, delay=90, threshold=-35.0):
    from voxair.fx.denoise import NoiseGate
    x = np.full(480 * 200, 10 ** (-50 / 20))
    x[480 * 80:480 * 110] = .1  # a 300 ms word
    x[480 * 20:480 * 21] = .1   # a click
    lag = 48 * delay
    y = np.r_[np.zeros(lag), x][:len(x)]  # the voice leaves the model `delay` later
    g, out = NoiseGate(threshold, delay), []
    for i in range(0, len(x), block):
        out.append(g.process(y[i:i + block], g.listen(x[i:i + block])))
    return y, np.concatenate(out), lag


def test_noise_gate_is_silent_below_the_line_and_keeps_the_whole_word():
    for block, delay in ((12000, 90), (4800, 110)):
        y, out, lag = _gate(block, delay)
        a, b = 480 * 80 + lag, 480 * 110 + lag
        assert np.array_equal(out[a - 480 * 4:b + 480 * 20], y[a - 480 * 4:b + 480 * 20].astype(np.float32))
        assert not out[:a - 480 * 9].any()  # noise and the lone click
        assert not out[b + 480 * 40:].any()


def test_noise_gate_does_not_depend_on_block_size():
    assert np.array_equal(_gate(12000)[1], _gate(4800)[1])
