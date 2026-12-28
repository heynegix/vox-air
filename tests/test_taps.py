
import numpy as np
import pytest

from voxair.fx.taps import Taps

SR = 48000


def run(x, voice=None, block=4800, delay=100):
    t = Taps(delay)
    voice = np.zeros_like(x) if voice is None else voice
    y = [t.process(x[i:i + block].astype("f"), voice[i:i + block].astype("f")) for i in range(0, len(x), block)]
    return t.count, np.concatenate(y)


def click(x, at, level=.3, seed=0):
    n = 2400
    x[at:at + n] += level * np.random.default_rng(seed).standard_normal(n) * np.exp(-np.arange(n) / 240)


def voice(n, hz=130):
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 30)) * .1


@pytest.mark.parametrize("block,delay", [(4800, 110), (12000, 90)])
def test_lone_clicks_pass_in_time(block, delay):
    x = np.random.default_rng(1).standard_normal(SR * 3) * 1e-4
    for k in (1, 2):
        click(x, SR * k, seed=k)
    n, y = run(x, block=block, delay=delay)
    assert n == 2
    first = np.flatnonzero(np.abs(y) > .02)[0]
    assert abs(first - SR - delay * 48) < 480          # lined up with the converted voice
    a, b = np.sqrt(np.mean(x[SR:SR + 1200] ** 2)), np.sqrt(np.mean(y[SR + delay * 48:SR + delay * 48 + 1200] ** 2))
    assert .5 < b / a < 2


def test_voice_never_passes():
    x = np.zeros(SR * 3)
    x[SR:SR * 2] = voice(SR)
    n, y = run(x)
    assert n == 0 and not y.any()


def test_click_next_to_voice_is_dropped():
    x = np.zeros(SR * 3)
    x[SR:SR * 2] = voice(SR)
    click(x, SR - 1920)       # 40 ms before a word: could be a consonant
    click(x, SR + 9600)       # inside
    click(x, SR * 2 + 4800)   # 100 ms after
    assert run(x)[0] == 0


def test_output_is_not_the_microphone():
    x = np.zeros(SR * 2)
    click(x, SR, seed=5)
    n, y = run(x)
    assert n == 1
    a, b = x[SR:SR + 1200], y[SR + 4800:SR + 6000]
    best = max(abs(np.corrcoef(a, np.roll(b, k))[0, 1]) for k in range(-200, 200))
    assert best < .3


def test_voice_track_untouched_without_knocks():
    v = voice(SR * 2)
    _, y = run(np.zeros(SR * 2), v)
    assert np.allclose(y, v, atol=1e-6)


@pytest.mark.parametrize("block,delay", [(4800, 110), (12000, 90)])
def test_any_position_inside_a_block(block, delay):
    for k in range(0, block, block // 10):
        x = np.random.default_rng(1).standard_normal(SR * 2) * 1e-4
        click(x, SR + k + 7, seed=3)
        assert run(x, block=block, delay=delay)[0] == 1, k


def test_lift_raises_knocks_but_never_clips():
    x = np.zeros(SR * 2)
    click(x, SR, level=.02, seed=4)
    a, b, c = (np.concatenate([t.process(x[i:i + 4800].astype("f"), np.zeros(4800, "f"), d) for i in range(0, len(x), 4800)])
               for t, d in ((Taps(100, seed=1), 0), (Taps(100, seed=1), 12), (Taps(100, seed=1), 40)))
    assert 3 < np.abs(b).max() / np.abs(a).max() < 4.2
    assert np.abs(c).max() <= .5
