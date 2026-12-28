
import numpy as np
import pytest

from voxair.fx.loudness import Loudness


def _talk(mic_db, block=4800, delay=90, strength=1.0, usual=None):
    """Syllables at the given mic levels (5 s each); the model always answers at -15 dBFS."""
    r = np.random.default_rng(0)
    n = 48000 * 5 * len(mic_db)
    beat = np.repeat((np.arange(n // 480) % 30 < 20).astype(float), 480)
    tone = np.sin(2 * np.pi * 300 * np.arange(n) / 48000) * np.sqrt(2)
    level = np.repeat(10 ** (np.array(mic_db) / 20), 48000 * 5)
    mic = tone * beat * level + r.standard_normal(n) * 10 ** (-85 / 20)
    out = np.r_[np.zeros(delay * 48), tone * beat * 10 ** (-15 / 20)][:n]
    m = Loudness(strength, delay, usual)
    y = np.concatenate([m.process(out[i:i + block], m.listen(mic[i:i + block])) for i in range(0, n, block)])
    db = 10 * np.log10(np.mean(y.reshape(len(mic_db), -1, 480)[:, 100:] ** 2, 2) + 1e-12)
    return np.percentile(db, 85, axis=1), m


@pytest.mark.parametrize("block,delay", [(4800, 110), (12000, 90)])
def test_output_follows_whisper_and_raised_voice(block, delay):
    d, _ = _talk([-35, -35, -50, -35, -31], block, delay)
    d -= d[1]
    assert abs(d[2] + 15) < 1.5 and abs(d[3]) < 1.5 and abs(d[4] - 4) < 1.5


def test_strength_zero_only_applies_the_base_level():
    d, _ = _talk([-35, -55], strength=0.0)
    assert np.allclose(d, -19, atol=.3)


def test_long_whisper_does_not_become_normal_and_saved_level_is_used_at_once():
    d, m = _talk([-35, -35] + [-52] * 12)
    assert d[-1] - d[1] < -14
    d2, _ = _talk([-52], usual=m.usual)
    assert abs(d2[0] - d[-1]) < 2
