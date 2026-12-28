
import pytest

torch = pytest.importorskip("torch")
from voxair.fx.lively import Lively


def _voice(n=3000):
    t = torch.arange(n) / 100
    f = 200 * torch.exp2(3 * torch.sin(t * 5) / 12)
    f[::10] = 0
    return f


def test_ratio_one_changes_nothing():
    f = _voice()
    assert torch.equal(Lively(1.0).process(f, 25), f)


def test_movement_grows_and_average_and_unvoiced_frames_stay():
    f, m = _voice(), Lively(1.3)
    out = torch.cat([m.process(f[i:i + 25], 25) for i in range(0, len(f), 25)])
    v = f > 0
    assert torch.equal(out > 0, v)
    a, b = 12 * torch.log2(f[v][1500:]), 12 * torch.log2(out[v][1500:])
    assert 1.22 < b.std() / a.std() < 1.32
    assert abs(b.mean() - a.mean()) < .3


def test_wild_values_stay_bounded_and_average_follows_a_new_speaker():
    m = Lively(1.5)
    for _ in range(200):
        m.process(torch.full((25,), 120.0), 25)
    assert abs(m.center - 12 * torch.log2(torch.tensor(120.0)).item()) < .3
    hi = m.process(torch.tensor([1000.0]), 0 + 1)
    assert 120 < hi.item() < 120 * 2 ** (17 / 12)
