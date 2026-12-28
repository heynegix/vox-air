import numpy as np
import torch

from voxair.index import VoiceIndex


def test_same_neighbours_as_a_full_scan():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(4000, 40)) @ rng.normal(size=(40, 768)) + rng.normal(size=(4000, 768)) * .5
    base = base.astype("f")
    for q in (base[:20] + rng.normal(size=(20, 768)).astype("f"), rng.normal(size=(5, 768)).astype("f") * 8):
        d, i = VoiceIndex(base, torch.device("cpu")).search(q, 8)
        full = np.square(q[:, None].astype(np.float64) - base[None]).sum(-1)
        assert np.array_equal(i, np.argsort(full, 1)[:, :8])
        assert np.allclose(d, np.sort(full, 1)[:, :8], rtol=1e-4)


def test_blend_of_a_known_vector_is_that_vector():
    x = np.random.default_rng(1).standard_normal((100, 768)).astype("f")
    y = VoiceIndex(x, torch.device("cpu")).blend(torch.from_numpy(x[:3]))
    assert np.allclose(y.numpy(), x[:3], atol=1e-3)
