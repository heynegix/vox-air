"""How much two recordings sound like the same person (CAMPPlus speaker embedding, CPU)."""
import numpy as np
from scipy.signal import resample_poly

from .. import paths
from . import audio


class Speaker:
    def __init__(self):
        import torch
        from ..nets.campplus.DTDNN import CAMPPlus
        self.m = CAMPPlus(feat_dim=80, embedding_size=192)
        self.m.load_state_dict(torch.load(paths.file(paths.CHECK[0]), map_location="cpu", weights_only=True))
        self.m.eval()

    def __call__(self, x16):
        import torch
        from torchaudio.compliance.kaldi import fbank
        f = fbank(torch.from_numpy(np.asarray(x16, "f"))[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        with torch.no_grad():
            e = self.m((f - f.mean(0, keepdim=True))[None])[0].numpy()
        return e / np.linalg.norm(e)

    def pieces(self, x, on=None, seconds=4.0):
        """One embedding per `seconds` of speech, taken in order."""
        on = audio.speech(x) if on is None else on
        s = resample_poly(x[:len(on) * audio.H].reshape(-1, audio.H)[on].reshape(-1), 1, 3).astype("f")
        n = int(seconds * 16000)
        return np.array([self(s[i:i + n]) for i in range(0, max(1, len(s) - n + 1), n)])


def alike(a, b):
    """Cosine between the mean embeddings of two sets of pieces."""
    a, b = a.mean(0), b.mean(0)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def second_speaker(E):
    """Split the pieces in two groups; a second person makes two compact, distant groups.
    Returns (share of the smaller group, similarity between the groups)."""
    if len(E) < 6:
        return 0.0, 1.0
    S = E @ E.T
    i, j = np.unravel_index(S.argmin(), S.shape)
    lab = S[:, i] > S[:, j]
    for _ in range(20):
        a, b = E[lab].mean(0), E[~lab].mean(0)
        new = E @ (a / np.linalg.norm(a)) > E @ (b / np.linalg.norm(b))
        if new.all() or not new.any() or (new == lab).all():
            break
        lab = new
    return float(min(lab.mean(), 1 - lab.mean())), alike(E[lab], E[~lab])
