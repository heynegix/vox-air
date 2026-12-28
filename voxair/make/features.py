"""Clips to training rows: content features, pitch and audio. usage: python -m voxair.make.features CLIPS.npz OUTDIR

Every clip gives two rows with the same clean target. In the second the features come from a copy with
steady noise, which teaches the model to answer noise with silence.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from ..convert import Shared, coarse, fill
from .audio import H, colored_noise
from .say import progress


def content(s, x16):
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(x16, "f"))[None].to(s.device)
        return s.hubert(x.half() if s.half else x)[0].float().cpu().numpy()


def main():
    clips = np.load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    s, rng = Shared(graphs=False), np.random.default_rng(0)
    vectors, pitches, names = [], [], sorted(clips.files, key=lambda n: int(n.split("_")[1]))
    for k, name in enumerate(names):
        progress(k / len(names))
        c = clips[name]
        c = c * (.675 / max(1e-4, np.abs(c).max()))
        low = resample_poly(c, 1, 3).astype("f")
        f0 = s.pitch(torch.from_numpy(low).to(s.device), s.graphs)
        if (f0 > 0).mean() < .05:
            continue
        pitches.append(np.log2(f0[f0 > 0]))
        f0 = fill(f0)
        loud = np.sqrt(np.percentile(np.mean(c[:len(c) // H * H].reshape(-1, H) ** 2, 1), 95))
        noisy = c + colored_noise(len(c), rng) * loud * 10 ** (-rng.uniform(22, 45) / 20)
        clean, rough = content(s, low), content(s, resample_poly(noisy, 1, 3))
        vectors.append(clean)
        np.savez(out / f"{name}.npz", clean=clean, rough=rough, f0=f0.astype("f"), coarse=coarse(torch.from_numpy(f0).float()).numpy(), wav=c.astype("f"))
    quiet = np.zeros(3 * 48000, "f")
    np.savez(out / "mute_0.npz", clean=content(s, quiet[::3]), f0=np.zeros(301, "f"), coarse=np.ones(301, int), wav=quiet)
    np.save(out / "index.npy", np.vstack(vectors).astype(np.float16))
    np.save(out / "pitch.npy", np.concatenate(pitches))


if __name__ == "__main__":
    main()
