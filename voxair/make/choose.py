"""Let every saved stage of the training speak, and keep the one that sounds most like the real voice.

usage: python -m voxair.make.choose WORKDIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .. import convert
from ..library import write
from . import audio
from .say import progress
from .speaker import Speaker, alike


def median_pitch(x, s):
    low = s.down(torch.from_numpy(x[:60 * audio.SR]).to(s.device))
    f0 = s.pitch(low, s.graphs)
    return float(np.median(np.log2(f0[f0 > 0]))) if (f0 > 0).sum() > 50 else None


def main():
    work = Path(sys.argv[1])
    s = convert.Shared(graphs=False)
    target = float(np.median(np.load(work / "rows" / "pitch.npy")))
    me = audio.read(work / "me.wav")
    mine = median_pitch(me, s)
    pitch = int(np.clip(round(12 * (target - mine)), -24, 24)) if mine else 0
    folder = work / "voice"
    folder.mkdir(exist_ok=True)
    np.save(folder / "index.npy", np.load(work / "rows" / "index.npy"))
    write(folder / "voice.json", dict(pitch=pitch))
    spk = Speaker()
    # Judged on real speech; for long recordings on a part that was never trained on.
    held = audio.read(work / "voice.wav")
    cut = json.loads((work / "plan.json").read_text())["held_from"]
    real = spk.pieces(held[int(cut * audio.SR):])
    source = me[:20 * audio.SR]
    stages = sorted((work / "train").glob("step_*.safetensors"))
    found = []
    for k, f in enumerate(stages):
        progress(k / len(stages), f"{k + 1} / {len(stages)}")
        (folder / "model.safetensors").write_bytes(f.read_bytes())
        e = convert.Engine(s, convert.Voice(folder, s), convert.TIMINGS["fast"])
        y = convert.convert_file(e, source, "clean")
        found.append((alike(spk.pieces(y), real), f, y))
        print(f.name, "likeness %.3f" % found[-1][0], flush=True)
    # Likeness moves by about .01 from run to run; among equals the later stage has the cleaner sound.
    top = max(q[0] for q in found)
    like, best, y = [q for q in found if q[0] >= top - .01][-1]
    (folder / "model.safetensors").write_bytes(best.read_bytes())
    sf.write(folder / "sample.wav", y * min(1, .9 / np.abs(y).max()), audio.SR)
    job = json.loads((work / "job.json").read_text(encoding="utf-8"))
    write(folder / "voice.json", dict(id=job["id"], name=job["name"], created=job["created"], pitch=pitch, auto=pitch, likeness=round(like, 3), stage=best.stem))


if __name__ == "__main__":
    main()
