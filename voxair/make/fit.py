"""Set the pitch between the two people and make the sample. usage: python -m voxair.make.fit WORKDIR"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .. import convert
from ..library import write
from . import audio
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
    (folder / "model.safetensors").write_bytes((work / "train" / "voice.safetensors").read_bytes())
    e = convert.Engine(s, convert.Voice(folder, s), convert.TIMINGS["fast"])
    y = convert.convert_file(e, me[:20 * audio.SR], "clean")
    sf.write(folder / "sample.wav", y * min(1, .9 / np.abs(y).max()), audio.SR)
    # Judged on real speech; for long recordings on a part that was never trained on.
    held = audio.read(work / "voice.wav")
    spk, cut = Speaker(), json.loads((work / "plan.json").read_text())["held_from"]
    like = alike(spk.pieces(y), spk.pieces(held[int(cut * audio.SR):]))
    print("likeness %.3f" % like, flush=True)
    job = json.loads((work / "job.json").read_text(encoding="utf-8"))
    write(folder / "voice.json", dict(id=job["id"], name=job["name"], created=job["created"], pitch=pitch, auto=pitch, likeness=round(like, 3)))


if __name__ == "__main__":
    main()
