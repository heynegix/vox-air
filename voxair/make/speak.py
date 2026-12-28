"""Read lines aloud in the voice of a short clip with VoxCPM2, in about 2.7 GB of GPU memory.

usage: python -m voxair.make.speak REF.wav REF_TEXT OUTDIR COUNT continue|plain [SHARE/SHARES]
With enough free memory several readers share the lines: one reader keeps the GPU only a third busy.
`continue` goes on from the reference and its transcript, which copies best; `plain` uses the sound only.
Linear weights are kept as 8-bit integers and expanded while used; the audio codec runs on the CPU.
"""
import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .. import paths
from .say import progress


class Packed(nn.Module):
    """Linear layer stored as one signed byte per weight."""

    def __init__(self, m):
        super().__init__()
        w = m.weight.data
        self.dtype, self.bias = w.dtype, m.bias
        w = w.float()
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        self.register_buffer("q", (w / s).round().to(torch.int8), persistent=False)
        self.register_buffer("s", s.to(self.dtype), persistent=False)

    @property
    def weight(self):
        return self.q.to(self.dtype) * self.s

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def pack(module):
    for name, c in list(module.named_children()):
        if type(c) is nn.Linear and c.weight.numel() > 1 << 18:
            setattr(module, name, Packed(c))
        else:
            pack(c)


def cpu_codec(t):
    """Encode and decode audio in system memory; only its small latents cross over."""
    v = t.audio_vae.cpu()
    enc, dec = v.encode, v.decode
    cpu = lambda a: a.float().cpu() if torch.is_tensor(a) and a.is_floating_point() else (a.cpu() if torch.is_tensor(a) else a)
    known = {}  # the reference is the same for every line

    def encode(x, sr):
        key = (x.shape, float(x.float().abs().sum()))
        if key not in known:
            known[key] = enc(cpu(x), sr)
        return known[key].to(t.device)
    v.encode = encode
    v.decode = lambda *a, **k: dec(*map(cpu, a), **{i: cpu(j) for i, j in k.items()})


def load():
    from voxcpm import VoxCPM
    # Load in system memory, shrink, then move: the full weights never touch the GPU.
    avail = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        m = VoxCPM.from_pretrained(paths.folder(paths.VOXCPM), load_denoiser=False, optimize=False)
    finally:
        torch.cuda.is_available = avail
    t = m.tts_model
    for part in (t.base_lm, t.residual_lm, t.feat_encoder, t.feat_decoder):
        part.to(torch.bfloat16)
        pack(part)
    vae, t.audio_vae = t.audio_vae, None
    t.to(device="cuda", dtype=torch.bfloat16)
    t.audio_vae, t.device = vae, "cuda"
    t.config.device, t.config.dtype = "cuda", "bfloat16"
    t.config.max_length = min(t.config.max_length, 2048)
    for lm in (t.base_lm, t.residual_lm):
        lm.setup_cache(1, t.config.max_length, "cuda", torch.bfloat16)
    cpu_codec(t)
    return m


def readers(lines):
    """How many readers fit, with a reserve for whatever else is running."""
    gpu = (torch.cuda.mem_get_info()[0] / 2 ** 30 - 1) / 3.1
    ram = (psutil.virtual_memory().available / 2 ** 30 - 2) / 6
    return max(1, min(3, int(gpu), int(ram), (os.cpu_count() or 2) // 2, lines // 6))


def main():
    ref, text, out, count, mode = sys.argv[1:6]
    out, count = Path(out), int(count)
    out.mkdir(parents=True, exist_ok=True)
    lines = [l for l in paths.LINES.read_text(encoding="utf-8").split("\n") if l.strip()][:count]
    missing = lambda: [i for i in range(len(lines)) if not (out / f"{i}.wav").exists()]
    todo, helpers = missing(), []
    if not todo:
        return
    if len(sys.argv) > 6:
        k, n = map(int, sys.argv[6].split("/"))
        mine = todo[k::n]
    else:
        n = readers(len(todo))
        print("readers", n, flush=True)
        helpers = [subprocess.Popen([sys.executable, "-u", "-m", "voxair.make.speak", *sys.argv[1:6], f"{k}/{n}"], cwd=paths.ROOT) for k in range(1, n)]
        mine = todo[::n]
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2 // n))  # the audio codec works on the CPU
    m = load()
    known = {} if mode == "plain" else dict(prompt_wav_path=ref, prompt_text=Path(text).read_text(encoding="utf-8").strip())

    def read(i):
        if len(sys.argv) <= 6:
            done = len(lines) - len(missing())
            progress(done / len(lines), f"{done + 1} / {len(lines)} 文")
        torch.manual_seed(i)
        with contextlib.redirect_stderr(io.StringIO()):
            y = np.asarray(m.generate(text=lines[i], reference_wav_path=ref, **known), "f").squeeze()
        part = out / f"{i}.part"
        sf.write(part, y, m.tts_model.sample_rate, format="WAV")
        part.replace(out / f"{i}.wav")

    for i in mine:
        read(i)
    for p in helpers:
        p.wait()
    if len(sys.argv) <= 6:
        for i in missing():  # a helper that ran out of memory leaves its lines to this one
            read(i)
    print("peak MiB", torch.cuda.max_memory_reserved() >> 20)


if __name__ == "__main__":
    main()
