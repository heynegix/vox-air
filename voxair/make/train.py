"""Fine-tune RVC v2's 48 kHz base voice. usage: python -m voxair.make.train ROWDIR OUTDIR STEPS

Networks, losses, batch size and optimizer are RVC's. To save memory the discriminators take turns: each one
learns, hands back its gradient on the audio, and is done before the next begins.
The result is a running average of the weights over the last few hundred steps. Single steps differ a lot in
how much they sound like the target; the average is steadily as good as the best of them.
Training can be stopped at any time and goes on from the last 250 steps.
"""
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from .. import paths  # noqa: E402
from ..convert import SYNTH  # noqa: E402
from ..nets import commons  # noqa: E402
from ..nets.synthesizer import Discriminators, Synthesizer  # noqa: E402
from .say import progress  # noqa: E402

LR, DECAY, BATCH, REAL_SHARE = 1e-4, .999875, 6, .25
HOP, SEG = 480, 17280
CALM = 10  # steps between updates of the average, which stays in system memory
ROOM = 4 * 2 ** 30  # with less free video memory the discriminators wait in system memory
half = lambda: torch.autocast("cuda", dtype=torch.float16)
_known = {}


def spectrum(y):
    w = _known.setdefault(("window", y.device), torch.hann_window(2048, device=y.device))
    y = F.pad(y[:, None], (784, 784), mode="reflect")[:, 0]
    s = torch.stft(y, 2048, HOP, 2048, w, center=False, return_complex=True)
    return torch.sqrt(s.real ** 2 + s.imag ** 2 + 2e-7)


def to_mel(s):
    if "bank" not in _known:
        from librosa.filters import mel
        _known["bank"] = torch.from_numpy(mel(sr=48000, n_fft=2048, n_mels=128, fmin=0, fmax=None)).cuda()
    return torch.log(torch.clamp(_known["bank"].to(s.dtype) @ s, min=2e-6))


def kl_loss(z_p, logs_q, m_p, logs_p, mask):
    z_p, logs_q, m_p, logs_p, mask = (q.float() for q in (z_p, logs_q, m_p, logs_p, mask))
    kl = logs_p - logs_q - .5 + .5 * (z_p - m_p) ** 2 * torch.exp(-2 * logs_p)
    return (kl * mask).sum() / mask.sum()


def load_rows(folder):
    """Real speech is certainly right, made speech only nearly, so real speech keeps a fixed share."""
    kinds = dict(real=[], made=[], mute=[])
    for f in sorted(folder.glob("*_*.npz")):
        q = np.load(f)
        x = torch.from_numpy(q["wav"])[None]
        spec = spectrum(x)[0]
        p, pf = torch.from_numpy(q["coarse"]).long(), torch.from_numpy(q["f0"]).float()
        for tag in ("clean", "rough"):
            if tag in q:
                ph = torch.from_numpy(np.repeat(q[tag], 2, axis=0)).float()
                n = min(len(ph), len(p), spec.shape[1], 900)
                if n > SEG // HOP:
                    kinds[f.name.split("_")[0]].append((ph[:n], p[:n], pf[:n], spec[:, :n], x[:, :n * HOP]))
    times = max(1, round(REAL_SHARE / (1 - REAL_SHARE) * len(kinds["made"]) / max(1, len(kinds["real"]))))
    return kinds["real"] * times + kinds["made"] + kinds["mute"] * 4


class Side:
    """Optimizer and loss scale of one network. An overflow in one must not hold back the others."""

    def __init__(self, module):
        self.m, self.p = module, list(module.parameters())
        self.opt = torch.optim.AdamW(self.p, LR, betas=(.8, .99), eps=1e-9, fused=True)
        self.scale, self.good, self.skipped = 1024.0, 0, 0

    def move(self, where):
        """Weights and optimizer memory to the GPU for this network's turn, or back."""
        for p in self.p:
            p.data = p.data.to(where, non_blocking=where == "cuda")
        for q in self.opt.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                q[k] = q[k].to(where, non_blocking=where == "cuda")

    def step(self):
        grads = [p.grad for p in self.p if p.grad is not None]
        if bool(torch.isfinite(torch.stack(torch._foreach_norm(grads, float("inf")))).all()):
            torch._foreach_div_(grads, self.scale)
            self.opt.step()
            self.good += 1
            if self.good >= 200:
                self.scale, self.good = min(65536.0, self.scale * 2), 0
        else:
            self.scale, self.good = max(1.0, self.scale / 2), 0
            self.skipped += 1
        self.opt.zero_grad(set_to_none=True)

    def state(self):
        return dict(m=self.m.state_dict(), opt=self.opt.state_dict(), scale=(self.scale, self.good, self.skipped))

    def restore(self, q):
        self.m.load_state_dict(q["m"])
        self.opt.load_state_dict(q["opt"])
        self.scale, self.good, self.skipped = q["scale"]


def to_gpu(part):
    """Pad a few clips to one length, as RVC's collate function does."""
    n = torch.tensor([len(c[0]) for c in part])
    pad = lambda k, axis: torch.stack([F.pad(c[k], [0, 0] * (c[k].ndim - 1 - axis) + [0, int(n.max()) - c[k].shape[axis]]) for c in part]).cuda()
    n = n.cuda()
    return pad(0, 0), n, pad(1, 0), pad(2, 0), pad(3, 1), n, torch.zeros(len(part), dtype=torch.long).cuda()


def main():
    folder, out, steps = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    random.seed(1234)
    clips = load_rows(folder)
    g, d = Synthesizer(**SYNTH, is_half=True), Discriminators()
    g.load_state_dict(torch.load(paths.file(paths.MAKE[0]), map_location="cpu", weights_only=True)["model"])
    d.load_state_dict(torch.load(paths.file(paths.MAKE[1]), map_location="cpu", weights_only=True)["model"])
    G, D = Side(g.float().cuda().train()), [Side(x.float().cuda().train()) for x in d.discriminators]
    sides = [G, *D]
    turns = "turns" in sys.argv[4:] or torch.cuda.mem_get_info()[0] < ROOM - torch.cuda.memory_reserved()
    calm = [p.data.cpu() for p in G.p]
    order, step, epoch, resume = [], 0, 0, out / "resume.pt"
    if resume.exists():
        q = torch.load(resume, map_location="cpu", weights_only=False)
        step, order, epoch = q["step"], q["order"], q["epoch"]
        random.setstate(q["draw"])
        torch.set_rng_state(q["torch"][0])
        torch.cuda.set_rng_state(q["torch"][1])
        for side, v in zip(sides, q["sides"]):
            side.restore(v)
        calm = q["calm"]
        del q
    print(f"{len(clips)} rows, {sum(len(c[0]) for c in clips) / 100:.0f} s, from step {step}", flush=True)
    if turns:
        for s in D:
            s.move("cpu")
        torch.cuda.empty_cache()
    print("turns" if turns else "all on the GPU", flush=True)
    first, spent, before, total = step, 0.0, time.time(), 0
    while step < steps:
        if len(order) < BATCH:
            more = list(range(len(clips)))
            random.shuffle(more)
            order += more
            epoch += 1
            for side in sides:
                for pg in side.opt.param_groups:
                    pg["lr"] = LR * DECAY ** (epoch - 1)
        batch, order = [clips[i] for i in order[:BATCH]], order[BATCH:]

        # 1. The generator speaks.
        x = to_gpu(batch)
        with half():
            fake, ids, _, mask, (z, z_p, m_p, logs_p, m_q, logs_q) = g(*x)
            target = commons.slice_segments(to_mel(x[4]), ids, SEG // HOP).float()
        real = torch.stack([c[4][:, i * HOP:i * HOP + SEG] for c, i in zip(batch, ids.tolist())]).cuda()
        voice = fake.detach()
        kl = kl_loss(z_p, logs_q, m_p, logs_p, mask)
        got = fake.detach().float().squeeze(1).requires_grad_(True)
        mel = F.l1_loss(target, to_mel(spectrum(got))) * 45
        back = torch.autograd.grad(mel * G.scale, got)[0][:, None]

        # 2. Each discriminator learns, then says how the voice should change.
        logs = []
        for s in D:
            if turns:
                s.move("cuda")
            with half():
                r, f = s.m(torch.cat([real, voice]))[0].float().chunk(2)
            loss = torch.mean((1 - r) ** 2) + torch.mean(f ** 2)
            (loss * s.scale).backward()
            s.step()
            y = voice.clone().requires_grad_(True)
            for p in s.p:
                p.requires_grad_(False)
            with half():
                with torch.no_grad():
                    fr = s.m(real)[1]
                said, fg = s.m(y)
            gen = torch.mean((1 - said.float()) ** 2)
            fm = 2 * sum(torch.mean(torch.abs(p.float() - q.float())) for p, q in zip(fr, fg))
            back += torch.autograd.grad((gen + fm) * G.scale, y)[0].float()
            for p in s.p:
                p.requires_grad_(True)
            logs.append(torch.stack([loss.detach(), gen.detach(), fm.detach()]))
            del r, f, loss, y, fr, said, fg, gen, fm
            if turns:
                s.move("cpu")

        # 3. The generator learns from both.
        torch.autograd.backward([fake, kl * G.scale], [back.to(fake.dtype), None])
        total = total + torch.stack([*torch.stack(logs).sum(0), mel.detach(), kl.detach()])
        del x, z, z_p, m_p, logs_p, m_q, logs_q, fake, voice, got, target, back, real, mel, kl, mask
        G.step()
        if step % CALM == 0:
            keep = min(.998, (1 + step) / (10 + step)) ** CALM
            torch._foreach_lerp_(calm, [p.data.cpu() for p in G.p], 1 - keep)

        step += 1
        now = time.time()
        spent, before = spent + min(30, now - before), now  # resting while somebody talks does not count
        if step % 10 == 0 or step == steps:
            progress(step / steps, f"{step} / {steps} 回 あと約{spent / (step - first) * (steps - step) / 60:.0f}分")
        if step % 100 == 0:
            print(f"step {step} {spent / (step - first):.3f} s/step scale {G.scale:.0f} skipped {G.skipped}/{sum(s.skipped for s in D)} peak {torch.cuda.max_memory_reserved() >> 20} MiB "
                  + " ".join(f"{k}={float(v):.3f}" for k, v in zip(("disc", "gen", "fm", "mel", "kl"), total / 100)), flush=True)
            total = 0
        if step % 250 == 0 and step < steps:
            torch.save(dict(step=step, order=order, epoch=epoch, draw=random.getstate(), torch=(torch.get_rng_state(), torch.cuda.get_rng_state()), sides=[s.state() for s in sides], calm=calm), out / "resume.tmp")
            (out / "resume.tmp").replace(resume)
    for p, c in zip(G.p, calm):
        p.data.copy_(c)
    save_file({k: v.half().cpu().contiguous().clone() for k, v in g.state_dict().items() if "enc_q" not in k}, out / "part")
    (out / "part").replace(out / "voice.safetensors")
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
