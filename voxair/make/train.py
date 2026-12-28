"""Fine-tune RVC v2's 48 kHz base voice. usage: python -m voxair.make.train ROWDIR OUTDIR STEPS fast|small

Networks, losses, batch size and optimizer are RVC's. What differs is where things live:
- a batch is processed a few clips at a time and the gradients are added up before the step;
- the generator never works together with the discriminators, and those take turns. The gradient that
  reaches the generator through them is kept in between;
- with `small`, weights at rest, gradient sums and the optimizer's memory stay in system memory.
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

LR, DECAY, SAVES, REAL_SHARE = 1e-4, .999875, 4, .25
HOP, SEG = 480, 17280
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


class Host:
    """A module whose weights rest in system memory and visit the GPU on demand, or simply stay there."""

    def __init__(self, module, stay):
        self.m, self.stay = module, stay
        self.p = list(module.parameters())
        self.home = [q.data.float().cuda() if stay else q.data.float().pin_memory() for q in self.p]
        self.sum = [torch.zeros_like(h) for h in self.home]
        for q, h in zip(self.p, self.home):
            q.data = h
        for b in module.buffers():
            b.data = b.data.cuda()

    def load(self, grad):
        for q, h in zip(self.p, self.home):
            q.data = h if self.stay else h.cuda(non_blocking=True)
            q.requires_grad_(grad)
        return self.m

    def unload(self):
        got = [(s, q.grad.float() if self.stay else q.grad.float().cpu()) for q, s in zip(self.p, self.sum) if q.grad is not None]
        if got:
            torch._foreach_add_(*map(list, zip(*got)))
        for q, h in zip(self.p, self.home):
            q.grad, q.data = None, h


class Optim:
    def __init__(self, hosts):
        self.hosts = hosts
        self.params = [torch.nn.Parameter(h) for x in hosts for h in x.home]
        self.opt = torch.optim.AdamW(self.params, LR, betas=(.8, .99), eps=1e-9, fused=True)

    def step(self, scale):
        sums = [s for x in self.hosts for s in x.sum]
        ok = bool(torch.isfinite(torch.stack(torch._foreach_norm(sums, float("inf")))).all())
        if ok:
            torch._foreach_div_(sums, scale)
            for p, s in zip(self.params, sums):
                p.grad = s
            self.opt.step()
        for p in self.params:
            p.grad = None
        torch._foreach_zero_(sums)
        return ok


class Scale:
    def __init__(self, value=1024.0):
        self.value, self.good, self.skipped = value, 0, 0

    def update(self, ok):
        self.good = self.good + 1 if ok else 0
        if not ok:
            self.value = max(1.0, self.value / 2)
            self.skipped += 1
        elif self.good >= 200:
            self.value, self.good = min(65536.0, self.value * 2), 0


def rng():
    return torch.get_rng_state(), torch.cuda.get_rng_state()


def replay(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])


def to_gpu(part):
    """Pad a few clips to one length, as RVC's collate function does."""
    n = torch.tensor([len(c[0]) for c in part])
    pad = lambda k, axis: torch.stack([F.pad(c[k], [0, 0] * (c[k].ndim - 1 - axis) + [0, int(n.max()) - c[k].shape[axis]]) for c in part]).cuda()
    n = n.cuda()
    return pad(0, 0), n, pad(1, 0), pad(2, 0), pad(3, 1), n, torch.zeros(len(part), dtype=torch.long).cuda()


def main():
    folder, out, steps, small = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "small"
    B, CLIPS, MICRO = 6, 2 if small else 6, 3 if small else 6
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    random.seed(1234)
    clips = load_rows(folder)
    g, d = Synthesizer(**SYNTH, is_half=True), Discriminators()
    g.load_state_dict(torch.load(paths.file(paths.MAKE[0]), map_location="cpu", weights_only=True)["model"])
    d.load_state_dict(torch.load(paths.file(paths.MAKE[1]), map_location="cpu", weights_only=True)["model"])
    g.train(), d.train()
    G, S = Host(g, not small), [Host(x, not small) for x in d.discriminators]
    og, od = Optim([G]), Optim(S)
    # Loss scales for half precision, one per side: an overflow in one must not weaken the other.
    sg, sd = Scale(), Scale()
    order, step, epoch, resume = [], 0, 0, out / "resume.pt"
    if resume.exists():
        q = torch.load(resume, map_location="cpu", weights_only=False)
        step, order, epoch = q["step"], q["order"], q["epoch"]
        random.setstate(q["draw"])
        replay(q["torch"])
        for host, home in zip([G, *S], q["home"]):
            for h, v in zip(host.home, home):
                h.copy_(v)
        og.opt.load_state_dict(q["og"])
        od.opt.load_state_dict(q["od"])
        for s, v in zip((sg, sd), q["scale"]):
            s.value, s.good, s.skipped = v
        del q
    print(f"{len(clips)} rows, {sum(len(c[0]) for c in clips) / 100:.0f} s, from step {step}", flush=True)
    first, spent, before = step, 0.0, time.time()
    while step < steps:
        if len(order) < B:
            more = list(range(len(clips)))
            random.shuffle(more)
            order += more
            epoch += 1
            for o in (og.opt, od.opt):
                for pg in o.param_groups:
                    pg["lr"] = LR * DECAY ** (epoch - 1)
        # Similar lengths go through the generator together, so little is wasted on padding.
        batch, order = sorted((clips[i] for i in order[:B]), key=lambda c: len(c[0])), order[B:]
        groups = [batch[i:i + CLIPS] for i in range(0, B, CLIPS)]
        frames = sum(len(c[0]) for c in batch)
        log = dict.fromkeys(("disc", "gen", "fm", "mel", "kl"), 0.0)

        # 1. What the generator says now.
        states, fake, real = [], [], []
        G.load(False)
        for part in groups:
            states.append(rng())
            with torch.no_grad(), half():
                y, ids, *_ = g(*to_gpu(part))
            fake.append(y)
            real += [c[4][:, i * HOP:i * HOP + SEG][None].cuda() for c, i in zip(part, ids.tolist())]
        after = rng()
        G.unload()
        fake, real = torch.cat(fake), torch.cat(real)

        # 2. Discriminators, one at a time.
        parts = [slice(i, i + MICRO) for i in range(0, B, MICRO)]
        for s in S:
            s.load(True)
            for k in parts:
                with half():
                    r, f = s.m(real[k])[0].float(), s.m(fake[k])[0].float()
                w = len(real[k]) / B
                loss = (torch.mean((1 - r) ** 2) + torch.mean(f ** 2)) * w
                log["disc"] += loss.item()
                (loss * sd.value).backward()
            s.unload()
        sd.update(od.step(sd.value))

        # 3. The gradient the updated discriminators send back to the audio.
        back = torch.zeros_like(fake, dtype=torch.float32)
        for s in S:
            s.load(False)
            for k in parts:
                y = fake[k].detach().requires_grad_(True)
                w = len(y) / B
                with half():
                    with torch.no_grad():
                        fr = s.m(real[k])[1]
                    said, fg = s.m(y)
                gen = torch.mean((1 - said.float()) ** 2) * w
                fm = 2 * w * sum(torch.mean(torch.abs(p.float() - q.float())) for p, q in zip(fr, fg))
                log["gen"] += gen.item()
                log["fm"] += fm.item()
                back[k] += torch.autograd.grad((gen + fm) * sg.value, y)[0].float()
                del fr, said, fg, gen, fm
            s.unload()

        # 4. Generator, a few clips at a time, with the same random draws as in step 1.
        G.load(True)
        for i, part in enumerate(groups):
            replay(states[i])
            x = to_gpu(part)
            with half():
                y, ids, _, mask, (z, z_p, m_p, logs_p, m_q, logs_q) = g(*x)
                target = commons.slice_segments(to_mel(x[4]), ids, SEG // HOP)
            got = to_mel(spectrum(y.float().squeeze(1)))
            mel = F.l1_loss(target.float(), got) * 45 * len(part) / B
            kl = kl_loss(z_p, logs_q, m_p, logs_p, mask) * sum(len(c[0]) for c in part) / frames
            log["mel"] += mel.item()
            log["kl"] += kl.item()
            torch.autograd.backward([y, (mel + kl) * sg.value], [back[i * CLIPS:i * CLIPS + len(part)].to(y.dtype), None])
            del y, z, z_p, m_p, logs_p, m_q, logs_q, got, target, mel, kl
        replay(after)
        G.unload()
        sg.update(og.step(sg.value))
        step += 1
        now = time.time()
        spent, before = spent + min(30, now - before), now  # resting while somebody talks does not count
        if step % 10 == 0 or step == steps:
            progress(step / steps, f"{step} / {steps} 回 あと約{spent / (step - first) * (steps - step) / 60:.0f}分")
        if step % 100 == 0:
            print(f"step {step} {spent / (step - first):.3f} s/step scale {sg.value:.0f}/{sd.value:.0f} skipped {sg.skipped}/{sd.skipped} peak {torch.cuda.max_memory_reserved() >> 20} MiB "
                  + " ".join(f"{k}={v:.3f}" for k, v in log.items()), flush=True)
        if step % (steps // SAVES) == 0:
            save_file({k: v.half().cpu().contiguous().clone() for k, v in g.state_dict().items() if "enc_q" not in k}, out / f"step_{step:05d}.safetensors")
        if step % 250 == 0 and step < steps:
            state = dict(step=step, order=order, epoch=epoch, draw=random.getstate(), torch=rng(), home=[x.home for x in [G, *S]], og=og.opt.state_dict(), od=od.opt.state_dict(),
                         scale=[(q.value, q.good, q.skipped) for q in (sg, sd)])
            torch.save(state, out / "resume.tmp")
            (out / "resume.tmp").replace(resume)
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
