"""The voice conversion itself: microphone blocks in, blocks in the chosen voice out.

HuBERT turns speech into content features, the retrieval index pulls them towards the chosen voice, RMVPE
tracks the pitch and the RVC v2 generator speaks. Blocks are joined with SOLA. The method follows RVC's
real-time mode; memory use and block timing are VOX Air's own.
"""
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import paths
from .fx.denoise import ModelDenoiser, NoiseGate, OutputGate, noise_print
from .fx.limiter import LookaheadLimiter
from .fx.lively import Lively
from .fx.loudness import Loudness
from .fx.quiet import QuietInput
from .fx.smooth import PitchSmoother
from .fx.taps import Taps
from .graph import Graphs
from .index import VoiceIndex
from .small import shrink

SR, HOP = 48000, 480  # 10 ms
SYNTH = dict(spec_channels=1025, segment_size=36, inter_channels=192, hidden_channels=192, filter_channels=768, n_heads=2, n_layers=6,
             kernel_size=3, p_dropout=0, resblock="1", resblock_kernel_sizes=[3, 7, 11], resblock_dilation_sizes=[[1, 3, 5]] * 3,
             upsample_rates=[12, 10, 2, 2], upsample_initial_channel=512, upsample_kernel_sizes=[24, 20, 4, 4], spk_embed_dim=109,
             gin_channels=256, sr=48000)
SOUNDS = {  # smoothing depth, removal of the model's own hiss
    "plain": (0, False),
    "smooth": (.3, False),
    "smoother": (.5, False),
    "clean": (.3, True),
}


@dataclass(frozen=True)
class Timing:
    block: int   # everything in 10 ms frames
    fade: int
    ahead: int = 0  # newest frames that are converted but not used yet, because they are the least reliable
    search: int = 1
    context: int = 350

    @property
    def lag_ms(self):
        """How far the converted voice trails the microphone, without the block itself."""
        return 10 * (self.fade + self.search + self.ahead)


TIMINGS = {"steady": Timing(25, 8), "fast": Timing(10, 4, 6)}


def half_precision(device):
    """Older GPUs are slow or give broken sound in half precision."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 7 and "GTX 16" not in torch.cuda.get_device_name(device)


class Hubert:
    def __init__(self, device, half, int8=True):
        import transformers
        p = Path(paths.file(paths.LIVE[1]))
        paths.file(paths.LIVE[0])
        transformers.logging.set_verbosity_error()
        config = transformers.HubertConfig.from_pretrained(p.parent)
        m = transformers.HubertModel(config)
        state = torch.load(p, map_location="cpu", weights_only=True)
        # Older checkpoints name the two halves of the weight norm differently.
        state = {k.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v"): v for k, v in state.items()}
        names = set(m.state_dict())
        if any("parametrizations" in n for n in names):
            state = {k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1") if "pos_conv" in k else k: v
                     for k, v in state.items()}
        lost = m.load_state_dict(state, strict=False).missing_keys
        if [k for k in lost if k != "masked_spec_embed"]:
            raise RuntimeError(f"HuBERT file does not match: {lost[:3]}")
        m = m.eval().requires_grad_(False)
        m = m.half() if half else m.float()
        if int8:
            shrink(m.encoder)
        self.m, self.half = m.to(device), half

    def __call__(self, x):
        return self.m(input_values=x, return_dict=True).last_hidden_state


class Pitch:
    """RMVPE pitch tracker."""

    def __init__(self, device, half, int8=True):
        from librosa.filters import mel
        from .nets.rmvpe import E2E
        m = E2E(4, 1, (2, 2))
        m.load_state_dict(torch.load(paths.file(paths.LIVE[2]), map_location="cpu", weights_only=True))
        m = m.eval().requires_grad_(False)
        m = m.half() if half else m.float()
        if int8:
            shrink(m)
        self.m, self.half, self.device = m.to(device), half, device
        self.window = torch.hann_window(1024, device=device)
        self.bank = torch.from_numpy(mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)).float().to(device)
        self.cents = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))

    def _mel(self, x):
        s = torch.stft(x, 1024, 160, 1024, self.window, center=True, return_complex=True).abs()
        m = torch.log(torch.clamp(self.bank @ s, min=1e-5))
        return m.half() if self.half else m

    def __call__(self, x, graphs, threshold=.03):
        """x: 16 kHz samples. Returns Hz per 10 ms, 0 where there is no pitch."""
        with torch.no_grad():
            mel = graphs.run(self, "mel", self._mel, x.float()[None])
            n = mel.shape[-1]
            y = graphs.run(self.m, "pitch", self.m, F.pad(mel, (0, -n % 32)))[0, :n].float().cpu().numpy()
        c = y.argmax(1)
        near = np.pad(y, ((0, 0), (4, 4)))[np.arange(n)[:, None], c[:, None] + np.arange(9)]
        cents = (near * self.cents[c[:, None] + np.arange(9)]).sum(1) / np.maximum(near.sum(1), 1e-9)
        return np.where(y.max(1) > threshold, 10 * 2 ** (cents / 1200), 0)


def coarse(f0):
    """Pitch in Hz to the 1..255 scale of the model."""
    lo, hi = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    m = 1127 * torch.log(1 + f0 / 700)
    m = torch.where(m > 0, (m - lo) * 254 / (hi - lo) + 1, m)
    return torch.round(m.clamp(1, 255)).long()


def fill(f0):
    """Draw a line through the gaps, as the model was trained."""
    on = f0 > 0
    if not on.any():
        return f0
    k = np.arange(len(f0))
    return np.interp(k, k[on], f0[on])


class Shared:
    """Networks that every voice uses."""

    def __init__(self, device=None, graphs=True, int8=True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = half_precision(self.device)
        self.graphs = Graphs(graphs and self.device.type == "cuda")
        self.lock = threading.Lock()
        self.hubert = Hubert(self.device, self.half, int8)
        self.pitch = Pitch(self.device, self.half, int8)
        self.down = _Resample(self.device)


class _Resample:
    """48 to 16 kHz."""

    def __init__(self, device):
        import torchaudio.transforms as T
        self.r = T.Resample(SR, 16000, dtype=torch.float32).to(device)

    def __call__(self, x):
        return self.r(x)


def load_generator(file, device, half):
    from safetensors.torch import load_file
    from .nets.synthesizer import Synthesizer
    g = Synthesizer(**SYNTH, is_half=False)
    del g.enc_q
    g.load_state_dict({k: v.float() for k, v in load_file(file).items()})
    g.eval().requires_grad_(False).remove_weight_norm()
    return (g.half() if half else g).to(device)


class Voice:
    """One voice folder: voice.json, model.safetensors, index.npy."""

    def __init__(self, folder, shared, index_rate=.5):
        folder = Path(folder)
        self.info = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
        self.g = load_generator(folder / "model.safetensors", shared.device, shared.half)
        self.index = VoiceIndex(np.load(folder / "index.npy"), shared.device)
        self.rate, self.hiss = index_rate, {}


class Engine:
    """A voice with a timing. Its state per listener lives in Stream."""

    def __init__(self, shared, voice, timing):
        self.s, self.v, self.t = shared, voice, timing
        t, dev = timing, shared.device
        self.block = t.block * HOP
        self.total = t.context + t.fade + t.search + t.block           # frames the networks see
        self.head = t.context - t.ahead                                 # first frame that is spoken
        self.length = t.block + t.fade + t.search                       # frames that are spoken
        self.fade = t.fade * HOP
        self.fade_in = torch.sin(.5 * np.pi * torch.linspace(0, 1, self.fade, device=dev)) ** 2
        self.energy = torch.ones(1, 1, self.fade, device=dev)
        self.pitch_len = 5120 * ((t.block * 160 + 799) // 5120 + 1) - 160
        self.short = t.block < 20
        if t.block not in voice.hiss:
            self._warm_up()

    def _warm_up(self):
        """Capture the graphs and learn the hiss the model makes for silence, so it can be subtracted."""
        st = Stream(self)
        st.quiet = st.smooth = st.denoise = st.limiter = None
        out = [self.process(st, np.zeros(self.block, "f")) for _ in range(16)]
        self.v.hiss[self.t.block] = noise_print(np.concatenate(out[4:]))

    def _speak(self, st, key):
        s, g = self.s, self.v.g
        with torch.no_grad():
            x = st.low.half() if s.half else st.low
            f = s.graphs.run(s.hubert.m, "features", s.hubert, x[None])
            f = torch.cat((f, f[:, -1:]), 1)
            a = self.head // 2
            if self.v.rate:
                f[0, a:] = self.v.rate * self.v.index.blend(f[0, a:]).to(f.dtype) + (1 - self.v.rate) * f[0, a:]
            f0 = torch.from_numpy(fill(s.pitch(st.low[-self.pitch_len:], s.graphs)) * 2 ** (key / 12)).float().to(s.device)
            if st.lively is not None:
                f0 = st.lively.process(f0, self.t.block)
            st.f0 = torch.roll(st.f0, -self.t.block)
            st.f0[4 - len(f0):] = f0[3:-1]
            n = self.total
            f = F.interpolate(f.transpose(1, 2), scale_factor=2).transpose(1, 2)[:, :n]
            p = st.f0[None, -n:]
            args = (f, torch.tensor([n], device=s.device), coarse(p), p, torch.zeros(1, dtype=torch.long, device=s.device))
            return s.graphs.run(g, ("speak", self.head, self.length), lambda *q: g.infer(*q, self.head, self.length, self.length)[0], *args)[0, 0].float()

    def process(self, st, mic):
        """mic: self.block samples at 48 kHz, -1..1. Returns as many, self.t.lag_ms behind."""
        x = np.ascontiguousarray(mic, dtype=np.float32)
        gate, loudness, taps, quiet, smooth, denoise = st.gate, st.loudness, st.taps, st.quiet, st.smooth, st.denoise
        gate_open = gate.listen(x) if gate else None
        level = loudness.listen(x) if loudness else None
        y = quiet.process(x) if quiet else x
        s, B = self.s, self.block
        with s.lock:
            new = B
            st.wave = torch.roll(st.wave, -B)
            st.wave[-B:] = torch.from_numpy(np.ascontiguousarray(y)).to(s.device)
            if quiet and quiet.redo is not None:  # a word began: restore its lead-in
                new += len(quiet.redo)
                st.wave[-new:-B] = torch.from_numpy(quiet.redo).to(s.device)
            st.low = torch.roll(st.low, -B // 3)
            st.low[-(new // 3 + 160):] = s.down(st.wave[-new - 2 * HOP:])[160:]
            out = self._speak(st, st.key)
            # SOLA: move the new block by up to 10 ms so that its waveform continues the old one.
            c = out[None, None, :self.fade + self.t.search * HOP]
            near = F.conv1d(c, st.tail[None, None]) / torch.sqrt(F.conv1d(c ** 2, self.energy) + 1e-8)
            out = out[int(near[0, 0].argmax()):]
            out[:self.fade] = out[:self.fade] * self.fade_in + st.tail * (1 - self.fade_in)
            st.tail = out[B:B + self.fade].clone()
            both = out[:B + (1200 if self.short else 0)].cpu().numpy()
        # Short blocks have the next 25 ms already, so the filters need not wait for them.
        out, ahead = both[:B].copy(), both[B:] if self.short else None
        if denoise and quiet:
            out = denoise[0].process(out, quiet.loud)
            if ahead is None:
                out = denoise[1].process(out)
            else:
                out = denoise[1].process(out, ahead * denoise[0].last)
                out, ahead = out[:B], out[B:]
        if smooth:
            out = smooth.process(out, ahead)
        if loudness:
            out = loudness.process(out, level)
        if st.limiter:
            out = st.limiter.process(out * 2)
        if gate:
            out = gate.process(out, gate_open)
        if taps:
            lift = loudness.usual + loudness.base + 6 if loudness and loudness.usual is not None and loudness.heard > 100 else 12
            out = taps.process(x, out, float(np.clip(lift, 0, 30)))
        return out


class Stream:
    """State of one conversation, and its settings."""

    def __init__(self, engine, sound="clean"):
        self.settings = dict(sound=sound, gate=None, lively=1.0, loudness=.8, usual=None, taps=None, key=None)
        self.attach(engine)

    def attach(self, engine):
        """Start afresh, also after switching to another voice or timing. Settings stay."""
        e = self.engine = engine
        dev = e.s.device
        self.wave = torch.zeros(e.total * HOP, device=dev)
        self.low = torch.zeros(e.total * 160, device=dev)
        self.tail = torch.zeros(e.fade, device=dev)
        self.f0 = torch.zeros(1024, device=dev)
        self.quiet = QuietInput(repair=e.short)
        self.limiter = LookaheadLimiter(SR)
        self.gate = self.taps = self.lively = self.loudness = None
        self.smooth = self.denoise = None
        self.set(**self.settings)

    def set(self, **k):
        """Change settings while running."""
        lag, now = self.engine.t.lag_ms, self.settings
        now.update(k)
        if "key" in k:
            self.key = now["key"] if now["key"] is not None else self.engine.v.info["pitch"]
        if "sound" in k:
            depth, clean = SOUNDS[now["sound"]]
            self.smooth = PitchSmoother(depth) if depth else None
            hiss = self.engine.v.hiss.get(self.engine.t.block)
            self.denoise = (OutputGate(delay_ms=lag), ModelDenoiser(hiss)) if clean and hiss is not None else None
        if "gate" in k:
            if now["gate"] is None:
                self.gate = None
            elif self.gate:
                self.gate.threshold = now["gate"]
            else:
                self.gate = NoiseGate(now["gate"], lag)
        if "lively" in k:
            if self.lively:
                self.lively.ratio = now["lively"]
            else:
                self.lively = Lively(now["lively"])
        if "loudness" in k or "usual" in k:
            self.loudness = Loudness(now["loudness"], lag, now["usual"]) if now["loudness"] else None
        if "taps" in k:
            self.taps = Taps(lag, now["taps"]) if now["taps"] is not None else None


def convert_file(engine, x, sound=None, key=None):
    """Convert a whole recording exactly as the live voice would, without its delay."""
    st = Stream(engine)
    st.set(loudness=0, key=key, **({"sound": sound} if sound else {}))
    if sound is None:
        st.quiet = st.smooth = st.denoise = st.limiter = None
    B, lag = engine.block, engine.t.lag_ms * 48
    y = np.concatenate([x, np.zeros(lag + B - (len(x) + lag) % B, "f")])
    return np.concatenate([engine.process(st, y[i:i + B]) for i in range(0, len(y), B)])[lag:lag + len(x)]
