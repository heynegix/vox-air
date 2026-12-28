"""Cut a recording into clips, with everything between the words made truly silent.

Pauses that still hold room noise are what teaches a voice model to hiss, so they are faded to digital
silence. Speech samples are left alone.
"""
import math

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR, H = 48000, 480


def read(path):
    """A wav, flac, ogg or mp3 file as 48 kHz mono, without rumble."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        k = math.gcd(sr, SR)
        x = resample_poly(x, SR // k, sr // k)
    return sosfiltfilt(butter(4, 45, "highpass", fs=SR, output="sos"), x).astype("f")


def level(x):
    """Band-limited level per 10 ms, dB."""
    y = sosfiltfilt(butter(2, [120, 7000], "bandpass", fs=SR, output="sos"), x)
    return 10 * np.log10(np.mean(y[:len(y) // H * H].reshape(-1, H) ** 2, 1) + 1e-12)


def speech_and_floor(db):
    """Typical speech level and the background level between words."""
    speech = np.percentile(db, 95)
    low = db[db < speech - 15]
    if len(low) < 20:
        return speech, speech - 60
    # The background is the lowest common level: skip digital silence, which some editors leave.
    low = low[low > -100]
    return speech, float(np.percentile(low, 20)) if len(low) else -100.0


def find_speech(db, speech, floor):
    """True where someone speaks: clearly above the background, in runs of 30 ms or more."""
    # Room noise wanders, so the line sits well above its usual level; open_frames() gives back soft edges.
    on = db > min(max(floor + 15, speech - 45), speech - 24)
    n = np.convolve(on, np.ones(5), "same")
    return on & (n >= 3)


def open_frames(on, early=6, late=12):
    """Keep 60 ms before and 120 ms after speech, so soft starts and endings stay."""
    wide = np.convolve(on, np.ones(early + late + 1))  # wide[i] looks back early+late frames
    return wide[early:early + len(on)] > 0


def gate(x, opened, fade=8):
    """Unity gain in open frames, 80 ms fade to exact silence elsewhere."""
    g = opened.astype(float)
    run = 0.0
    for i in range(len(g)):  # fall after speech
        run = 1.0 if opened[i] else max(0.0, run - 1 / fade)
        g[i] = max(g[i], run)
    t = np.arange(len(x)) / H - .5
    return (x * np.interp(t, np.arange(len(g)), g ** 2)).astype("f")


def slices(on, gap=30, join=150, shortest=100, longest=600):
    """Clips of 1-6 s that start and end in a pause where possible."""
    runs = []
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    start = last = idx[0]
    for i in idx[1:]:
        if i - last >= gap:
            runs.append([start, last + 1])
            start = i
        last = i
    runs.append([start, last + 1])
    joined = []
    for a, b in runs:
        if joined and b - joined[-1][0] < longest and a - joined[-1][1] < join:
            joined[-1][1] = b
        elif b - a >= 12:
            joined.append([a, b])
    return joined


def cut_long(spans, db, longest=600, shortest=100):
    out = []
    for a, b in spans:
        n = max(1, int(np.ceil((b - a) / longest)))
        c = [a]
        for k in range(1, n):
            m = a + (b - a) * k // n
            c.append(m - 60 + int(db[m - 60:m + 60].argmin()))
        c.append(b)
        for p, q in zip(c, c[1:]):
            if q - p < shortest:  # a lone short word: include the silence around it
                p, q = p - (shortest - q + p) // 2, q + (shortest - q + p + 1) // 2
            out.append((max(0, p / 100 - .06), min(len(db), q + 16) / 100))
    return out


def colored_noise(n, rng):
    """Steady room or microphone noise with a random colour."""
    f = np.fft.rfftfreq(n, 1 / SR)
    amp = (np.maximum(f, 60) / 1000) ** -rng.uniform(0, 1.2)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * amp, n)
    return (y / np.sqrt(np.mean(y ** 2))).astype("f")


def clips(x):
    db = level(x)
    speech, floor = speech_and_floor(db)
    on = find_speech(db, speech, floor)
    y = gate(x[:len(db) * H], open_frames(on))
    out = []
    for a, b in cut_long(slices(on), db):
        c = y[int(a * SR):int(b * SR)].copy()
        r = np.linspace(0, 1, 240)
        c[:240] *= r
        c[-240:] *= r[::-1]
        out.append((a, b, c))
    return out


def speech(x):
    """True per 10 ms where someone speaks."""
    db = level(x)
    return find_speech(db, *speech_and_floor(db))


def window(x, on, seconds=27):
    """The stretch with the most speech, starting and ending in a pause."""
    n = seconds * 100
    if len(on) <= n + 300:
        return x[:len(on) * H]
    c = np.r_[0, np.cumsum(on)]
    quiet = np.flatnonzero(~on)
    best = max(((c[min(len(on), a + n)] - c[a], a) for a in quiet[quiet + n <= len(on)]), default=(0, 0))[1]
    ends = quiet[(quiet > best + n * .7) & (quiet <= best + n)]
    return x[best * H:(ends[-1] if len(ends) else best + n) * H]
