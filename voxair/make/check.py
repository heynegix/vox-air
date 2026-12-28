"""Is a recording good enough? CPU only, a few seconds. usage: python -m voxair.make.check FILE voice|me"""
import json
import sys

import numpy as np

from . import audio


def top_frequency(x, on):
    """Highest frequency that still carries speech."""
    s = x[:len(on) * audio.H].reshape(-1, audio.H)[on][:6000]
    p = 10 * np.log10(np.mean(np.abs(np.fft.rfft(s * np.hanning(audio.H), axis=1)) ** 2, 0) + 1e-20)
    good = np.flatnonzero(p > p.max() - 65)
    return int(good[-1] * 100) if len(good) else 0


def check(x, kind, spk=None):
    db = audio.level(x)
    speech, floor = audio.speech_and_floor(db)
    on = audio.find_speech(db, speech, floor)
    if np.abs(x).max() < 1e-3 or not on.any():
        return dict(ok=False, seconds=round(len(x) / audio.SR, 1), speech=0.0, messages=[dict(level="stop", text="声が入っていません。マイクを確かめてください。")])
    peak = float(np.abs(x).max())
    flat = float(np.mean(np.abs(x) > peak * .995)) if peak > .5 else 0.0
    s, gap = float(on.sum()) / 100, float(speech - floor)
    w = []
    if kind == "me":
        if s < 4:
            w.append(("stop", f"声が{s:.0f}秒しか入っていません。もう少し長く話してください。"))
    else:
        if s < 8:
            w.append(("stop", f"声が{s:.0f}秒しか入っていません。20秒くらいの音声を使ってください。"))
        elif s < 13:
            w.append(("warn", f"声は{s:.0f}秒です。使えますが、20秒以上あるともっと似ます。"))
        if gap < 20:
            w.append(("warn", "背景の音が大きいです。BGMや雑音のない音声だと、もっと似ます。"))
        elif gap < 30:
            w.append(("info", "背景に少し音があります。言葉の間は自動で消しますが、声に重なった分は残ります。"))
        if top_frequency(x, on) < 7000:
            w.append(("warn", "高い音が入っていない、こもった録音です。できる声もこもります。"))
        if flat > 1e-3:
            w.append(("warn", "音割れしています。小さめの音量の音声がおすすめです。"))
        if spk is not None:
            share, sim = second_speaker_of(spk, x, on)
            if share >= .05 and sim < .35:
                w.append(("warn", f"別の人の声が{share * 100:.0f}%ほど混ざっているようです。1人だけの部分を使ってください。"))
    if not w:
        w.append(("good", "きれいに録れています。"))
    return dict(ok=not any(a == "stop" for a, _ in w), seconds=round(len(x) / audio.SR, 1), speech=round(s, 1), messages=[dict(level=a, text=b) for a, b in w])


def second_speaker_of(spk, x, on):
    from .speaker import second_speaker
    return second_speaker(spk.pieces(x, on))


if __name__ == "__main__":
    try:
        sound = audio.read(sys.argv[1])
    except Exception:
        print(json.dumps(dict(ok=False, seconds=0, speech=0, messages=[dict(level="stop", text="この音声ファイルは読めませんでした。")]), ensure_ascii=False))
        raise SystemExit
    who = None
    if sys.argv[2] == "voice" and len(sound) > 24 * audio.SR:
        from .speaker import Speaker
        who = Speaker()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(check(sound, sys.argv[2], who), ensure_ascii=False))
