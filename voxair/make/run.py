"""One recording in, one voice out. usage: python -m voxair.make.run ID

Finished steps are skipped, so a job that was stopped goes on where it was.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import psutil
import soundfile as sf

from .. import paths
from ..library import write
from . import audio
from .say import Stop

TRY = 8         # lines spoken before deciding how to copy
ENOUGH = 120    # seconds of real speech that need no growing
LINES = 54      # lines to read; twice as many gave no better voice
STEPS = 1000    # likeness and clarity stop improving after about 500
LONG = 2000     # with minutes of real speech there is more to learn


class Run:
    def __init__(self, vid):
        self.work = paths.WORK / vid
        self.job = json.loads((self.work / "job.json").read_text(encoding="utf-8"))
        self.plan_file = self.work / "plan.json"
        self.plan = json.loads(self.plan_file.read_text()) if self.plan_file.exists() else {}
        self.title, self.step, self.steps, self.last = "", 0, 7, None

    def tell(self, fraction=0.0, text="", **more):
        write(self.work / "progress.json", dict(step=self.step, steps=self.steps, title=self.title, fraction=round(fraction, 4), text=text, **more))

    def begin(self, step, title):
        self.step, self.title = step, title
        print(time.strftime("%H:%M:%S"), title, flush=True)
        self.tell()

    def part(self, module, *args, span=(0, 1)):
        """Run one module in its own process and pass its progress on."""
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
        p = subprocess.Popen([sys.executable, "-u", "-m", f"voxair.make.{module}", *map(str, args)], cwd=paths.ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        tail, stop = [], None
        for line in p.stdout:
            line = line.rstrip()
            if line.startswith("@@ "):
                _, f, *text = line.split(" ", 2)
                self.tell(span[0] + float(f) * (span[1] - span[0]), text[0] if text else "")
            elif line.startswith("!! "):
                stop = line[3:]
            else:
                print(line, flush=True)
                tail = [*tail[-40:], line]
        if p.wait():
            all_ = "\n".join(tail)
            if stop is None and "out of memory" in all_.lower():
                stop = "GPUのメモリが足りませんでした。ゲームなど、ほかのアプリを閉じてから再開してください。"
            raise Stop(stop or f"「{self.title}」の途中でエラーが起きました。もう一度「再開」を押してみてください。")

    def save(self, **k):
        self.plan.update(k)
        write(self.plan_file, self.plan)

    # ------------------------------------------------------------------ steps
    def download(self):
        self.begin(1, "AIモデルをダウンロードしています（初回だけ）")
        small = paths.missing(paths.LIVE + paths.CHECK + paths.MAKE)
        big = [q for q in paths.WHOLE if paths.folder_missing(q[0])] if self.grow else []
        total = sum(e[2] for e in small) + sum(q[1] for q in big)
        if not total:
            return
        size = lambda: sum(f.stat().st_size for f in paths.MODELS.rglob("*") if f.is_file() and not f.is_symlink())
        start, done = size(), threading.Event()

        def watch():
            while not done.wait(1):
                try:
                    now = size() - start
                    self.tell(min(.99, now / total), f"{now / 1e9:.1f} / {total / 1e9:.1f} GB")
                except OSError:
                    pass
        threading.Thread(target=watch, daemon=True).start()
        try:
            for e in small:
                paths.file(e)
            for repo, _ in big:
                paths.folder(repo)
        except Exception:
            traceback.print_exc()
            raise Stop("ダウンロードできませんでした。インターネットの接続と空き容量（15GB以上）を確かめてから再開してください。") from None
        finally:
            done.set()

    def prepare(self):
        self.begin(2, "音声を整えています")
        x = audio.read(self.work / "voice.wav")
        on = audio.speech(x)
        if self.grow:
            self.save(held_from=0)
            ref = audio.window(x, on)
            sf.write(self.work / "ref.wav", ref * (.7 / np.abs(ref).max()), audio.SR)
            if not (self.work / "ref.txt").exists():
                self.part("listen", "text", self.work / "ref.wav", self.work / "ref.txt")
        else:
            self.save(held_from=len(x) / audio.SR - min(60, max(15, len(x) / audio.SR * .1)))

    def speak(self):
        self.begin(3, "この声で文章を読み上げて、素材を増やしています")
        if not self.grow or "mode" in self.plan and (self.work / self.plan["mode"] / "heard.json").exists() and self.plan.get("spoken"):
            return
        ref, text = self.work / "ref.wav", self.work / "ref.txt"
        # Continuing the reference copies the voice best, but goes wrong when its transcript is wrong. A few
        # lines show which way works; copying from the sound alone needs no transcript.
        if "mode" not in self.plan:
            tried = {}
            for mode in ("continue", "plain"):
                self.part("speak", ref, text, self.work / mode, TRY, mode, span=(0, .08))
                self.part("listen", "lines", self.work / mode, span=(.08, .08))
                tried[mode] = sum(map(good, heard(self.work / mode).values()))
                if tried[mode] >= TRY * .6:
                    break
            mode = max(tried, key=tried.get)
            print("tried", tried, flush=True)
            if tried[mode] < TRY * .4:
                raise Stop("この音声からは、うまく声をまねできませんでした。はっきり話している、別の部分の音声で試してください。")
            self.save(mode=mode)
        folder = self.work / self.plan["mode"]
        self.part("speak", ref, text, folder, LINES, self.plan["mode"], span=(.08, .95))
        self.part("listen", "lines", folder, span=(.95, 1))
        if sum(map(good, heard(folder).values())) < LINES * .8:
            self.part("speak", ref, text, folder, 2 * LINES, self.plan["mode"], span=(.5, .95))
            self.part("listen", "lines", folder, span=(.95, 1))
        self.save(spoken=True)

    def rows(self):
        self.begin(4, "学習の準備をしています")
        out = self.work / "rows"
        if (out / "pitch.npy").exists():
            return
        x = audio.read(self.work / "voice.wav")
        clips = {}
        real = audio.clips(x[:int(self.plan["held_from"] * audio.SR)] if self.plan["held_from"] else x)
        clips.update({f"real_{i}": c for i, (_, _, c) in enumerate(real)})
        if self.grow:
            from .speaker import Speaker
            spk = Speaker()
            like, folder = {}, self.work / self.plan["mode"]
            mine = spk.pieces(x).mean(0)
            mine /= np.linalg.norm(mine)
            for name, q in heard(folder).items():
                if good(q):
                    y = audio.read(folder / f"{name}.wav")
                    on = audio.speech(y)
                    if on.sum() >= 60:
                        like[name] = float(spk.pieces(y, on, min(4.0, on.sum() / 100)).mean(0) @ mine), y
            line = np.median([v for v, _ in like.values()]) - .2 if like else 0
            made = [c for v, y in like.values() if v >= line for _, _, c in audio.clips(y)]
            seconds = sum(map(len, made)) / audio.SR
            print(f"kept {len(like)} lines, {seconds:.0f} s, likeness {np.median([v for v, _ in like.values()]) if like else 0:.3f}", flush=True)
            if seconds < 100:
                raise Stop("素材になる声が十分に作れませんでした。はっきり話している、別の部分の音声で試してください。")
            clips.update({f"made_{i}": c for i, c in enumerate(made)})
        np.savez(self.work / "clips.npz", **clips)
        self.part("features", self.work / "clips.npz", out)
        (self.work / "clips.npz").unlink()

    def train(self):
        self.begin(5, "声を学習しています")
        steps = STEPS if self.grow else LONG
        if not (self.work / "train" / "voice.safetensors").exists():
            self.part("train", self.work / "rows", self.work / "train", steps)

    def fit(self):
        self.begin(6, "あなたの声で試しています")
        self.part("fit", self.work)

    def finish(self):
        self.begin(7, "しあげています")
        paths.VOICES.mkdir(parents=True, exist_ok=True)
        shutil.move(self.work / "voice", paths.VOICES / self.job["id"])
        shutil.rmtree(self.work, ignore_errors=True)  # recordings and working files are not kept

    def all(self):
        if (paths.VOICES / self.job["id"]).exists():  # stopped while cleaning up
            return shutil.rmtree(self.work, ignore_errors=True)
        self.grow = float(audio.speech(audio.read(self.work / "voice.wav")).sum()) / 100 < ENOUGH
        for step in (self.download, self.prepare, self.speak, self.rows, self.train, self.fit, self.finish):
            step()


def good(q):
    return q["err"] <= .25 and 3 < q["rate"] < 12


def heard(folder):
    return json.loads((folder / "heard.json").read_text(encoding="utf-8"))


def stay_with(parent):
    """End together with VOX Air, even when it was closed by force."""
    while psutil.pid_exists(parent) and os.getppid() == parent:
        time.sleep(1)
    for p in psutil.Process().children(recursive=True):
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    os._exit(1)


def main():
    threading.Thread(target=stay_with, args=[os.getppid()], daemon=True).start()
    r = Run(sys.argv[1])
    try:
        r.all()
    except Stop as e:
        r.tell(error=e.text)
        raise
    except Exception:
        traceback.print_exc()
        r.tell(error="思わぬエラーが起きました。もう一度「再開」を押してみてください。")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
