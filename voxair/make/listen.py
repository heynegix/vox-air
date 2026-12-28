"""Speech recognition (Whisper large-v3-turbo, about 2 GB of GPU memory).

usage: python -m voxair.make.listen text AUDIO OUT.txt    write the transcript
       python -m voxair.make.listen lines DIR             DIR/heard.json: error and pace of every spoken line
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .. import paths
from .say import progress


def plain(s):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", s)).lower()


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (x != y))
    return d[-1]


class Ears:
    def __init__(self):
        p = paths.folder(paths.WHISPER)
        self.p = WhisperProcessor.from_pretrained(p)
        self.m = WhisperForConditionalGeneration.from_pretrained(p, dtype=torch.float16).cuda().eval()

    def __call__(self, waves):
        f = self.p(waves, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        with torch.no_grad():
            o = self.m.generate(f, language="ja", task="transcribe", max_new_tokens=300, no_repeat_ngram_size=5, num_beams=2)
        return self.p.batch_decode(o, skip_special_tokens=True)


def main():
    load = lambda f: librosa.load(f, sr=16000)[0]
    if sys.argv[1] == "text":
        Path(sys.argv[3]).write_text(Ears()([load(sys.argv[2])])[0].strip(), encoding="utf-8")
        return
    folder = Path(sys.argv[2])
    lines = [l for l in paths.LINES.read_text(encoding="utf-8").split("\n") if l.strip()]
    note = folder / "heard.json"
    heard = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    files = [f for f in sorted(folder.glob("[0-9]*.wav")) if f.stem not in heard]
    ears = Ears() if files else None
    for i in range(0, len(files), 8):
        progress(i / len(files))
        waves = [load(f) for f in files[i:i + 8]]
        for f, x, t in zip(files[i:i + 8], waves, ears(waves)):
            want = plain(lines[int(f.stem)])
            spoken = len(librosa.effects.trim(x, top_db=35)[0]) / 16000
            heard[f.stem] = dict(err=round(min(1, distance(want, plain(t)) / len(want)), 3), rate=round(len(want) / max(.1, spoken), 2))
    note.write_text(json.dumps(heard), encoding="utf-8")


if __name__ == "__main__":
    main()
