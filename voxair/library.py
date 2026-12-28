"""Voices on this PC: data/voices/<id>/ holds voice.json, model.safetensors, index.npy and sample.wav."""
import json
import re
import shutil
import subprocess
import sys
import time
import uuid

from . import paths

UPLOADS = paths.WORK / "uploads"


class Problem(Exception):
    """Something the user can fix; the text is shown on the page."""


def folder(vid):
    if not re.fullmatch(r"[0-9a-f]{12}", str(vid)):
        raise Problem("声が見つかりません。")
    return paths.VOICES / vid


def read(vid):
    try:
        return json.loads((folder(vid) / "voice.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Problem("声が見つかりません。") from None


def write(file, data):
    part = file.with_name(f"{file.stem}.{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for left in range(50, -1, -1):
        try:
            return part.replace(file)
        except PermissionError:  # Windows, while another process reads the file
            if not left:
                part.unlink(missing_ok=True)
                raise
            time.sleep(.02)


def tidy():
    """Recordings that never became a job, and leftovers of finished jobs, do not stay on the disk."""
    for f in paths.WORK.glob("*"):
        if f.is_dir() and not (f / "job.json").exists():
            shutil.rmtree(f, ignore_errors=True)


def all():
    out = []
    for f in paths.VOICES.glob("*/voice.json"):
        try:
            out.append(read(f.parent.name))
        except Problem:
            pass
    return sorted(out, key=lambda v: v.get("created", 0), reverse=True)


def clean_name(name):
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:40]
    if not name:
        raise Problem("声の名前を入れてください。")
    return name


def change(vid, q):
    v = read(vid)
    if "name" in q:
        v["name"] = clean_name(str(q["name"]))
    if "pitch" in q:
        if type(q["pitch"]) is not int or not -24 <= q["pitch"] <= 24:
            raise Problem("声の高さは-24から+24の間にしてください。")
        v["pitch"] = q["pitch"]
    write(folder(vid) / "voice.json", v)
    return v


def delete(vid):
    f = folder(vid)
    read(vid)
    shutil.rmtree(f)


def upload_path(kind):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    return UPLOADS / f"{kind}.new"


def check_recording(kind, part):
    """Check a stored recording in a process of its own; keep it only if it can be used."""
    keep = UPLOADS / f"{kind}.wav"
    keep.unlink(missing_ok=True)
    r = subprocess.run([sys.executable, "-m", "voxair.make.check", str(part), kind], capture_output=True, cwd=paths.ROOT, timeout=300)
    try:
        out = json.loads(r.stdout.decode("utf-8").strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(r.stderr.decode("utf-8", "replace")[-2000:])
        raise Problem("音声を調べられませんでした。インターネットの接続を確かめて、もう一度試してください。") from None
    if out["ok"]:
        part.replace(keep)
    else:
        part.unlink(missing_ok=True)
    return out


def new(name, mode):
    """Turn the checked recordings into a creation job. Returns the id of the future voice."""
    name = clean_name(name)
    if mode not in ("fast", "small"):
        raise Problem("作り方を選んでください。")
    files = [UPLOADS / "voice.wav", UPLOADS / "me.wav"]
    if not files[0].is_file():
        raise Problem("先に、まねしたい声の音声を選んでください。")
    if not files[1].is_file():
        raise Problem("先に、あなたの声を録音してください。")
    vid = uuid.uuid4().hex[:12]
    work = paths.WORK / vid
    work.mkdir(parents=True)
    for f in files:
        f.replace(work / f.name)
    write(work / "job.json", dict(id=vid, name=name, mode=mode, created=int(time.time())))
    return vid
