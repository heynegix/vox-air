"""The server without a GPU: a stand-in engine returns the microphone, turned down by half."""
import json
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voxair import jobs, library, paths, server
from voxair.convert import TIMINGS, Stream

HOST = {"host": "127.0.0.1:8765"}


class FakeEngine:
    def __init__(self, timing):
        self.t = TIMINGS[timing]
        self.block = self.t.block * 480

    def process(self, st, x):
        st.seen.append(len(x))
        return x * .5


class FakeStream:
    loudness = None

    def __init__(self, engine):
        self.settings, self.key, self.seen = {"key": None}, 3, []

    def attach(self, engine):
        self.seen.append("attach")

    def set(self, **k):
        self.settings.update(k)


class FakeLive:
    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.work, self.busy, self.voice, self.last = ThreadPoolExecutor(1), False, None, None

    def engine(self, vid, timing):
        library.read(vid)
        return FakeEngine(timing)

    def stream(self, engine):
        self.last = FakeStream(engine)
        return self.last


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "VOICES", tmp_path / "voices")
    monkeypatch.setattr(paths, "WORK", tmp_path / "work")
    monkeypatch.setattr(library, "UPLOADS", tmp_path / "work" / "uploads")
    monkeypatch.setattr(server, "gpu", lambda: None)
    live = FakeLive()
    with TestClient(server.create_app(live), headers=HOST) as c:
        c.live = live
        yield c


def add_voice(vid="0123456789ab", **k):
    f = paths.VOICES / vid
    f.mkdir(parents=True)
    (f / "voice.json").write_text(json.dumps(dict(id=vid, name="声", pitch=2, created=1) | k))
    return vid


def recording(seconds=12, level=.2):
    """Something with the rhythm of speech."""
    n = int(seconds * 48000)
    t = np.arange(n) / 48000
    x = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 60)) * (np.sin(2 * np.pi * 1.5 * t) > -.6)
    import io
    b = io.BytesIO()
    sf.write(b, x / np.abs(x).max() * level + np.random.default_rng(0).standard_normal(n) * 1e-5, 48000, format="WAV")
    return b.getvalue()


def test_only_this_pc(app):
    assert app.get("/api/state").status_code == 200
    assert app.get("/api/state", headers={"host": "evil.example"}).status_code == 403
    assert app.post("/api/job/cancel", headers={"origin": "https://evil.example"}).status_code == 403
    assert app.get("/", headers={"origin": "http://127.0.0.1:8765"}).status_code == 200
    with pytest.raises(Exception):
        with app.websocket_connect("/ws", headers={**HOST, "origin": "https://evil.example"}) as w:
            w.receive_json()


def test_talking(app):
    vid = add_voice()
    with app.websocket_connect("/ws", headers=HOST) as w:
        w.send_text(json.dumps(dict(type="voice", id=vid, timing="fast")))
        assert w.receive_json()["type"] == "loading"
        r = w.receive_json()
        assert r["type"] == "ready" and r["block"] == 4800 and r["lag"] == 110
        w.send_text(json.dumps(dict(type="set", gate=-40, taps=None, sound="clean", lively=1.2, loudness=.8)))
        x = (np.sin(np.arange(4800) / 20) * 10000).astype("<i2")
        for part in np.split(x, 4):
            w.send_bytes(part.tobytes())
        y = np.frombuffer(w.receive_bytes(), "<i2")
        assert np.allclose(y, x / 2, atol=1)
        assert app.live.last.settings["gate"] == -40 and app.live.busy
        w.send_text(json.dumps(dict(type="set", gate=99)))
        assert w.receive_json()["type"] == "error"
        with app.websocket_connect("/ws", headers=HOST) as second:
            assert "別のタブ" in second.receive_json()["message"]
        w.send_text(json.dumps(dict(type="voice", id=vid, timing="steady")))
        w.receive_json()
        assert w.receive_json()["block"] == 12000
    for _ in range(50):
        if not app.live.busy:
            break
        time.sleep(.02)
    assert not app.live.busy


def test_unknown_voice_is_explained(app):
    with app.websocket_connect("/ws", headers=HOST) as w:
        w.send_text(json.dumps(dict(type="voice", id="../../etc", timing="fast")))
        w.receive_json()
        assert "見つかりません" in w.receive_json()["message"]


def test_voice_list(app):
    vid = add_voice()
    assert app.patch(f"/api/voices/{vid}", json=dict(name=" 低い声 ", pitch=-3)).json()["name"] == "低い声"
    assert app.patch(f"/api/voices/{vid}", json=dict(pitch=99)).status_code == 400
    assert app.patch(f"/api/voices/{vid}", json=dict(name="  ")).status_code == 400
    assert app.get("/api/state").json()["voices"][0]["pitch"] == -3
    assert app.delete("/api/voices/..%2F..").status_code in (400, 404, 405)
    assert app.delete(f"/api/voices/{vid}").status_code == 200
    assert app.get("/api/state").json()["voices"] == []


def test_making_needs_recordings_and_consent(app, monkeypatch):
    started = []
    monkeypatch.setattr(jobs.Maker, "start", lambda self, vid: started.append(vid))
    body = dict(name="声", consent=True)
    assert "音声を選んで" in app.post("/api/voices", json=body).json()["detail"]
    r = app.post("/api/recording/voice", content=recording()).json()
    assert r["ok"] and r["speech"] > 5
    assert "録音して" in app.post("/api/voices", json=body).json()["detail"]
    assert app.post("/api/recording/me", content=recording(8)).json()["ok"]
    assert app.post("/api/voices", json=body | dict(consent=False)).status_code == 400
    assert not started
    vid = app.post("/api/voices", json=body).json()["id"]
    assert started == [vid]
    assert sorted(f.name for f in (paths.WORK / vid).iterdir()) == ["job.json", "me.wav", "voice.wav"]
    assert app.get("/api/state").json()["job"]["status"] == "stopped"
    app.post("/api/job/discard")
    assert app.get("/api/state").json()["job"] is None and not (paths.WORK / vid).exists()


def test_useless_recordings_are_refused(app):
    for x in (recording(3), recording(10, level=0)):
        r = app.post("/api/recording/voice", content=x).json()
        assert not r["ok"] and r["messages"][0]["level"] == "stop"
    assert not app.post("/api/recording/voice", content=b"not audio").json()["ok"]


def test_stream_settings_do_not_touch_each_other():
    from types import SimpleNamespace as N
    import torch
    e = N(s=N(device=torch.device("cpu")), v=N(info=dict(pitch=5), hiss={}), t=TIMINGS["fast"], total=361, fade=1920, short=True)
    s = Stream(e)
    assert s.key == 5 and s.loudness and s.gate is None and s.taps is None
    s.set(gate=-40)
    keep = s.gate
    s.set(gate=-30, key=-2, taps=0)
    assert s.gate is keep and s.gate.threshold == -30 and s.key == -2 and s.taps
    s.settings["key"] = None
    s.attach(e)
    assert s.key == 5 and s.gate and s.taps


def test_a_crashed_job_says_so(app, monkeypatch):
    import subprocess
    import sys
    maker = app.app.state.maker
    work = paths.WORK / "0123456789ab"
    work.mkdir(parents=True)
    (work / "job.json").write_text(json.dumps(dict(id=work.name, name="声")))
    real = subprocess.Popen
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda c, **k: real([sys.executable, "-c", "raise SystemExit(1)"], **k))
    maker.start(work.name)
    maker.process.wait(20)
    q = app.get("/api/state").json()["job"]
    assert q["status"] == "failed" and q["error"]


def test_unused_recordings_are_removed_at_the_next_start(app):
    for name in ("uploads", "0123456789ab"):
        (paths.WORK / name).mkdir(parents=True)
        (paths.WORK / name / "voice.wav").write_bytes(b"x")
    (paths.WORK / "0123456789ab" / "job.json").write_text("{}")
    library.tidy()
    assert [f.name for f in paths.WORK.iterdir()] == ["0123456789ab"]


def test_more_readers_only_where_they_fit(monkeypatch):
    from types import SimpleNamespace as N
    from voxair.make import speak

    def fit(gpu, ram, cores, lines=100):
        monkeypatch.setattr(speak.torch.cuda, "mem_get_info", lambda: (gpu * 2 ** 30, 0))
        monkeypatch.setattr(speak.psutil, "virtual_memory", lambda: N(available=ram * 2 ** 30))
        monkeypatch.setattr(speak.os, "cpu_count", lambda: cores)
        return speak.readers(lines)
    assert fit(3.3, 30, 16) == 1
    assert fit(7.5, 30, 16) == 2
    assert fit(22, 9, 16) == 1
    assert fit(22, 60, 16) == 3
    assert fit(22, 60, 16, lines=8) == 1


def test_making_ends_when_the_app_is_killed(tmp_path):
    import subprocess
    import sys

    import psutil
    child = "import threading, time, os; from voxair.make.run import stay_with; threading.Thread(target=stay_with, args=[os.getppid()], daemon=True).start(); print(os.getpid(), flush=True); time.sleep(60)"
    app = subprocess.Popen([sys.executable, "-c", f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"],
                           stdout=subprocess.PIPE, text=True, cwd=paths.ROOT)
    pid = int(app.stdout.readline())
    assert psutil.pid_exists(pid)
    app.kill()
    app.wait()
    gone, alive = psutil.wait_procs([psutil.Process(pid)] if psutil.pid_exists(pid) else [], 15)
    assert not alive
