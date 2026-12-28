"""The local web server: the page, the voice list, voice creation and the live audio stream.

Only this PC can reach it. Requests that carry another host name or come from another site are refused.
"""
import asyncio
import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, jobs, library

WEB = Path(__file__).resolve().parent / "web"
LIMITS = {"gate": (-100, 0), "lively": (1, 1.6), "loudness": (0, 1), "usual": (-60, 80), "taps": (-30, 12), "key": (-24, 24)}
MAX_UPLOAD = 200 * 2 ** 20


def gpu():
    """Name and free memory of the first NVIDIA GPU, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        name, total, free = (q.strip() for q in r.stdout.splitlines()[0].split(","))
        return dict(name=name, total=int(total), free=int(free))
    except (IndexError, ValueError, OSError, subprocess.TimeoutExpired):
        return None


class Live:
    """The conversion engine. It is loaded when it is first needed; one conversation at a time."""

    def __init__(self):
        self.shared = self.voice = None
        self.engines = {}
        self.work = ThreadPoolExecutor(1, thread_name_prefix="voice")
        self.busy = False

    def engine(self, voice_id, timing):
        from . import convert
        if self.shared is None:
            self.shared = convert.Shared()
            if self.shared.device.type != "cuda":
                self.shared = None
                raise RuntimeError("NVIDIA GPUが見つかりません。ドライバーが入っているか確認してください。")
        folder = library.folder(voice_id)
        if self.voice is None or self.voice.info["id"] != voice_id:
            if self.voice is not None:
                self.shared.graphs.forget(self.voice.g)
            self.engines, self.voice = {}, None
            self.voice = convert.Voice(folder, self.shared)
        self.voice.info = library.read(voice_id)
        if timing not in self.engines:
            self.engines[timing] = convert.Engine(self.shared, self.voice, convert.TIMINGS[timing])
        return self.engines[timing]

    def stream(self, engine):
        from . import convert
        return convert.Stream(engine)


def settings(msg):
    """Check a settings message from the page."""
    out = {}
    for k, v in msg.items():
        if k == "type":
            continue
        if k == "sound":
            if v not in ("plain", "smooth", "smoother", "clean"):
                raise ValueError(k)
        elif k in LIMITS:
            lo, hi = LIMITS[k]
            if v is None and k in ("gate", "usual", "taps", "key"):
                pass
            elif type(v) not in (int, float) or not lo <= v <= hi:
                raise ValueError(k)
        else:
            raise ValueError(k)
        out[k] = v
    return out


def create_app(live=None, port=8765):
    app = FastAPI(title="VOX Air", docs_url=None, redoc_url=None, openapi_url=None)
    live = live or Live()
    maker = jobs.Maker(lambda: live.busy)
    app.state.maker, app.state.live = maker, live
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def local(headers):
        origin = headers.get("origin")
        return headers.get("host") in hosts and (origin is None or origin.split("://")[-1] in hosts)

    @app.middleware("http")
    async def only_this_pc(request: Request, call_next):
        if not local(request.headers):
            return JSONResponse({"detail": "このPCからしか使えません。"}, 403)
        r = await call_next(request)
        r.headers["Cache-Control"] = "no-store"
        r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'"
        r.headers["X-Content-Type-Options"] = "nosniff"
        return r

    @app.exception_handler(library.Problem)
    async def problem(_, e):
        return JSONResponse({"detail": str(e)}, 400)

    @app.get("/api/state")
    def state():
        return dict(version=__version__, gpu=gpu(), voices=library.all(), job=maker.state(), live=live.busy)

    async def wav(request, name):
        size = int(request.headers.get("content-length") or 0)
        if not 0 < size <= MAX_UPLOAD:
            raise HTTPException(413, "ファイルが大きすぎます。")
        part = library.upload_path(name)
        with open(part, "wb") as f:
            async for c in request.stream():
                f.write(c)
                if f.tell() > MAX_UPLOAD:
                    raise HTTPException(413, "ファイルが大きすぎます。")
        return part

    @app.post("/api/recording/{kind}")
    async def recording(kind: str, request: Request):
        """Store and check a WAV: kind is `voice` (the voice to copy) or `me` (the person who will speak)."""
        if kind not in ("voice", "me"):
            raise HTTPException(404)
        part = await wav(request, kind)
        return await asyncio.to_thread(library.check_recording, kind, part)

    @app.post("/api/voices")
    async def create(request: Request):
        q = await request.json()
        if q.get("consent") is not True:
            raise HTTPException(400, "本人の声か、許可を得た声であることの確認が必要です。")
        vid = library.new(str(q.get("name", "")), q.get("mode"))
        maker.start(vid)
        return dict(id=vid)

    @app.post("/api/job/{action}")
    def job(action: str):
        if action == "cancel":
            maker.cancel()
        elif action == "resume":
            maker.resume()
        elif action == "discard":
            maker.discard()
        else:
            raise HTTPException(404)
        return maker.state()

    @app.patch("/api/voices/{vid}")
    async def change(vid: str, request: Request):
        return library.change(vid, await request.json())

    @app.delete("/api/voices/{vid}")
    def delete(vid: str):
        if live.busy and live.voice is not None and live.voice.info["id"] == vid:
            raise HTTPException(409, "使用中の声は消せません。先に停止してください。")
        library.delete(vid)
        return {}

    @app.get("/api/voices/{vid}/sample.wav")
    def sample(vid: str):
        f = library.folder(vid) / "sample.wav"
        if not f.is_file():
            raise HTTPException(404)
        return FileResponse(f, media_type="audio/wav")

    @app.websocket("/ws")
    async def ws(w: WebSocket):
        if not local(w.headers):
            await w.close(4403)
            return
        await w.accept()
        if live.busy:
            await w.send_json(dict(type="error", message="別のタブで使用中です。"))
            await w.close()
            return
        live.busy = True
        loop = asyncio.get_running_loop()
        on_gpu = lambda f, *a: loop.run_in_executor(live.work, f, *a)
        try:
            await _talk(w, live, on_gpu)
        except (WebSocketDisconnect, RuntimeError) as e:
            if not isinstance(e, WebSocketDisconnect) and "disconnect" not in str(e) and "close message" not in str(e):
                await _tell(w, str(e))
        except library.Problem as e:
            await _tell(w, str(e))
        except Exception as e:  # the page must always learn why the sound stopped
            import traceback
            traceback.print_exc()
            await _tell(w, f"変換エンジンでエラーが起きました（{type(e).__name__}）。")
        finally:
            live.busy = False

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


async def _tell(w, text):
    try:
        await w.send_json(dict(type="error", message=text))
        await w.close()
    except Exception:
        pass


async def _talk(w, live, on_gpu):
    """Text frames carry commands, binary frames 48 kHz mono 16-bit audio in both directions."""
    engine = stream = None
    waiting, times = np.zeros(0, "<i2"), []
    while True:
        m = await w.receive()
        if m["type"] == "websocket.disconnect":
            return
        if m.get("text"):
            q = json.loads(m["text"])
            kind = q.get("type")
            if kind == "voice":
                await w.send_json(dict(type="loading"))
                engine = await on_gpu(live.engine, str(q.get("id")), q.get("timing") if q.get("timing") in ("steady", "fast") else "fast")
                if stream is None:
                    stream = await on_gpu(live.stream, engine)
                else:
                    stream.settings["key"] = None
                    await on_gpu(stream.attach, engine)
                waiting, times = waiting[:0], []
                await w.send_json(dict(type="ready", block=engine.block, lag=engine.t.lag_ms, key=stream.key))
            elif kind == "set" and stream is not None:
                try:
                    await on_gpu(lambda: stream.set(**settings(q)))
                except ValueError as e:
                    await w.send_json(dict(type="error", message=f"設定の値が正しくありません（{e}）。"))
            elif kind == "ping":
                await w.send_json(dict(type="pong", t=q.get("t")))
        elif m.get("bytes") and stream is not None:
            waiting = np.concatenate([waiting, np.frombuffer(m["bytes"][:len(m["bytes"]) // 2 * 2], "<i2")])
            while len(waiting) >= engine.block:
                x, waiting = waiting[:engine.block], waiting[engine.block:]
                t = time.perf_counter()
                y = await on_gpu(engine.process, stream, x.astype(np.float32) / 32768)
                times.append((time.perf_counter() - t) * 1000)
                await w.send_bytes(np.clip(y * 32768, -32768, 32767).astype("<i2").tobytes())
                if len(times) >= 10:
                    ld = stream.loudness
                    await w.send_json(dict(type="stats", ms=round(float(np.median(times)), 1), worst=round(max(times), 1),
                                           usual=round(ld.usual, 1) if ld and ld.usual is not None and ld.heard > 500 else None))
                    times = []


def open_browser(url):
    import webbrowser
    t = threading.Timer(1.0, webbrowser.open, [url])
    t.start()
    return t
