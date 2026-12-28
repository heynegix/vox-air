"""python -m voxair [--port 8765] [--no-browser]"""
import argparse
import os
import socket
import sys
import warnings


def main():
    ap = argparse.ArgumentParser(prog="voxair")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore", category=FutureWarning)
    url = f"http://localhost:{a.port}/"
    from .server import create_app, open_browser
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            print(f"VOX Airはもう開いています: {url}")
            if not a.no_browser:
                open_browser(url).join()
            return
    if os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import uvicorn
    app = create_app(port=a.port)
    print(f"\n  VOX Air を開いています: {url}\n  使っている間は、この画面を閉じないでください。終わるときは Ctrl+C を押します。\n", flush=True)
    if not a.no_browser:
        open_browser(url)
    try:
        uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning", ws_max_size=2 ** 20)
    finally:
        app.state.maker.cancel()


if __name__ == "__main__":
    main()
