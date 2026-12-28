"""Runs voice creation in the background, one at a time, and rests while somebody is talking."""
import json
import shutil
import subprocess
import sys
import threading
import time

import psutil

from . import library, paths


class Maker:
    def __init__(self, busy):
        self.busy, self.process, self.lock = busy, None, threading.Lock()
        self.paused = self.stopped = False
        library.tidy()
        threading.Thread(target=self._watch, daemon=True).start()

    def _job(self):
        """The unfinished job, if there is one."""
        jobs = sorted(paths.WORK.glob("*/job.json"), key=lambda f: f.stat().st_mtime)
        return jobs[-1].parent if jobs else None

    def running(self):
        return self.process is not None and self.process.poll() is None

    def state(self):
        work = self._job()
        if work is None:
            return None
        out = json.loads((work / "job.json").read_text(encoding="utf-8"))
        try:
            out.update(json.loads((work / "progress.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            out.update(step=0, steps=1, title="準備しています", fraction=0, text="")
        if self.running():
            out["status"] = "paused" if self.paused else "running"
        elif out.get("error"):
            out["status"] = "failed"
        elif self.process is not None and self.process.returncode and not self.stopped:
            out.update(status="failed", error="途中で終了してしまいました。もう一度「再開」を押してみてください。")
        else:
            out["status"] = "stopped"
        return out

    def start(self, vid):
        with self.lock:
            if self.running():
                raise library.Problem("ほかの声を作っている途中です。")
            work = paths.WORK / vid
            log = open(work / "log.txt", "ab")
            self.paused = self.stopped = False
            self.process = subprocess.Popen([sys.executable, "-m", "voxair.make.run", vid], cwd=paths.ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
            log.close()

    def resume(self):
        work = self._job()
        if work is not None and not self.running():
            p = work / "progress.json"
            if p.exists():
                q = json.loads(p.read_text(encoding="utf-8"))
                q.pop("error", None)
                library.write(p, q)
            self.start(work.name)

    def cancel(self):
        with self.lock:
            if not self.running():
                return
            self.stopped = True
            family = self._family()
            for p in family:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            self.process.wait(10)
            psutil.wait_procs(family, 10)  # Windows cannot delete files that are still in use

    def discard(self):
        self.cancel()
        work = self._job()
        if work is not None:
            (work / "job.json").unlink(missing_ok=True)  # whatever cannot be deleted now goes at the next start
            shutil.rmtree(work, ignore_errors=True)

    def _family(self):
        try:
            p = psutil.Process(self.process.pid)
            return [p, *p.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def _watch(self):
        quiet_since = 0
        while True:
            time.sleep(.5)
            if self.busy():
                quiet_since = time.time()
            want = self.busy() or (self.paused and time.time() - quiet_since < 15)  # short breaks do not restart the load
            with self.lock:
                if not self.running():
                    self.paused = False
                    continue
                if want or self.paused:
                    for p in self._family():
                        try:
                            p.suspend() if want else p.resume()
                        except psutil.Error:
                            pass
                self.paused = want
