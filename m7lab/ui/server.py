r"""Local web UI server for the M7 lab pipeline.

Stdlib only, so it also runs on the Raspberry Pi 3B+ later. Only whitelisted pipeline
steps can be launched; no arbitrary command execution. Binds to 127.0.0.1 by default.

Run from the project root:
    .\.venv\Scripts\python.exe -m m7lab.ui            (opens http://127.0.0.1:8765)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
RESULTS = ROOT / "results"
UI_CACHE = RESULTS / "_ui"
DATA = {"raw": ROOT / "Fotolar" / "CR2", "jpg": ROOT / "Fotolar" / "JPG"}
SOURCES = ("raw", "jpg")
RESULT_EXT = {".png", ".jpg", ".csv", ".md", ".json", ".txt", ".log", ".ini", ".wcs"}

# Whitelisted pipeline steps. "needs" lists files that must exist before the step is offered.
STEPS = [
    {"id": "env", "stage": 0, "title": "Ortamı kontrol et",
     "about": "Paket sürümleri, bir CR2 ve bir JPEG okuma denemesi, EXIF zamanı, ASTAP ve veritabanı.",
     "args": ["scripts/check_env.py"], "needs": ["scripts/check_env.py"], "source": False},
    {"id": "tests", "stage": 1, "title": "Birim testlerini çalıştır",
     "about": "Sentetik yıldızlarla merkezleme ve kayma kodunun doğruluğunu sınar.",
     "args": ["-m", "pytest", "-q", "tests"], "needs": ["tests/test_centroid.py"], "source": False},
    {"id": "synth", "stage": 1, "title": "Sentetik merkezleme taraması",
     "about": "Bilinen konumlu Gauss yıldızlarda merkezleme hatası; SNR ve odak bulanıklığına göre.",
     "args": ["-m", "m7lab.cli", "synth"], "needs": ["m7lab/cli.py", "m7lab/synth.py"], "source": False},
    {"id": "hotpix", "stage": 2, "title": "Sıcak piksel maskesi",
     "about": "Karelerin en az yarısında B + 3σ üstünde kalan (yerinde duran) pikselleri bulur. CR2 ≈ 1 dk, JPEG ≈ 2 dk.",
     "args": ["-m", "m7lab.cli", "hotpix"], "needs": ["m7lab/cli.py", "m7lab/hotpix.py"], "source": True},
    {"id": "detect", "stage": 2, "title": "Örnek karede yıldız tespiti",
     "about": "Ortadaki karede arka plan haritası, k = 3/5/8 için yıldız sayısı ve işaretli görüntü.",
     "args": ["-m", "m7lab.cli", "detect"], "needs": ["m7lab/cli.py", "m7lab/detect.py"], "source": True},
    {"id": "analyze", "stage": 3, "title": "Kayma analizi (50 kare)",
     "about": "Tüm karelerde tespit, merkezleme, referans kareye eşleme ve kayma hızı. CR2 ≈ 3 dk, JPEG ≈ 6 dk.",
     "args": ["-m", "m7lab.cli", "analyze"], "needs": ["m7lab/cli.py", "m7lab/drift.py"], "source": True},
    {"id": "solve", "stage": 4, "title": "Plate solving (ASTAP)",
     "about": "Her kareyi ipuçlu, her 5. kareyi ipucusuz, ilk kareyi kör çözer; ölçek, odak uzaklığı, RA eğimi.",
     "args": ["-m", "m7lab.cli", "solve"], "needs": ["m7lab/cli.py", "m7lab/solve.py"], "source": True},
    {"id": "annotate", "stage": 4, "title": "Çözülmüş kareyi işaretle",
     "about": "Ortadaki fotoğrafın üstüne RA/Dec ızgarası, yıldız adları, eşleşen yıldızlar ve kayma yönü çizer.",
     "args": ["-m", "m7lab.cli", "annotate"], "needs": ["m7lab/cli.py", "m7lab/annotate.py"], "source": True},
    {"id": "report", "stage": 5, "title": "Rapor ve RAW–JPEG karşılaştırması",
     "about": "İki kaynağın analiz ve çözüm sonuçlarını birleştirir: grafikler, kare başına CSV, summary.md.",
     "args": ["-m", "m7lab.cli", "report"], "needs": ["m7lab/cli.py", "m7lab/report.py"], "source": False},
]
STEP_BY_ID = {s["id"]: s for s in STEPS}


def step_ready(step: dict) -> bool:
    return all((ROOT / p).exists() for p in step["needs"])


def step_args(step: dict, source: str) -> list[str]:
    args = list(step["args"])
    if step["source"]:
        args += ["--source", source]
    return args


def step_command(step: dict, source: str) -> str:
    """The PowerShell command a user would type in the project root to run the same step."""
    py = r".\.venv\Scripts\python.exe" if os.name == "nt" else ".venv/bin/python"
    parts = [a.replace("/", "\\") if os.name == "nt" and a.endswith(".py") else a
             for a in step_args(step, source)]
    return " ".join([py] + parts)


# ---------------------------------------------------------------- environment status
def astap_status() -> dict:
    cands = [Path(r"C:\Program Files\astap\astap_cli.exe"),
             ROOT / "tools" / "astap_cli" / "astap_cli.exe",
             Path(r"C:\Program Files\astap\astap.exe")]
    exe = next((str(c) for c in cands if c.is_file()), None) or shutil.which("astap_cli")
    dbs: list[str] = []
    for d in {Path(r"C:\Program Files\astap"), ROOT / "tools" / "astap_cli"}:
        if d.is_dir():
            dbs += [p.name[:3].upper() for p in d.iterdir() if p.suffix[1:].isdigit()]
    return {"exe": exe, "databases": sorted(set(dbs))}


def first_frame() -> dict | None:
    jpgs = sorted(DATA["jpg"].glob("*.JPG"))
    if not jpgs:
        return None
    info = {"name": jpgs[0].name}
    try:
        from PIL import Image
        with Image.open(jpgs[0]) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            info.update({
                "time": sub.get(36867),
                "exposure": float(sub.get(33434)) if sub.get(33434) else None,
                "iso": sub.get(34855),
                "focal": float(sub.get(37386)) if sub.get(37386) else None,
                "fnumber": float(sub.get(33437)) if sub.get(33437) else None,
                "model": ex.get(272),
            })
    except Exception:  # noqa: BLE001 - status page must never fail because of EXIF
        pass
    return info


def status() -> dict:
    return {
        "python": platform.python_version(),
        "in_venv": sys.prefix != sys.base_prefix,
        "host": f"{platform.system()} {platform.release()}",
        "counts": {k: len(list(v.glob("*.CR2" if k == "raw" else "*.JPG"))) for k, v in DATA.items()},
        "astap": astap_status(),
        "frame": first_frame(),
        "steps": [{"id": s["id"], "stage": s["stage"], "title": s["title"], "about": s["about"],
                   "source": s["source"], "ready": step_ready(s),
                   "command": {src: step_command(s, src) for src in SOURCES}} for s in STEPS],
    }


# ---------------------------------------------------------------- plate preview
def plate_preview() -> Path | None:
    """Negative (black stars on light) preview of the first JPEG frame, cached."""
    jpgs = sorted(DATA["jpg"].glob("*.JPG"))
    if not jpgs:
        return None
    out = UI_CACHE / f"plate2_{jpgs[0].stem}.png"
    if out.is_file():
        return out
    import numpy as np
    from PIL import Image, ImageFilter
    with Image.open(jpgs[0]) as im:
        im.draft("L", (im.width // 2, im.height // 2))  # fast JPEG DCT downscale
        im = im.convert("L")
        # remove the city-light gradient, then keep only what rises above the noise
        bg = im.reduce(16).filter(ImageFilter.MedianFilter(5)).resize(im.size, Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) - np.asarray(bg, dtype=np.float32)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
        a = np.asarray(img.reduce(2), dtype=np.float32)
    lo, hi = np.percentile(a, [90.0, 99.95])
    a = np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) ** 0.7
    neg = (235 - a * 215).astype(np.uint8)  # pale glass -> dark emulsion
    UI_CACHE.mkdir(parents=True, exist_ok=True)
    Image.fromarray(neg).save(out, optimize=True)
    return out


# ---------------------------------------------------------------- job runner
class Job:
    def __init__(self, step: dict, source: str):
        self.step = step
        self.source = source
        self.command = step_command(step, source)
        self.lines: list[str] = []
        self.state = "running"
        self.code: int | None = None
        self.started = time.time()
        self.ended: float | None = None
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        self.proc = subprocess.Popen(
            [sys.executable, *step_args(step, source)], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()

    @property
    def key(self) -> str:
        return job_key(self.step, self.source)

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))
            if len(self.lines) > 5000:
                del self.lines[:1000]
        self.code = self.proc.wait()
        self.ended = time.time()
        if self.state == "running":
            self.state = "done" if self.code == 0 else "failed"
        self._save()

    def _save(self) -> None:
        """Keep the console text of every UI run in results/logs/ui_<step>[_<source>].log."""
        try:
            LOGS.mkdir(parents=True, exist_ok=True)
            name = "ui_" + self.key.replace("|", "_") + ".log"
            head = (f"# {self.command}\n# {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.started))}, "
                    f"{self.state}, exit code {self.code}, {self.ended - self.started:.1f} s (laptop, Windows 11)\n\n")
            (LOGS / name).write_text(head + "\n".join(self.lines) + "\n", encoding="utf-8")
        except OSError:
            pass

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.state = "stopped"
            self.proc.terminate()

    def view(self, since: int) -> dict:
        return {"key": self.key, "step": self.step["id"], "source": self.source, "command": self.command,
                "state": self.state, "code": self.code, "started": self.started,
                "elapsed": round((self.ended or time.time()) - self.started, 1),
                "total": len(self.lines), "lines": self.lines[since:]}


def job_key(step: dict, source: str) -> str:
    return f"{step['id']}|{source}" if step["source"] else step["id"]


class SavedRun:
    """A finished run read back from results/logs, so earlier outputs survive a server restart."""

    def __init__(self, step: dict, source: str, path: Path):
        raw = path.read_bytes()                     # PowerShell's *> writes UTF-16 with a BOM
        enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        text = raw.decode(enc, errors="replace").splitlines()
        self.step, self.source = step, source
        self.command = step_command(step, source)
        self.state, self.code, self.elapsed = "done", 0, 0.0
        self.started = path.stat().st_mtime
        if text and text[0].startswith("# "):                       # ui_*.log written by Job._save
            m = re.match(r"# .*?, (\w+), exit code (\S+), ([\d.]+) s", text[1] if len(text) > 1 else "")
            if m:
                self.state, self.elapsed = m.group(1), float(m.group(3))
                self.code = int(m.group(2)) if m.group(2).lstrip("-").isdigit() else None
            text = text[3:]
        else:                                                         # run_all.ps1 logs
            m = next((re.search(r"done in ([\d.]+) s", ln) for ln in reversed(text) if "done in" in ln), None)
            if m:
                self.elapsed = float(m.group(1))
        self.lines = text

    key = property(lambda self: job_key(self.step, self.source))

    def view(self, since: int) -> dict:
        return {"key": self.key, "step": self.step["id"], "source": self.source, "command": self.command,
                "state": self.state, "code": self.code, "started": self.started, "elapsed": self.elapsed,
                "total": len(self.lines), "lines": self.lines[since:], "saved": True}


def load_saved_runs() -> dict:
    """Newest log per step/source: ui_<step>[_<src>].log (UI runs) or <step>[_<src>].log (run_all.ps1)."""
    runs: dict = {}
    if not LOGS.is_dir():
        return runs
    for step in STEPS:
        for src in (SOURCES if step["source"] else [None]):
            base = step["id"] + (f"_{src}" if src else "")
            cands = [p for p in (LOGS / f"ui_{base}.log", LOGS / f"{base}.log") if p.is_file()]
            if cands:
                p = max(cands, key=lambda c: c.stat().st_mtime)
                try:
                    r = SavedRun(step, src or "raw", p)
                    runs[r.key] = r
                except OSError:
                    pass
    return runs


JOB: Job | None = None
JOB_LOCK = threading.Lock()
LOGS = RESULTS / "logs"
HISTORY: dict = load_saved_runs()   # last run of every step (and source); reloaded from results/logs


def list_results() -> list[dict]:
    if not RESULTS.is_dir():
        return []
    def shown(p: Path) -> bool:
        rel = p.relative_to(RESULTS).parts
        if rel[0] in ("_probe", "_ui", "logs"):          # scratch files; logs open via "Çıktıyı göster"
            return False
        if "solve" in rel[:-1] and p.suffix.lower() in (".ini", ".wcs"):   # one per frame and mode
            return False
        return True
    files = [p for p in RESULTS.rglob("*")
             if p.is_file() and p.suffix.lower() in RESULT_EXT and UI_CACHE not in p.parents and shown(p)]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"path": p.relative_to(RESULTS).as_posix(), "size": p.stat().st_size,
             "mtime": p.stat().st_mtime} for p in files[:200]]


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "m7lab-ui"

    def log_message(self, fmt: str, *args) -> None:  # keep the terminal quiet
        pass

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, base: Path) -> None:
        try:
            path = path.resolve()
            path.relative_to(base.resolve())
        except ValueError:
            return self.send_error(HTTPStatus.FORBIDDEN)
        if not path.is_file():
            return self.send_error(HTTPStatus.NOT_FOUND)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() in {".md", ".csv", ".log", ".ini", ".wcs", ".txt"}:
            ctype = "text/plain; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            return self._file(STATIC / "index.html", STATIC)
        if url.path.startswith("/static/"):
            return self._file(STATIC / unquote(url.path[len("/static/"):]), STATIC)
        if url.path == "/api/status":
            return self._json(status())
        if url.path == "/api/plate":
            p = plate_preview()
            return self._file(p, RESULTS) if p else self.send_error(HTTPStatus.NOT_FOUND)
        if url.path == "/api/job":
            since = int(q.get("since", ["0"])[0])
            key = q.get("key", [""])[0]
            job = HISTORY.get(key) if key else JOB
            return self._json(job.view(since) if job else {"state": "idle"})
        if url.path == "/api/jobs":
            return self._json([{k: v for k, v in j.view(0).items() if k != "lines"} for j in HISTORY.values()])
        if url.path == "/api/results":
            return self._json(list_results())
        if url.path.startswith("/results/"):
            return self._file(RESULTS / unquote(url.path[len("/results/"):]), RESULTS)
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        global JOB
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "İstek gövdesi JSON değil."}, 400)
        if url.path == "/api/run":
            step = STEP_BY_ID.get(body.get("step", ""))
            source = body.get("source", "raw")
            if step is None or source not in SOURCES:
                return self._json({"error": "Bilinmeyen adım veya kaynak."}, 400)
            if not step_ready(step):
                return self._json({"error": f"Bu adımın kodu henüz yok (Aşama {step['stage']})."}, 409)
            with JOB_LOCK:
                if JOB and JOB.state == "running":
                    return self._json({"error": "Önce çalışan adımın bitmesini bekleyin ya da durdurun."}, 409)
                JOB = Job(step, source)
                HISTORY[JOB.key] = JOB
            return self._json(JOB.view(0))
        if url.path == "/api/stop":
            if JOB:
                JOB.stop()
            return self._json({"ok": True})
        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="M7 lab local web UI")
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 only on a trusted network (e.g. the Pi hotspot)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}/"
    print(f"M7 lab UI running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if JOB:
            JOB.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
