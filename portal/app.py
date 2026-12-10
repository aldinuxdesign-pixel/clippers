"""autoclip portal: a local web UI for autoclip.

Run:  python -m portal            (then open http://localhost:8000)
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parent.parent          # folder that holds autoclip/
STATIC = Path(__file__).resolve().parent / "static"
DATA = Path(os.environ.get("AUTOCLIP_DATA", ROOT / "portal_data"))
JOBS_DIR, UPLOADS, CACHE = DATA / "jobs", DATA / "uploads", DATA / "cache"
for d in (JOBS_DIR, UPLOADS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(_app):
    _recover()
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(title="autoclip portal", lifespan=_lifespan)
_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()
_procs: dict[str, subprocess.Popen] = {}

# ------------------------------------------------------------------ jobs on disk

def _job_path(jid: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", jid):
        raise HTTPException(404, "job not found")
    return JOBS_DIR / jid


def load_job(jid: str) -> dict:
    p = _job_path(jid) / "job.json"
    if not p.exists():
        raise HTTPException(404, "job not found")
    return json.loads(p.read_text(encoding="utf-8"))


def save_job(job: dict) -> None:
    p = _job_path(job["id"]) / "job.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def update_job(jid: str, **kw) -> dict:
    with _lock:
        job = load_job(jid)
        job.update(kw)
        save_job(job)
        return job

# ------------------------------------------------------------------ options -> CLI flags

NUM = {"min_clips": (1, 30), "max_clips": (1, 30), "min_len": (5, 180),
       "max_len": (10, 300), "ideal_len": (5, 240), "words_per_line": (1, 6),
       "zoom_amount": (0, 0.4)}
CHOICE = {"layout": {"auto", "face", "blur", "center"}, "style": {"bold", "clean", "minimal"},
          "transcriber": {"auto", "whisper", "captions"}, "device": {"auto", "cpu", "cuda"},
          "whisper_model": {"tiny", "base", "small", "medium", "large-v3"}}
FLAGS = {"no_ai", "no_hook", "no_zoom", "no_progress", "no_credit", "no_captions",
         "no_uppercase"}


def build_args(opts: dict) -> list[str]:
    args: list[str] = []
    for k, (lo, hi) in NUM.items():
        if opts.get(k) not in (None, ""):
            v = float(opts[k])
            if not lo <= v <= hi:
                raise HTTPException(400, f"{k} must be between {lo} and {hi}")
            args += [f"--{k.replace('_', '-')}", str(int(v) if v.is_integer() else v)]
    for k, allowed in CHOICE.items():
        if opts.get(k):
            if opts[k] not in allowed:
                raise HTTPException(400, f"bad value for {k}")
            args += [f"--{k.replace('_', '-')}", opts[k]]
    for k in ("lang",):
        if opts.get(k):
            if not re.fullmatch(r"[a-z]{2,3}", opts[k]):
                raise HTTPException(400, "language must be a code like id or en")
            args += ["--lang", opts[k]]
    if opts.get("out_lang"):
        if not re.fullmatch(r"[\w \-]{2,30}", opts["out_lang"]):
            raise HTTPException(400, "bad output language")
        args += ["--out-lang", opts["out_lang"]]
    for k in ("highlight", "emphasis_color"):
        if opts.get(k):
            v = opts[k].lstrip("#")
            if not re.fullmatch(r"[0-9a-fA-F]{6}", v):
                raise HTTPException(400, f"{k} must be a hex colour")
            args += [f"--{k.replace('_', '-')}", v.upper()]
    if opts.get("cookies_from_browser"):
        if opts["cookies_from_browser"] not in {"chrome", "firefox", "edge", "safari", "brave", "opera", "chromium"}:
            raise HTTPException(400, "unsupported browser")
        args += ["--cookies-from-browser", opts["cookies_from_browser"]]
    for k in FLAGS:
        if opts.get(k):
            args.append(f"--{k.replace('_', '-')}")
    return args

# ------------------------------------------------------------------ worker

STAGE_RANGE = {1: (0, 8), 2: (8, 45), 3: (45, 55), 4: (55, 57), 5: (57, 99)}
STAGE_LABEL = {1: "Mengunduh video", 2: "Membuat transkrip", 3: "Mencari momen terbaik",
               4: "Cek hak cipta", 5: "Merender klip"}


def _progress(job: dict, line: str) -> dict:
    m = re.match(r"^(\d)/5\s+(.*)", line)
    if m:
        st = int(m.group(1))
        return {"stage": st, "stage_label": STAGE_LABEL.get(st, m.group(2)),
                "progress": STAGE_RANGE[st][0]}
    st = job.get("stage", 0)
    m = re.match(r"^\s+\.\.\.(\d+)%", line)                 # whisper progress
    if m and st == 2:
        lo, hi = STAGE_RANGE[2]
        return {"progress": lo + (hi - lo) * int(m.group(1)) / 100}
    m = re.match(r"^\s+\[(\d+)/(\d+)\]", line)              # rendering clip i/n
    if m and st == 5:
        i, n = int(m.group(1)), int(m.group(2))
        lo, hi = STAGE_RANGE[5]
        return {"progress": lo + (hi - lo) * (i - 1) / n, "stage_label": f"Merender klip {i} dari {n}"}
    return {}


def run_job(jid: str) -> None:
    job = load_job(jid)
    if job["status"] != "queued":
        return
    jdir = _job_path(jid)
    out = jdir / "out"
    cmd = [sys.executable, "-u", "-m", "autoclip", job["input"], "-o", str(out),
           "--cache-dir", str(CACHE)] + job["args"]
    update_job(jid, status="running", started=time.time(), stage=0,
               stage_label="Menyiapkan", progress=1)
    log = open(jdir / "log.txt", "a", encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    popen_kw = {"start_new_session": True} if os.name != "nt" else {}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env, **popen_kw)
    _procs[jid] = proc
    last_save = 0.0
    pending: dict = {}
    for raw in proc.stdout:
        for line in raw.replace("\r", "\n").splitlines():
            log.write(line + "\n")
            log.flush()
            ch = _progress({**job, **pending}, line)
            if ch:
                pending.update(ch)
        if pending and time.time() - last_save > 0.5:
            job = update_job(jid, **pending)
            pending, last_save = {}, time.time()
    proc.wait()
    log.close()
    _procs.pop(jid, None)
    if pending:
        job = update_job(jid, **pending)
    if load_job(jid)["status"] == "cancelled":
        return
    clips_json = next(out.glob("*/clips.json"), None) if out.exists() else None
    if proc.returncode == 0 and clips_json:
        update_job(jid, status="done", progress=100, stage_label="Selesai",
                   finished=time.time(), result=str(clips_json.parent.relative_to(jdir)))
    else:
        tail = (jdir / "log.txt").read_text(encoding="utf-8").strip().splitlines()[-8:]
        err = next((l for l in reversed(tail) if l.startswith("error")), tail[-1] if tail else "failed")
        update_job(jid, status="failed", finished=time.time(), error=err)


def worker() -> None:
    while True:
        jid = _queue.get()
        try:
            run_job(jid)
        except Exception as e:  # keep the worker alive
            try:
                update_job(jid, status="failed", error=f"portal error: {e}")
            except Exception:
                pass


def _recover() -> None:
    """On start: jobs that were running when the portal stopped are marked failed;
    queued ones are queued again."""
    for p in sorted(JOBS_DIR.glob("*/job.json"), key=lambda p: p.stat().st_mtime):
        job = json.loads(p.read_text(encoding="utf-8"))
        if job["status"] == "running":
            job.update(status="failed", error="portal was restarted while this job ran")
            save_job(job)
        elif job["status"] == "queued":
            _queue.put(job["id"])


# ------------------------------------------------------------------ API

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    def has(mod):
        try:
            __import__(mod)
            return True
        except Exception:
            return False
    cfg = Path.home() / ".config" / "anthropic"
    claude = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                  or (cfg.is_dir() and any(cfg.iterdir())))
    cv_ok = False
    try:
        import cv2
        cv_ok = hasattr(cv2, "CascadeClassifier")
    except Exception:
        pass
    return {"ffmpeg": bool(shutil.which("ffmpeg")), "ytdlp": has("yt_dlp"),
            "whisper": has("faster_whisper"), "opencv": cv_ok,
            "anthropic": has("anthropic"), "claude": claude,
            "queue": _queue.qsize(), "running": list(_procs)}


@app.post("/api/jobs")
async def create_job(url: str = Form(""), options: str = Form("{}"),
                     file: UploadFile | None = File(None)):
    try:
        opts = json.loads(options or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "options must be JSON")
    args = build_args(opts)
    jid = uuid.uuid4().hex[:12]
    jdir = JOBS_DIR / jid
    jdir.mkdir(parents=True)
    if file is not None and file.filename:
        name = re.sub(r"[^\w.\- ]", "_", Path(file.filename).name)[:120] or "video.mp4"
        dest = UPLOADS / jid
        dest.mkdir()
        path = dest / name
        with open(path, "wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        inp, label = str(path), name
    else:
        url = url.strip()
        if not re.match(r"^https?://", url):
            shutil.rmtree(jdir)
            raise HTTPException(400, "paste a YouTube link or choose a video file")
        inp, label = url, url
    job = {"id": jid, "created": time.time(), "status": "queued", "input": inp,
           "label": label, "options": opts, "args": args, "progress": 0,
           "stage": 0, "stage_label": "Menunggu antrian"}
    save_job(job)
    _queue.put(jid)
    return job


@app.get("/api/jobs")
def list_jobs():
    jobs = []
    for p in JOBS_DIR.glob("*/job.json"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        j.update(_result_summary(j))
        jobs.append(j)
    jobs.sort(key=lambda j: -j["created"])
    return jobs


def _result_summary(job: dict) -> dict:
    if job.get("status") != "done":
        return {}
    cj = _job_path(job["id"]) / job["result"] / "clips.json"
    try:
        d = json.loads(cj.read_text(encoding="utf-8"))
        return {"title": d["source"]["title"], "n_clips": len(d["clips"])}
    except Exception:
        return {}


@app.get("/api/jobs/{jid}")
def get_job(jid: str, log_lines: int = 60):
    job = load_job(jid)
    lp = _job_path(jid) / "log.txt"
    job["log"] = lp.read_text(encoding="utf-8").splitlines()[-log_lines:] if lp.exists() else []
    if job["status"] == "done":
        d = json.loads((_job_path(jid) / job["result"] / "clips.json").read_text(encoding="utf-8"))
        base = f"/files/{jid}/"
        for c in d["clips"]:
            c["url"] = base + c["file"]
            c["srt_url"] = base + Path(c["file"]).with_suffix(".srt").name
        job["result_data"] = d
    return job


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str):
    job = load_job(jid)
    if job["status"] not in ("queued", "running"):
        return job
    job = update_job(jid, status="cancelled", stage_label="Dibatalkan", finished=time.time())
    proc = _procs.get(jid)
    if proc and proc.poll() is None:
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except Exception:
            proc.kill()
    return job


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    job = load_job(jid)
    if job["status"] in ("running",):
        raise HTTPException(409, "cancel the job first")
    if job["status"] == "queued":
        update_job(jid, status="cancelled")
    shutil.rmtree(_job_path(jid), ignore_errors=True)
    shutil.rmtree(UPLOADS / jid, ignore_errors=True)
    return {"deleted": jid}


@app.get("/files/{jid}/{name}")
def get_file(jid: str, name: str):
    job = load_job(jid)
    if job.get("status") != "done" or "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(404)
    p = _job_path(jid) / job["result"] / name
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/jobs/{jid}/zip")
def zip_job(jid: str):
    job = load_job(jid)
    if job.get("status") != "done":
        raise HTTPException(404)
    folder = _job_path(jid) / job["result"]
    zp = _job_path(jid) / f"clips_{jid}.zip"
    if not zp.exists():
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(folder.iterdir()):
                if f.suffix in (".mp4", ".srt", ".txt", ".json", ".html"):
                    z.write(f, f.name)
    return FileResponse(zp, filename=f"{folder.name}_clips.zip")


@app.exception_handler(HTTPException)
async def _http_err(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
