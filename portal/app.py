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

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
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
    from autoclip.common import setup_ffmpeg
    setup_ffmpeg()      # puts an ffmpeg with libass first on PATH, for the jobs too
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
CHOICE = {"layout": {"auto", "split", "face", "fill", "band", "blur", "center"}, "style": {"bold", "clean", "minimal"},
          "transcriber": {"auto", "whisper", "captions"},
          "whisper_model": {"auto", "tiny", "base", "small", "medium", "large-v3",
                            "large-v3-turbo"},
          "device": {"auto", "cpu", "cuda"}}
CHOICE["vo_voice"] = {"am_michael", "am_fenrir", "am_puck", "af_heart", "af_bella",
                      "bm_george", "bf_emma"}
CHOICE["ai_effort"] = {"low", "medium", "high"}
CHOICE["content"] = {"stream", "cutscene"}
CHOICE["scan"] = {"auto", "full"}
CHOICE["max_height"] = {"1080", "720", "480"}
CHOICE["transition"] = {"fade", "fadeblack", "fadewhite", "dissolve", "smoothleft", "smoothup",
                        "zoomin", "circleopen", "radial"}
FLAGS = {"no_ai", "no_hook", "no_zoom", "no_progress", "no_captions", "no_uppercase",
         "no_hook_first", "no_voiceover", "no_bleep", "no_safety", "no_effects",
         "no_score", "no_credit"}


LOGOS = DATA / "logos"
LOGO_NAME = re.compile(r"[0-9a-f]{16}\.(png|jpg|jpeg|webp)")


def build_args(opts: dict) -> list[str]:
    args: list[str] = []
    if opts.get("logo"):
        name = str(opts["logo"])
        if not LOGO_NAME.fullmatch(name) or not (LOGOS / name).is_file():
            raise HTTPException(400, "logo not found: upload it again")
        args += ["--logo", str(LOGOS / name)]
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
    moods = opts.get("moods")
    if isinstance(moods, list):
        ok = [m for m in moods if m in {"funny", "sad", "awkward", "confused", "shocked",
                                        "wholesome"}]
        if not ok:
            raise HTTPException(400, "pick at least one mood")
        if len(ok) < 5:
            args += ["--moods", ",".join(ok)]
    if opts.get("creator"):
        v = str(opts["creator"]).strip()
        if not re.fullmatch(r"[^\x00-\x1f]{1,60}", v):
            raise HTTPException(400, "creator name: 1-60 characters")
        args += ["--creator", v]
    if opts.get("handle"):
        v = str(opts["handle"]).strip()
        if not re.fullmatch(r"@?[\w.\-]{1,40}", v):
            raise HTTPException(400, "handle should look like @name")
        args += ["--handle", v if v.startswith("@") else "@" + v]
    if opts.get("stream_url"):
        v = str(opts["stream_url"]).strip()
        if not re.fullmatch(r"https?://\S{4,300}", v):
            raise HTTPException(400, "stream link must start with http(s)://")
        args += ["--stream-url", v]
    if opts.get("cookies_from_browser"):
        if opts["cookies_from_browser"] not in {"chrome", "firefox", "edge", "safari", "brave", "opera", "chromium"}:
            raise HTTPException(400, "unsupported browser")
        args += ["--cookies-from-browser", opts["cookies_from_browser"]]
    for k in FLAGS:
        if opts.get(k):
            args.append(f"--{k.replace('_', '-')}")
    # the on-video credit is off by default; the checkbox sends no_credit: false to show it
    if opts.get("no_credit") is False:
        args.append("--credit")
    return args

# ------------------------------------------------------------------ worker

STAGE_RANGE = {1: (0, 8), 2: (8, 45), 3: (45, 55), 4: (55, 57), 5: (57, 99)}
STAGE_LABEL = {1: "Mengunduh video", 2: "Analisis suara, komentar & transkrip", 3: "Mencari momen terbaik",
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
    # --resume: a job run again (retry, or after a portal restart) keeps the clips it
    # picked and rendered before; downloads and transcripts come from the cache anyway
    cmd = [sys.executable, "-u", "-m", "autoclip", job["input"], "-o", str(out),
           "--cache-dir", str(CACHE), "--resume"] + job["args"]
    update_job(jid, status="running", started=time.time(), stage=0, error=None,
               stage_label="Menyiapkan", progress=1)
    log = open(jdir / "log.txt", "a", encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    popen_kw = {"start_new_session": True} if os.name != "nt" else {}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env, **popen_kw)
    _procs[jid] = proc
    update_job(jid, pid=proc.pid)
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


def _stop_pid(pid) -> None:
    """End a job process left over from before a restart (its log pipe is gone)."""
    if not pid:
        return
    try:
        if os.name != "nt":
            os.killpg(int(pid), signal.SIGTERM)
        else:
            os.kill(int(pid), signal.SIGTERM)
    except (OSError, ValueError):
        pass


def _recover() -> None:
    """On start: jobs that were running when the portal stopped go on from where they
    were (--resume: nothing done is done again); queued ones are queued again."""
    for p in sorted(JOBS_DIR.glob("*/job.json"), key=lambda p: p.stat().st_mtime):
        job = json.loads(p.read_text(encoding="utf-8"))
        if job["status"] == "running":
            _stop_pid(job.get("pid"))
            job.update(status="queued", stage_label="Dilanjutkan setelah portal restart")
            save_job(job)
            with open(p.parent / "log.txt", "a", encoding="utf-8") as f:
                f.write("\n--- portal restarted: going on from where the job stopped ---\n")
            _queue.put(job["id"])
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
    from autoclip.common import claude_code_exe
    claude = bool(claude_code_exe())   # runs on the user's Claude plan, no API billing
    cv_ok = False
    try:
        import cv2
        cv_ok = hasattr(cv2, "CascadeClassifier")
    except Exception:
        pass
    try:
        from autoclip.transcribe import _cuda_problem
        gpu_note = _cuda_problem()
    except Exception as e:
        gpu_note = str(e)
    from autoclip.common import setup_ffmpeg
    ff = setup_ffmpeg()
    return {"ffmpeg": bool(ff["path"]) and ff["libass"], "ffmpeg_note": ff["note"],
            "ytdlp": has("yt_dlp"),
            "whisper": has("faster_whisper"), "opencv": cv_ok,
            "anthropic": has("anthropic"), "claude": claude,
            "gpu": gpu_note is None, "gpu_note": gpu_note,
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


@app.post("/api/logo")
async def upload_logo(file: UploadFile = File(...)):
    """A logo image for the top of every clip; stored once by its content hash."""
    ext = Path(file.filename or "").suffix.lower().lstrip(".")
    if ext not in ("png", "jpg", "jpeg", "webp"):
        raise HTTPException(400, "logo must be a PNG, JPG or WebP image")
    data = await file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(400, "logo is larger than 5 MB")
    sigs = {"png": b"\x89PNG", "jpg": b"\xff\xd8", "jpeg": b"\xff\xd8", "webp": b"RIFF"}
    if not data.startswith(sigs[ext]):
        raise HTTPException(400, "that file is not a valid image")
    import hashlib
    name = f"{hashlib.sha256(data).hexdigest()[:16]}.{ext}"
    LOGOS.mkdir(parents=True, exist_ok=True)
    if not (LOGOS / name).exists():
        (LOGOS / name).write_bytes(data)
    return {"id": name}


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
        st = _load_status(jid)
        for i, c in enumerate(d["clips"]):
            c["url"] = base + c["file"]
            c["srt_url"] = base + Path(c["file"]).with_suffix(".srt").name
            c["status"] = st.get(str(i), {})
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


@app.post("/api/jobs/{jid}/retry")
def retry_job(jid: str):
    """Run a failed or cancelled job again from where it stopped."""
    job = load_job(jid)
    if job["status"] not in ("failed", "cancelled"):
        raise HTTPException(409, "only a failed or cancelled job can be retried")
    job = update_job(jid, status="queued", error=None, finished=None,
                     stage_label="Melanjutkan dari tahap terakhir")
    with open(_job_path(jid) / "log.txt", "a", encoding="utf-8") as f:
        f.write("\n--- retry: going on from where the job stopped ---\n")
    _queue.put(jid)
    return job


@app.post("/api/jobs/{jid}/rerender")
def rerender_job(jid: str):
    """Render every clip of a finished job again with the current code (camera,
    narration, layout...), keeping the download, transcript and Claude's picks."""
    job = load_job(jid)
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "the job is still running")
    plans = list((_job_path(jid) / "out").glob("*/plan.json"))
    if not plans:
        raise HTTPException(409, "this job has no saved clip plan: use Coba lagi or start it again")
    for p in plans:
        plan = json.loads(p.read_text(encoding="utf-8"))
        plan["done"] = {}                      # nothing counts as rendered any more
        p.write_text(json.dumps(plan, default=float), encoding="utf-8")
    # every clip is rendered with the job's settings again, so per-clip ones are dropped
    job = update_job(jid, status="queued", error=None, finished=None, clip_opts={},
                     stage_label="Render ulang dengan fitur terbaru")
    with open(_job_path(jid) / "log.txt", "a", encoding="utf-8") as f:
        f.write("\n--- render again: same clips, current camera, narration and layout ---\n")
    _queue.put(jid)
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


# ------------------------------------------------------------------ creators

CREATORS = ROOT / "creators.json"


def _read_creators() -> list[dict]:
    try:
        return json.loads(CREATORS.read_text(encoding="utf-8")).get("creators", [])
    except Exception:
        return []


@app.get("/api/creators")
def list_creators():
    return _read_creators()


@app.post("/api/creators")
async def save_creator(c: dict = Body(...)):
    name = str(c.get("name", "")).strip()
    if not 1 <= len(name) <= 60:
        raise HTTPException(400, "creator name: 1-60 characters")
    entry = {"name": name}
    for k, lim in (("handle", 40), ("stream_url", 300), ("permission", 300), ("rules_url", 300)):
        v = str(c.get(k, "") or "").strip()
        if len(v) > lim:
            raise HTTPException(400, f"{k} is too long")
        if v:
            entry[k] = v
    if entry.get("handle") and not entry["handle"].startswith("@"):
        entry["handle"] = "@" + entry["handle"]
    entry["match"] = [x for x in {name, entry.get("handle", "")} | set(c.get("match") or []) if x][:10]
    with _lock:
        items = [x for x in _read_creators() if x.get("name", "").lower() != name.lower()]
        items.append(entry)
        items.sort(key=lambda x: x["name"].lower())
        tmp = CREATORS.with_suffix(".tmp")
        tmp.write_text(json.dumps({"creators": items}, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CREATORS)
    return entry


# ------------------------------------------------------------------ re-render one clip

_rendering: set[str] = set()

# options a finished clip can change on its own (only how it is rendered, not which
# moment it is): checkbox name -> the job option it turns off
CLIP_TOGGLES = {"credit": "no_credit", "captions": "no_captions", "uppercase": "no_uppercase",
                "hook": "no_hook", "zoom": "no_zoom", "progress": "no_progress",
                "effects": "no_effects", "bleep": "no_bleep"}
CLIP_CHOICES = ("layout", "style", "transition")


def _clip_overrides(o: dict) -> dict:
    """The per-clip settings sent by a clip card, as job options."""
    if not isinstance(o, dict):
        raise HTTPException(400, "opts must be an object")
    out: dict = {}
    for k, neg in CLIP_TOGGLES.items():
        if k in o:
            out[neg] = not bool(o[k])
    for k in CLIP_CHOICES:
        if o.get(k):
            if o[k] not in CHOICE[k]:
                raise HTTPException(400, f"bad value for {k}")
            out[k] = o[k]
    if o.get("highlight"):
        v = str(o["highlight"]).lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", v):
            raise HTTPException(400, "highlight must be a hex colour")
        out["highlight"] = "#" + v.lower()
    return out


@app.post("/api/jobs/{jid}/clips/{idx}/render")
def rerender_clip(jid: str, idx: int, body: dict = Body(...)):
    """Render one clip again with a new narration line (or none) and its own settings
    (credit, captions, effects, layout...). Blocks ~1 minute."""
    job = load_job(jid)
    if job.get("status") != "done":
        raise HTTPException(409, "job is not finished")
    text = str(body.get("voiceover", "")).strip()
    if len(text) > 200 or any(ord(ch) < 32 for ch in text):
        raise HTTPException(400, "narration: one line, at most 200 characters")
    # this clip's settings: the job's, then what was set for it before, then this request
    over = {**(job.get("clip_opts") or {}).get(str(idx), {}),
            **_clip_overrides(body.get("opts") or {})}
    clip_args = build_args({**job["options"], **over}) if over else job["args"]
    voice = str(body.get("vo_voice") or "am_fenrir")
    if voice not in CHOICE["vo_voice"]:
        raise HTTPException(400, "unknown voice")
    key = f"{jid}/{idx}"
    with _lock:
        if key in _rendering:
            raise HTTPException(409, "this clip is already rendering")
        _rendering.add(key)
    try:
        outdir = _job_path(jid) / job["result"]
        vo = ["--voiceover", text] if "voiceover" in body else []
        cmd = [sys.executable, "-u", "-m", "autoclip.rerender", str(outdir), str(idx),
               *vo, "--vo-voice", voice, "--",
               job["input"], "-o", str(_job_path(jid) / "out"), "--cache-dir", str(CACHE)] + clip_args
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                           errors="replace", timeout=900, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        with open(_job_path(jid) / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"\n--- re-render clip {idx + 1} ---\n{r.stdout}")
        if r.returncode != 0:
            tail = [l for l in r.stdout.strip().splitlines() if l.strip()][-3:]
            raise HTTPException(500, "render failed: " + " | ".join(tail))
        (_job_path(jid) / f"clips_{jid}.zip").unlink(missing_ok=True)   # rebuilt on next download
        if over:
            with _lock:
                j2 = load_job(jid)
                j2.setdefault("clip_opts", {})[str(idx)] = over
                save_job(j2)
        d = json.loads((outdir / "clips.json").read_text(encoding="utf-8"))
        c = d["clips"][idx]
        c["clip_opts"] = over
        c["url"] = f"/files/{jid}/{c['file']}?v={int(time.time())}"
        return c
    finally:
        with _lock:
            _rendering.discard(key)


# ------------------------------------------------------------------ posting / takedown log

def _load_status(jid: str) -> dict:
    p = _job_path(jid) / "status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


@app.put("/api/jobs/{jid}/clips/{idx}")
async def update_clip_status(jid: str, idx: int, body: dict = Body(...)):
    job = load_job(jid)
    if job.get("status") != "done":
        raise HTTPException(409, "job is not finished")
    posted = [u.strip() for u in body.get("posted", []) if isinstance(u, str) and u.strip()]
    if len(posted) > 20 or any(not re.fullmatch(r"https?://\S{4,500}", u) for u in posted):
        raise HTTPException(400, "posted links must be http(s) links, one per line")
    comment = str(body.get("commentary", ""))[:1000]
    with _lock:
        st = _load_status(jid)
        cur = st.get(str(idx), {})
        taken = bool(body.get("taken_down"))
        cur.update({"posted": posted, "commentary": comment, "taken_down": taken,
                    "updated": time.time()})
        if taken and not cur.get("taken_down_at"):
            cur["taken_down_at"] = time.time()
        if not taken:
            cur.pop("taken_down_at", None)
        st[str(idx)] = cur
        p = _job_path(jid) / "status.json"
        p.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    return cur


@app.get("/api/posted")
def posted_clips():
    """Every clip that has been posted somewhere: the list to work from when a
    creator's team asks for a takedown."""
    out = []
    for p in JOBS_DIR.glob("*/job.json"):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
            if job.get("status") != "done":
                continue
            st = _load_status(job["id"])
            if not st:
                continue
            d = json.loads((_job_path(job["id"]) / job["result"] / "clips.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        cr = d.get("rights", {}).get("creator", {})
        for k, s in st.items():
            if not s.get("posted"):
                continue
            c = d["clips"][int(k)]
            out.append({"job": job["id"], "idx": int(k), "title": c["title"],
                        "creator": cr.get("name", ""), "handle": cr.get("handle", ""),
                        "source": d["source"]["title"], "posted": s["posted"],
                        "taken_down": s.get("taken_down", False),
                        "taken_down_at": s.get("taken_down_at"), "updated": s.get("updated"),
                        "url": f"/files/{job['id']}/{c['file']}"})
    out.sort(key=lambda x: -(x.get("updated") or 0))
    return out


@app.exception_handler(HTTPException)
async def _http_err(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
