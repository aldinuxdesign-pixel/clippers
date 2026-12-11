"""Get the video: download from YouTube with yt-dlp, or use a local file."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .common import die, log, run


@dataclass
class Source:
    video: Path
    title: str
    channel: str = ""
    channel_id: str = ""
    handle: str = ""                               # uploader @handle, e.g. @SpeedUniverse
    channel_url: str = ""
    tags: list = field(default_factory=list)
    url: str = ""
    video_id: str = ""
    duration: float = 0.0
    license: str = ""
    heatmap: list = field(default_factory=list)   # YouTube "Most replayed" data
    captions: Path | None = None                   # .vtt from YouTube, if any
    is_local: bool = False
    width: int = 0
    height: int = 0
    has_audio: bool = True
    live_chat: bool = False                        # a stream VOD with chat replay
    was_live: bool = False                         # the video was a live stream


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s))


def probe(path: Path) -> tuple[float, int, int, bool]:
    out = run(["ffprobe", "-v", "error",
               "-show_entries", "stream=codec_type,width,height:format=duration",
               "-of", "json", str(path)])
    d = json.loads(out)
    streams = d.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return (float(d["format"]["duration"]), int(v.get("width", 0)), int(v.get("height", 0)),
            has_audio)


def video_id_from_url(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([\w-]{11})", url)
    return m.group(1) if m else None


def load_source(src: str, cache_root: Path, args) -> Source:
    if not is_url(src):
        p = Path(src)
        if not p.exists():
            die(f"no such file: {src}")
        dur, w, h, aud = probe(p)
        captions = None
        for ext in (".vtt", ".srt"):
            if p.with_suffix(ext).exists():
                captions = p.with_suffix(ext)
        return Source(video=p, title=p.stem, duration=dur, is_local=True,
                      width=w, height=h, captions=captions, has_audio=aud)
    return _download(src, cache_root, args)


def _ydl_auth(opts: dict, args) -> None:
    if getattr(args, "cookies_from_browser", None):
        opts["cookiesfrombrowser"] = (args.cookies_from_browser,)
    if getattr(args, "cookies", None):
        opts["cookiefile"] = args.cookies


def _download(url: str, cache_root: Path, args) -> Source:
    try:
        import yt_dlp
    except ImportError:
        die("yt-dlp is not installed. Run: pip install -U yt-dlp")

    vid = video_id_from_url(url) or re.sub(r"\W+", "_", url)[-40:]
    work = cache_root / vid
    work.mkdir(parents=True, exist_ok=True)
    info_path = work / "info.json"
    videos = sorted(work.glob("video.*"))
    videos = [v for v in videos if v.suffix in (".mp4", ".mkv", ".webm")]

    if info_path.exists() and videos:
        log(f"Using cached download in {work}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
    else:
        h = args.max_height
        langs = [args.lang, f"{args.lang}-orig"] if args.lang else ["id", "en", ".*-orig"]
        opts = {
            "quiet": True, "no_warnings": True, "noplaylist": True,
            "format": f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b",
            "merge_output_format": "mp4",
            "outtmpl": str(work / "video.%(ext)s"),
            "writesubtitles": True, "writeautomaticsub": True,
            "subtitleslangs": langs, "subtitlesformat": "vtt",
            "noprogress": False,
        }
        _ydl_auth(opts, args)
        log(f"Downloading video (up to {h}p)...")

        def fetch(o):
            # a dropped connection ("Broken pipe", timeouts) is common on long videos:
            # try again, yt-dlp resumes the .part files instead of starting over
            for attempt in range(3):
                try:
                    with yt_dlp.YoutubeDL(o) as ydl:
                        return ydl.sanitize_info(ydl.extract_info(url, download=True))
                except yt_dlp.utils.DownloadError as e:
                    m = str(e).lower()
                    if attempt == 2 or "subtitle" in m or any(
                            k in m for k in ("private", "unavailable", "not a bot", "sign in",
                                             "copyright", "removed", "members-only")):
                        raise
                    log(f"  download interrupted ({str(e).strip()[:100] or 'connection lost'}); "
                        f"resuming (try {attempt + 2} of 3)...")
                    time.sleep(5 * (attempt + 1))

        try:
            try:
                info = fetch(opts)
            except yt_dlp.utils.DownloadError as e:
                if "subtitle" not in str(e).lower():
                    raise
                # captions are optional (Whisper transcribes anyway): YouTube often
                # rate-limits them (HTTP 429); get the video without them
                log("  captions could not be downloaded (YouTube said: "
                    f"{str(e).split('ERROR: ', 1)[-1][:80]}); going on without them")
                info = fetch({**opts, "writesubtitles": False, "writeautomaticsub": False})
        except yt_dlp.utils.DownloadError as e:
            msg = str(e)
            hint = ""
            if "not a bot" in msg or "Sign in" in msg:
                hint = ("\nYouTube wants a signed-in browser. Add "
                        "--cookies-from-browser chrome (or firefox/edge/safari).")
            why = msg.split("ERROR: ", 1)[-1].split(" Use --cookies")[0].strip()
            die((why or "the download failed (connection lost); start the job again to "
                 "resume it") + hint)
        info_path.write_text(json.dumps(info), encoding="utf-8")
        videos = [v for v in sorted(work.glob("video.*")) if v.suffix in (".mp4", ".mkv", ".webm")]
        if not videos:
            die("download finished but no video file was found")

    video = videos[0]
    subs = sorted(work.glob("video.*.vtt"))
    # prefer the requested language, then manual subs, then anything
    pick = None
    if subs:
        if args.lang:
            pick = next((s for s in subs if f".{args.lang}." in s.name), None)
        pick = pick or subs[0]
    dur, w, h, aud = probe(video)
    return Source(
        video=video, title=info.get("title") or vid, channel=info.get("channel") or
        info.get("uploader") or "", channel_id=info.get("channel_id") or "",
        handle=info.get("uploader_id") if str(info.get("uploader_id") or "").startswith("@") else "",
        channel_url=info.get("uploader_url") or info.get("channel_url") or "",
        tags=info.get("tags") or [],
        url=info.get("webpage_url") or url, video_id=info.get("id") or vid,
        duration=float(info.get("duration") or dur), license=info.get("license") or "",
        heatmap=info.get("heatmap") or [], captions=pick, width=w, height=h, has_audio=aud,
        live_chat="live_chat" in (info.get("subtitles") or {}),
        was_live=bool(info.get("was_live")) or info.get("live_status") == "was_live")
