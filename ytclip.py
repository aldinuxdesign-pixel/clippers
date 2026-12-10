#!/usr/bin/env python3
"""ytclip - cut clips out of YouTube videos (or local video files).

Commands
  clip   Cut one or more clips:   ytclip clip URL 1:23-1:45 5:00-5:20 --vertical
  find   Find where words are said (uses YouTube captions or a .vtt/.srt file):
                                  ytclip find URL "keyword" --pad 5

Requires: ffmpeg on PATH, and `pip install yt-dlp` for YouTube URLs.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- time helpers

def parse_time(s: str) -> float:
    """'90', '1:30', '01:02:03', '1:30.5', '1m30s', '1h2m3s' -> seconds."""
    s = s.strip().lower()
    if not s:
        raise ValueError("empty time")
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    if m and any(m.groups()):
        h, mi, se = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + se
    parts = s.split(":")
    if len(parts) > 3:
        raise ValueError(f"bad time: {s!r}")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def fmt_time(sec: float, sep: str = ":") -> str:
    sec = max(0.0, sec)
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    frac = sec - int(sec)
    out = f"{h}{sep}{m:02d}{sep}{s:02d}" if h else f"{m}{sep}{s:02d}"
    if frac >= 0.05:
        out += f".{int(round(frac * 10)) % 10}"
    return out


@dataclass
class Range:
    start: float
    end: float
    name: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


def parse_range(spec: str) -> Range:
    """'1:23-1:45', '1:23+20' (start + duration), optional '=name' suffix."""
    name = None
    if "=" in spec:
        spec, name = spec.split("=", 1)
        name = name.strip() or None
    spec = spec.strip()
    if "+" in spec:
        a, b = spec.split("+", 1)
        start = parse_time(a)
        end = start + parse_time(b)
    elif "-" in spec:
        a, b = spec.split("-", 1)
        start, end = parse_time(a), parse_time(b)
    else:
        raise ValueError(f"clip range needs START-END or START+DURATION: {spec!r}")
    if end <= start:
        raise ValueError(f"clip end must be after start: {spec!r}")
    return Range(start, end, name)


def read_ranges_file(path: str) -> list[Range]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        # allow "1:00-1:20 my name" as well as "1:00-1:20=my name"
        if "=" not in line and " " in line:
            rng, nm = line.split(None, 1)
            line = f"{rng}={nm}"
        out.append(parse_range(line))
    return out

# ---------------------------------------------------------------- utils

def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s))


def slugify(s: str, maxlen: int = 60) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE).strip()
    s = re.sub(r"[\s_-]+", "_", s)
    return (s[:maxlen].rstrip("_")) or "clip"


def need(binary: str) -> None:
    if not shutil.which(binary):
        sys.exit(f"error: '{binary}' not found on PATH. Install it first.")


def import_ytdlp():
    try:
        import yt_dlp  # noqa: F401
        return yt_dlp
    except ImportError:
        sys.exit("error: yt-dlp is not installed. Run: pip install -U yt-dlp")


def run(cmd: list[str], quiet: bool) -> None:
    if not quiet:
        print("  $", " ".join(_q(c) for c in cmd), file=sys.stderr)
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL if quiet else None,
                       stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{r.stderr[-2000:]}")


def _q(s: str) -> str:
    return s if re.fullmatch(r"[\w./:=+,-]+", s) else repr(s)

# ---------------------------------------------------------------- ffmpeg

def build_filters(args) -> tuple[str | None, str | None]:
    """Return (video filter chain, audio filter chain) for the options given."""
    v: list[str] = []
    a: list[str] = []
    if args.vertical:
        # crop the middle to 9:16, then scale to 1080x1920
        v.append("crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)'")
        v.append("scale=1080:1920:flags=lanczos,setsar=1")
    elif args.height:
        v.append(f"scale=-2:{args.height}:flags=lanczos")
    if args.speed and args.speed != 1.0:
        v.append(f"setpts=PTS/{args.speed}")
        sp = args.speed
        while sp > 2.0:
            a.append("atempo=2.0"); sp /= 2.0
        while sp < 0.5:
            a.append("atempo=0.5"); sp /= 0.5
        a.append(f"atempo={sp}")
    return (",".join(v) or None, ",".join(a) or None)


def fade_filters(dur: float, fade: float) -> tuple[str, str]:
    f = min(fade, dur / 2)
    return (f"fade=t=in:st=0:d={f},fade=t=out:st={dur - f:.3f}:d={f}",
            f"afade=t=in:st=0:d={f},afade=t=out:st={dur - f:.3f}:d={f}")


def encode_clip(src: str, out: Path, start: float, dur: float, args,
                headers: dict | None = None, audio_src: str | None = None) -> None:
    """Cut [start, start+dur] from src (path or stream URL) into out."""
    vf, af = build_filters(args)
    out_dur = dur / (args.speed or 1.0)
    if args.fade:
        fv, fa = fade_filters(out_dur, args.fade)
        vf = f"{vf},{fv}" if vf else fv
        af = f"{af},{fa}" if af else fa

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]

    def add_input(u: str):
        if headers and is_url(u):
            hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            cmd.extend(["-headers", hdr])
        # -ss before -i = fast seek; ffmpeg still decodes accurately to the frame
        cmd.extend(["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", u])

    add_input(src)
    if audio_src:
        add_input(audio_src)

    if args.gif:
        fps = args.fps or 15
        width = args.gif_width
        base = f"fps={fps},scale={width}:-1:flags=lanczos"
        if vf:
            base = f"{vf},{base}"
        cmd += ["-filter_complex",
                f"[0:v]{base},split[a][b];[a]palettegen=stats_mode=diff[p];"
                f"[b][p]paletteuse=dither=bayer:bayer_scale=4",
                "-loop", "0", str(out)]
        run(cmd, args.quiet)
        return

    if args.audio_only:
        cmd += ["-map", f"{1 if audio_src else 0}:a:0", "-vn"]
        if af:
            cmd += ["-af", af]
        cmd += ["-c:a", "libmp3lame", "-q:a", "2", str(out)]
        run(cmd, args.quiet)
        return

    if audio_src:
        cmd += ["-map", "0:v:0", "-map", "1:a:0?"]
    else:
        cmd += ["-map", "0:v:0?", "-map", "0:a:0?"]
    if vf:
        cmd += ["-vf", vf]
    if af:
        cmd += ["-af", af]
    if args.fps:
        cmd += ["-r", str(args.fps)]
    cmd += ["-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(out)]
    run(cmd, args.quiet)

# ---------------------------------------------------------------- youtube

def yt_info(url: str, args) -> dict:
    yt_dlp = import_ytdlp()
    h = args.max_height or 1080
    fmt = (f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}]+ba/"
           f"b[height<={h}]/b")
    if args.audio_only:
        fmt = "ba/b"
    opts = {"quiet": True, "no_warnings": True, "format": fmt, "noplaylist": True}
    add_auth(opts, args)
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def add_auth(opts: dict, args) -> None:
    if getattr(args, "cookies_from_browser", None):
        opts["cookiesfrombrowser"] = (args.cookies_from_browser,)
    if getattr(args, "cookies", None):
        opts["cookiefile"] = args.cookies


def stream_urls(info: dict) -> tuple[str, str | None, dict]:
    """(video_or_combined_url, separate_audio_url_or_None, http_headers)."""
    req = info.get("requested_formats")
    if req:
        vid = next((f for f in req if f.get("vcodec") not in (None, "none")), req[0])
        aud = next((f for f in req if f.get("vcodec") in (None, "none")), None)
        headers = vid.get("http_headers") or info.get("http_headers") or {}
        return vid["url"], (aud["url"] if aud else None), headers
    return info["url"], None, info.get("http_headers") or {}


def download_section_fallback(url: str, rng: Range, tmpdir: str, args) -> str:
    """Let yt-dlp download just the section (slower but more robust)."""
    yt_dlp = import_ytdlp()
    from yt_dlp.utils import download_range_func
    h = args.max_height or 1080
    opts = {
        "quiet": args.quiet, "no_warnings": True, "noplaylist": True,
        "format": f"bv*[height<={h}]+ba/b[height<={h}]/b",
        "merge_output_format": "mkv",
        "outtmpl": os.path.join(tmpdir, "section.%(ext)s"),
        # grab a small margin; the precise cut happens in our ffmpeg pass
        "download_ranges": download_range_func(None, [(max(0, rng.start - 2), rng.end + 2)]),
    }
    add_auth(opts, args)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = sorted(Path(tmpdir).glob("section.*"))
    if not files:
        sys.exit("error: yt-dlp produced no file")
    return str(files[0])

# ---------------------------------------------------------------- commands

def cmd_clip(args) -> None:
    need("ffmpeg")
    ranges = [parse_range(r) for r in args.ranges]
    if args.file:
        ranges += read_ranges_file(args.file)
    if not ranges:
        sys.exit("error: give at least one range (e.g. 1:23-1:45) or --file")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ext = "gif" if args.gif else "mp3" if args.audio_only else "mp4"

    src = args.source
    title = Path(src).stem
    info = None
    if is_url(src):
        print(f"Fetching video info: {src}", file=sys.stderr)
        info = yt_info(src, args)
        title = info.get("title") or info.get("id") or "video"
        dur = info.get("duration")
        if dur:
            for r in ranges:
                if r.start >= dur:
                    sys.exit(f"error: clip starts at {fmt_time(r.start)} but the video is "
                             f"only {fmt_time(dur)} long")
                r.end = min(r.end, dur)
    elif not Path(src).exists():
        sys.exit(f"error: no such file: {src}")

    base = slugify(args.name or title)
    made = []
    for i, r in enumerate(ranges, 1):
        label = slugify(r.name) if r.name else (
            f"{base}_{fmt_time(r.start, '-')}_{fmt_time(r.end, '-')}")
        out = outdir / f"{label}.{ext}"
        print(f"[{i}/{len(ranges)}] {fmt_time(r.start)} -> {fmt_time(r.end)} "
              f"({r.duration:.1f}s)  =>  {out}", file=sys.stderr)
        if info is None:
            encode_clip(src, out, r.start, r.duration, args)
        else:
            v_url, a_url, headers = stream_urls(info)
            try:
                encode_clip(v_url, out, r.start, r.duration, args, headers, a_url)
            except SystemExit as e:
                print(f"  direct stream cut failed, retrying via yt-dlp download\n  ({e})",
                      file=sys.stderr)
                with tempfile.TemporaryDirectory() as td:
                    sect = download_section_fallback(src, r, td, args)
                    # the section starts at (start - 2s), or 0
                    offset = r.start - max(0, r.start - 2)
                    encode_clip(sect, out, offset, r.duration, args)
        made.append(out)

    print("\nDone:", file=sys.stderr)
    for m in made:
        size = m.stat().st_size / 1e6 if m.exists() else 0
        print(f"  {m}  ({size:.1f} MB)")


# --- captions ---------------------------------------------------------------

_TS = r"(\d+:)?\d{1,2}:\d{2}[.,]\d{3}"


def parse_captions(text: str) -> list[tuple[float, float, str]]:
    """Parse WebVTT or SRT into (start, end, text) cues, de-duplicating the
    rolling repeated lines that YouTube auto-captions produce."""
    raw: list[tuple[float, float, list[str]]] = []
    for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = b.strip().split("\n")
        for idx, line in enumerate(lines):
            m = re.match(rf"\s*({_TS})\s*-->\s*({_TS})", line)
            if m:
                st = parse_time(m.group(1).replace(",", "."))
                en = parse_time(m.group(3).replace(",", "."))
                body = []
                for ln in lines[idx + 1:]:
                    ln = re.sub(r"<[^>]+>", "", ln)          # <c>, <00:00:01.000> tags
                    ln = re.sub(r"\s+", " ", ln).strip()
                    if ln:
                        body.append(ln)
                if body:
                    raw.append((st, en, body))
                break
    # YouTube auto-subs repeat the previous line(s) in each new cue: keep only
    # lines we have not just emitted.
    out: list[tuple[float, float, str]] = []
    recent: list[str] = []
    for st, en, body in raw:
        new = [ln for ln in body if ln not in recent]
        if new:
            out.append((st, en, " ".join(new)))
        recent = (recent + body)[-4:]
    return out


def fetch_captions(url: str, lang: str, args) -> str:
    yt_dlp = import_ytdlp()
    with tempfile.TemporaryDirectory() as td:
        opts = {
            "quiet": True, "no_warnings": True, "skip_download": True,
            "noplaylist": True,
            "writesubtitles": True, "writeautomaticsub": True,
            "subtitleslangs": [lang, f"{lang}.*", f"{lang}-orig"],
            "subtitlesformat": "vtt",
            "outtmpl": os.path.join(td, "subs.%(ext)s"),
        }
        add_auth(opts, args)
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        files = sorted(Path(td).glob("subs*.vtt"))
        if not files:
            sys.exit(f"error: no '{lang}' captions found for this video "
                     f"(try --lang with another language code)")
        return files[0].read_text(encoding="utf-8", errors="replace")


def cmd_find(args) -> None:
    src = args.source
    if is_url(src):
        text = fetch_captions(src, args.lang, args)
    else:
        p = Path(src)
        if p.suffix.lower() not in (".vtt", ".srt"):
            sys.exit("error: for local files, pass a .vtt or .srt caption file")
        text = p.read_text(encoding="utf-8", errors="replace")
    cues = parse_captions(text)
    if not cues:
        sys.exit("no captions parsed")

    if args.dump:
        for st, en, body in cues:
            print(f"{fmt_time(st):>9}  {body}")
        return

    # Search one joined transcript so phrases split across cues still match.
    full, offsets = "", []
    for st, en, body in cues:
        offsets.append((len(full), st))
        full += body.lower() + " "
    import bisect
    starts = [o for o, _ in offsets]
    found = []
    for t in (t.lower().strip() for t in args.terms):
        for m in re.finditer(re.escape(t), full):
            i = bisect.bisect_right(starts, m.start()) - 1
            found.append((offsets[i][1], i))
    found.sort()
    hits = []
    for st, i in found:
        if hits and st - hits[-1][1] < args.merge:
            continue
        hits.append((i, st))

    if not hits:
        print("No matches.")
        return
    print(f"{len(hits)} match(es):\n")
    specs = []
    for i, st in hits:
        ctx = " ".join(c[2] for c in cues[max(0, i - 1):i + 2])
        a, b = max(0.0, st - args.pad), st + args.pad + args.length
        specs.append(f"{fmt_time(a)}-{fmt_time(b)}")
        print(f"  {fmt_time(st):>9}  ...{ctx[:160]}...")
    print("\nTo cut these, run:")
    target = _q(src) if is_url(src) else "YOUR_VIDEO.mp4"
    print(f"  ytclip clip {target} " + " ".join(specs))

# ---------------------------------------------------------------- cli

def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ytclip", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--cookies-from-browser", metavar="BROWSER",
                        help="use your browser's YouTube login (chrome, firefox, ...) "
                             "for age-restricted/members videos")
        sp.add_argument("--cookies", metavar="FILE",
                        help="cookies.txt exported from a browser logged in to YouTube")

    c = sub.add_parser("clip", help="cut clips",
                       description="Ranges: 1:23-1:45 | 83-105 | 1m23s+22 (start+duration). "
                                   "Add =name to name the file, e.g. 1:23-1:45=intro")
    c.add_argument("source", help="YouTube URL or local video file")
    c.add_argument("ranges", nargs="*", help="one or more START-END ranges")
    c.add_argument("-f", "--file", help="text file with one range per line")
    c.add_argument("-o", "--outdir", default="clips", help="output folder (default: clips)")
    c.add_argument("-n", "--name", help="base name for output files")
    c.add_argument("--vertical", action="store_true",
                   help="center-crop to 9:16 1080x1920 (Shorts/Reels/TikTok)")
    c.add_argument("--height", type=int, help="scale output to this height, e.g. 720")
    c.add_argument("--max-height", type=int, default=1080,
                   help="best source quality to fetch from YouTube (default 1080)")
    c.add_argument("--gif", action="store_true", help="make a GIF instead of MP4")
    c.add_argument("--gif-width", type=int, default=480)
    c.add_argument("--audio-only", action="store_true", help="export MP3 audio only")
    c.add_argument("--fps", type=int, help="output frame rate")
    c.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 1.5")
    c.add_argument("--fade", type=float, default=0.0, help="fade in/out seconds, e.g. 0.5")
    c.add_argument("--crf", type=int, default=20, help="x264 quality, lower=better (20)")
    c.add_argument("--preset", default="veryfast", help="x264 preset (veryfast)")
    c.add_argument("-q", "--quiet", action="store_true")
    common(c)
    c.set_defaults(func=cmd_clip)

    f = sub.add_parser("find", help="find where words are said, via captions")
    f.add_argument("source", help="YouTube URL, or a local .vtt/.srt file")
    f.add_argument("terms", nargs="*", help="words/phrases to search (any match)")
    f.add_argument("--lang", default="en", help="caption language (default en)")
    f.add_argument("--pad", type=float, default=3.0, help="seconds before the match (3)")
    f.add_argument("--length", type=float, default=20.0,
                   help="suggested clip length after the match (20)")
    f.add_argument("--merge", type=float, default=15.0,
                   help="ignore repeat matches within N seconds (15)")
    f.add_argument("--dump", action="store_true", help="print the full transcript")
    common(f)
    f.set_defaults(func=cmd_find)

    args = p.parse_args(argv)
    if args.cmd == "find" and not args.terms and not args.dump:
        p.error("find: give search terms, or --dump for the full transcript")
    try:
        args.func(args)
    except ValueError as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # yt-dlp errors: show a short message, not a traceback
        if type(e).__name__ not in ("DownloadError", "ExtractorError"):
            raise
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
        msg = msg.split("ERROR: ", 1)[-1].split(" Use --cookies")[0]
        hint = ""
        if "not a bot" in msg or "Sign in" in msg:
            hint = ("\nYouTube wants a signed-in browser. Try one of:\n"
                    "  --cookies-from-browser chrome   (or firefox, edge, safari)\n"
                    "  --cookies cookies.txt\n"
                    "This mostly happens on cloud servers and VPNs; home connections "
                    "rarely need it.")
        elif "Unsupported URL" in msg or "not a valid URL" in msg:
            hint = "\nCheck the link: it should be a youtube.com or youtu.be video link."
        sys.exit(f"error: {msg}{hint}")


if __name__ == "__main__":
    main()
