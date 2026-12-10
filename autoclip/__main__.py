"""autoclip - turn one long video into ready-to-post vertical clips.

  python -m autoclip "https://www.youtube.com/watch?v=..."
  python -m autoclip podcast.mp4 --max-clips 12 --layout blur

Pipeline: download -> transcribe -> pick best moments (Claude or built-in
scorer) -> rights check -> render 9:16 clips with captions and effects ->
report.html
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .common import die, fmt_time, log, need, slugify


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="autoclip", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="YouTube link or a local video file")
    p.add_argument("-o", "--outdir", default="output", help="where to put the clips (output)")
    p.add_argument("--cache-dir", help="where downloads/transcripts are cached (OUTDIR/.cache)")

    g = p.add_argument_group("choosing clips")
    g.add_argument("--max-clips", type=int, default=15)
    g.add_argument("--min-clips", type=int, default=10,
                   help="aim for at least this many if the video has enough good moments (10)")
    g.add_argument("--min-len", type=float, default=20, help="shortest clip, seconds (20)")
    g.add_argument("--max-len", type=float, default=60, help="longest clip, seconds (60)")
    g.add_argument("--ideal-len", type=float, default=35, help="preferred length (35)")
    g.add_argument("--no-ai", action="store_true", help="don't use Claude; use the built-in scorer")
    g.add_argument("--model", default="claude-opus-5-5", help="Claude model (claude-opus-5-5)")
    g.add_argument("--out-lang", help="language for titles/hashtags, e.g. Indonesian")
    g.add_argument("--threshold", type=float, default=0.35,
                   help="built-in scorer: how strong a moment must be past --min-clips (0.35)")

    g = p.add_argument_group("transcript")
    g.add_argument("--lang", help="spoken language code, e.g. id or en (auto-detect)")
    g.add_argument("--transcriber", choices=["auto", "whisper", "captions"], default="auto",
                   help="whisper = accurate, captions = fast YouTube captions (auto)")
    g.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="where Whisper runs: auto uses an NVIDIA GPU if its libraries work")
    g.add_argument("--whisper-model", default="small",
                   help="tiny/base/small/medium/large-v3 (small)")

    g = p.add_argument_group("look")
    g.add_argument("--layout", choices=["auto", "face", "blur", "center"], default="auto",
                   help="auto: follow faces if found, else blurred background")
    g.add_argument("--style", choices=["bold", "clean", "minimal"], default="bold")
    g.add_argument("--font", default="Inter Black")
    g.add_argument("--highlight", default="FFD60A", help="active word colour, hex (FFD60A)")
    g.add_argument("--emphasis-color", default="3DFF8B", help="key word colour, hex")
    g.add_argument("--hook-bg", default="FFFFFF", help="hook title box colour, hex")
    g.add_argument("--words-per-line", type=int, default=3)
    g.add_argument("--caption-margin", type=int, default=560,
                   help="caption distance from the bottom, px of 1920 (560)")
    g.add_argument("--no-uppercase", dest="uppercase", action="store_false")
    g.add_argument("--no-captions", action="store_true")
    g.add_argument("--no-hook", action="store_true", help="no title text at the start")
    g.add_argument("--hook-seconds", type=float, default=3.0)
    g.add_argument("--no-zoom", action="store_true", help="no punch-in zooms")
    g.add_argument("--zoom-amount", type=float, default=0.12)
    g.add_argument("--no-progress", action="store_true", help="no progress bar")
    g.add_argument("--no-credit", action="store_true", help="don't show the source credit")

    g = p.add_argument_group("output / download")
    g.add_argument("--max-height", type=int, default=1080, help="download quality (1080)")
    g.add_argument("--crf", type=int, default=20)
    g.add_argument("--preset", default="veryfast")
    g.add_argument("--cookies-from-browser", metavar="BROWSER")
    g.add_argument("--cookies", metavar="FILE")
    g.add_argument("--permissions", default="permissions.json",
                   help="channels you have permission to clip (permissions.json)")
    g.add_argument("--plan-only", action="store_true",
                   help="only pick the clips and print them; don't render")
    g.add_argument("--keep-ass", action="store_true", help="keep the .ass caption files")
    g.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    if a.min_clips > a.max_clips:
        a.min_clips = a.max_clips
    if not (a.min_len < a.ideal_len < a.max_len):
        a.ideal_len = (a.min_len + a.max_len) / 2
    return a


def main(argv=None) -> None:
    args = parse_args(argv)
    need("ffmpeg")
    need("ffprobe")
    from . import highlights, render, report, rights, source as src_mod, transcribe

    t0 = time.time()
    out_root = Path(args.outdir)
    cache_root = Path(args.cache_dir) if args.cache_dir else out_root / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    log("1/5  Getting the video")
    source = src_mod.load_source(args.source, cache_root, args)
    log(f"     {source.title} ({fmt_time(source.duration)}, {source.width}x{source.height})")
    if not source.has_audio:
        die("this video has no audio track")
    work = cache_root / (source.video_id or slugify(source.title))
    work.mkdir(parents=True, exist_ok=True)

    log("2/5  Transcribing")
    words, lang = transcribe.get_words(source, work, args)
    sents = transcribe.to_sentences(words)
    log(f"     {len(words)} words, {len(sents)} sentences, language: {lang}")

    log("3/5  Finding the best moments")
    clips = highlights.pick_clips(source, sents, args)
    if not clips:
        die(f"no moments of {args.min_len:.0f}-{args.max_len:.0f}s found; try a wider --min-len/--max-len")
    for i, c in enumerate(clips, 1):
        log(f"     {i:2d}. [{c.score:3d}] {fmt_time(c.start)}-{fmt_time(c.end)} "
            f"({c.duration:.0f}s)  {c.title}")

    log("4/5  Rights check")
    rt = rights.assess(source, Path(args.permissions))
    log(f"     {rt['label']}: {rt['detail']}")
    if args.plan_only:
        return

    log("5/5  Rendering clips")
    outdir = out_root / slugify(source.title, 60)
    outdir.mkdir(parents=True, exist_ok=True)
    loud = highlights.loudness_per_second(source.video, source.duration)
    credit = "" if args.no_credit else rt["credit"]
    extras = []
    for i, c in enumerate(clips, 1):
        out = outdir / f"{i:02d}_{slugify(c.title, 40)}.mp4"
        c.file = str(out)
        log(f"     [{i}/{len(clips)}] {out.name}")
        try:
            extras.append(render.render_clip(source, c, words, out, credit, loud,
                                             highlights.HYPE_WORDS, args))
        except RuntimeError as e:
            die(f"rendering failed for clip {i}:\n{e}")

    page = report.write_outputs(outdir, source, clips, rt, extras)
    log(f"\nDone in {time.time() - t0:.0f}s: {len(clips)} clips in {outdir}")
    log(f"Open {page} to preview them.")
    if rt["status"] == "unverified":
        log("\nWarning: you don't have verified permission to reuse this video. See the "
            "report's rights note before posting.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
