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

import numpy as np

from .common import die, fmt_time, log, need_ffmpeg, slugify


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
    g.add_argument("--ai-backend", default="auto", choices=["auto", "claude-code", "api"],
                   help="auto/claude-code = your Claude subscription via the `claude` CLI "
                        "(5-hour/weekly limits, refused unless logged in with claude.ai); "
                        "api = Claude API, billed per token (only when asked for)")
    g.add_argument("--ai-effort", default="medium", choices=["low", "medium", "high", "xhigh"],
                   help="how hard Claude thinks; higher = more thinking tokens = more cost "
                        "(default medium)")
    g.add_argument("--out-lang", help="language for titles/hashtags, e.g. Indonesian")
    g.add_argument("--threshold", type=float, default=0.35,
                   help="built-in scorer: how strong a moment must be past --min-clips (0.35)")

    g = p.add_argument_group("transcript")
    g.add_argument("--lang", help="spoken language code, e.g. id or en (auto-detect)")
    g.add_argument("--transcriber", choices=["auto", "whisper", "captions"], default="auto",
                   help="whisper = accurate, captions = fast YouTube captions (auto)")
    g.add_argument("--whisper-model", default="auto",
                   help="auto = large-v3-turbo on a GPU, small on the CPU; or "
                        "tiny/base/small/medium/large-v3/large-v3-turbo")
    g.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="where Whisper runs; auto = GPU if its CUDA libraries work, else CPU")

    g = p.add_argument_group("look")
    g.add_argument("--layout", choices=["auto", "split", "face", "blur", "center"],
                   default="auto",
                   help="auto: split screen (facecam on top, game below) when the stream "
                        "has a facecam, else follow faces, else blurred background")
    g.add_argument("--no-effects", action="store_true",
                   help="no reaction effects (meme text, zooms, shake, flash, sound effects, "
                        "full-face cuts)")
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
    g.add_argument("--no-credit", action="store_true",
                   help="don't show the creator credit (breaks most clipping-program rules)")

    g = p.add_argument_group("creator credit (shown on every clip and in every caption)")
    g.add_argument("--creator", default="", help="creator name, e.g. IShowSpeed (from the video)")
    g.add_argument("--handle", default="", help="creator @handle, e.g. @IShowSpeed (from the video)")
    g.add_argument("--stream-url", default="",
                   help="link to the original stream/VOD (default: the video you clip from)")
    g.add_argument("--creators", default="creators.json",
                   help="creators who allow clipping, with their details (creators.json)")

    g = p.add_argument_group("hook first and music")
    g.add_argument("--no-hook-first", dest="hook_first", action="store_false",
                   help="no narration intro (the narrator speaks over muted footage of the "
                        "clip's best moment, then the clip plays from its start)")
    g.add_argument("--hook-min", type=float, default=3.0, help="shortest teaser, seconds (3)")
    g.add_argument("--hook-max", type=float, default=10.0, help="longest teaser, seconds (10)")
    g.add_argument("--transition", default="fade",
                   choices=["fade", "fadeblack", "fadewhite", "dissolve", "smoothleft",
                            "smoothup", "zoomin", "circleopen", "radial"],
                   help="transition from the teaser into the clip (fade)")
    g.add_argument("--transition-seconds", type=float, default=0.35)
    g.add_argument("--no-voiceover", action="store_true",
                   help="no narrator line before the hook")
    g.add_argument("--vo-voice", default="am_fenrir",
                   help="Kokoro voice: am_fenrir, am_puck, am_michael, af_heart, af_bella, "
                        "bm_george, bf_emma (am_fenrir)")
    g.add_argument("--vo-speed", type=float, default=1.15, help="narration speed (1.15)")
    g.add_argument("--vo-volume", type=float, default=0.18,
                   help="original audio level under the narration, 0-1 (0.18)")
    g.add_argument("--music-threshold", type=float, default=0.35,
                   help="music detector confidence that counts as music, 0-1 (0.35)")
    g.add_argument("--music-seconds", type=int, default=2,
                   help="a clip with this many seconds of music is not used (2)")

    g = p.add_argument_group("quality and safety")
    g.add_argument("--moods", default="funny,sad,awkward,confused,shocked,wholesome",
                   type=lambda v: [m.strip() for m in v.split(",") if m.strip()],
                   help="only clip moments with one of these moods "
                        "(funny,sad,awkward,confused,shocked,wholesome)")
    g.add_argument("--mood-min", type=float, default=0.4,
                   help="how clear the mood must be, 0-1 (0.4)")
    g.add_argument("--any-mood", action="store_true", help="don't filter by mood")
    g.add_argument("--no-bleep", action="store_true",
                   help="don't beep swear words or star them in captions")
    g.add_argument("--no-safety", action="store_true",
                   help="don't skip moments with nudity or drugs")
    g.add_argument("--nudity-threshold", type=float, default=0.45)
    g.add_argument("--drug-threshold", type=float, default=0.6)

    g = p.add_argument_group("output / download")
    g.add_argument("--max-height", type=int, default=1080, help="download quality (1080)")
    g.add_argument("--crf", type=int, default=20)
    g.add_argument("--preset", default="veryfast")
    g.add_argument("--cookies-from-browser", metavar="BROWSER")
    g.add_argument("--cookies", metavar="FILE")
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
    need_ffmpeg(render=not args.plan_only)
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
    from . import mood as mood_mod, music as music_mod, safety
    music, events = None, None
    try:
        events = music_mod.audio_events(source.video, source.duration, work)
        if events is None:
            log("  music detector not installed (pip install -r requirements-music.txt); "
                "only transcript markers are checked, and moods use words only")
        else:
            music = events["music"]
            log(f"  music found in {int((music >= args.music_threshold).sum())}s of "
                f"{source.duration:.0f}s")
    except Exception as e:  # never let the check silently pass: say so and use markers
        log(f"  audio detector failed ({e}); only transcript markers are checked")
    if music is None:
        music = music_mod.markers_per_second(words, source.duration)

    unsafe = None
    if not args.no_safety:
        n = int(np.ceil(source.duration)) + 1
        unsafe = np.zeros(n, np.float32)
        talk = safety.drug_talk_per_second(words, source.duration)[:n]
        unsafe[:len(talk)] += talk
        try:
            vis = safety.visual_per_second(source.video, source.duration, work)
        except Exception as e:
            vis = None
            log(f"  nudity/drug detector failed ({e})")
        if vis is None:
            log("  nudity/drug scene detector not available (pip install -r "
                "requirements-safety.txt): only drug words in the talk are checked")
        else:
            for key, thr in (("nudity", args.nudity_threshold), ("drugs", args.drug_threshold)):
                arr = vis[key][:n]
                hit = (arr >= thr).astype(np.float32)
                unsafe[:len(hit)] += hit
                log(f"  {key}: flagged in {int(hit.sum())}s")
        # keep a margin: a flagged second makes its neighbours unsafe too
        unsafe = (np.convolve(unsafe > 0, np.ones(3), mode="same") > 0).astype(np.float32)
        log(f"  drug talk: {int((talk > 0).sum())}s; unsafe in total: {int(unsafe.sum())}s")
    msig = mood_mod.signals(sents, words, events, source.duration) if not args.any_mood else None

    clips = highlights.pick_clips(source, sents, args, music, unsafe, msig)
    if not clips:
        die(f"no {args.min_len:.0f}-{args.max_len:.0f}s moments found that are free of music, "
            "nudity and drugs and have a clear mood; try --mood-min 0.25 or a wider "
            "--min-len/--max-len")
    for c in clips:
        c.music = music_mod.music_in(music, c.start, c.end, args.music_threshold)
        if not c.mood and msig is not None:
            m = mood_mod.score(msig, c.start, c.end)
            c.mood, c.mood_strength = m["mood"], m["strength"]
        # swearing: starred in every text we write (the audio is beeped in the render)
        c.title, c.hook = safety.censor_text(c.title), safety.censor_text(c.hook)
        c.description = safety.censor_text(c.description)
        c.commentary = safety.censor_text(c.commentary)
        c.voiceover = safety.strip_swears(c.voiceover)
    loud = highlights.loudness_per_second(source.video, source.duration)
    if not args.no_effects:
        from . import beats as beats_mod
        for c in clips:
            c.beats = beats_mod.plan(c, sents, msig, loud, c.named_beats)
    for i, c in enumerate(clips, 1):
        teaser = (f"  [hook {fmt_time(c.hook_start)}-{fmt_time(c.hook_end)} first]"
                  if c.has_hook_first else "")
        mood = f" <{c.mood} {c.mood_strength:.2f}>" if c.mood else ""
        log(f"     {i:2d}. [{c.score:3d}] {fmt_time(c.start)}-{fmt_time(c.end)} "
            f"({c.duration:.0f}s){mood}  {c.title}{teaser}")
        if c.beats:
            log("         beats: " + ", ".join(f"{fmt_time(b['t'])} {b['kind']} {b['text']}"
                                             for b in c.beats))

    log("4/5  Rights check")
    creators = rights.load_creators(Path(args.creators))
    creator = rights.resolve_creator(source, args, creators)
    rt = rights.assess(source, creator)
    log(f"     {rt['label']}: {rt['detail']}")
    log(f"     credit: {rt['credit'] or '(none)'} | stream: {creator['stream_url'] or '(none)'}")
    for n in creator["notes"]:
        log(f"     note: {n}")
    if args.no_credit:
        log("     warning: --no-credit breaks the house rule 'credit the creator on every clip'")
    if args.hook_first and not args.no_voiceover:
        from . import voiceover
        voiceover.write_scripts(clips, creator.get("name") or creator.get("handle", ""), lang)
        for i, c in enumerate(clips, 1):
            if c.voiceover:
                log(f"     narration {i:2d}: {c.voiceover}")
    if args.plan_only:
        return

    log("5/5  Rendering clips")
    outdir = out_root / slugify(source.title, 60)
    outdir.mkdir(parents=True, exist_ok=True)
    facecam = None
    if args.layout in ("auto", "split"):
        from . import facecam as facecam_mod
        facecam = facecam_mod.detect(source.video, source.duration, work, source.width,
                                     source.height)
    credit = "" if args.no_credit else rt["credit"]
    extras = []
    for i, c in enumerate(clips, 1):
        out = outdir / f"{i:02d}_{slugify(c.title, 40)}.mp4"
        c.file = str(out)
        log(f"     [{i}/{len(clips)}] {out.name}")
        try:
            extras.append(render.render_clip(source, c, words, out, credit, loud,
                                             highlights.HYPE_WORDS, args, lang, facecam))
        except RuntimeError as e:
            die(f"rendering failed for clip {i}:\n{e}")

    page = report.write_outputs(outdir, source, clips, rt, extras, args, lang)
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
