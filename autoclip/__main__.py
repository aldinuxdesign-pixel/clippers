"""autoclip - turn one long video into ready-to-post vertical clips.

  python -m autoclip "https://www.youtube.com/watch?v=..."
  python -m autoclip podcast.mp4 --max-clips 12 --layout blur

Pipeline: download -> transcribe -> pick best moments (Claude or built-in
scorer) -> rights check -> render 9:16 clips with captions and effects ->
report.html
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .common import Clip, die, fmt_time, log, need_ffmpeg, slugify

CLIP_FIELDS = {f.name for f in dataclasses.fields(Clip)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="autoclip", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="YouTube link or a local video file")
    p.add_argument("-o", "--outdir", default="output", help="where to put the clips (output)")
    p.add_argument("--resume", action="store_true",
                   help="go on from where the last run into the same folder stopped: keep "
                        "its picked clips and the clips it already rendered")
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

    g = p.add_argument_group("what kind of video, and how moments are found")
    g.add_argument("--content", choices=["stream", "cutscene"], default="stream",
                   help="stream = a streamer/podcast/vlog (default); cutscene = a game "
                        "playthrough or cutscene movie: looks for twists, action and big "
                        "scenes, allows the game's own score (never songs with vocals), "
                        "keeps the whole cinematic frame and adds no meme effects")
    g.add_argument("--scan", choices=["auto", "full"], default="auto",
                   help="auto: on long videos only transcribe the parts that replays, "
                        "comments, chat and sound point at (much faster); full: everything")
    g.add_argument("--scan-after", type=float, default=25,
                   help="videos longer than this many minutes are scanned (25)")
    g.add_argument("--scan-minutes", type=float, default=0,
                   help="minutes of audio to transcribe when scanning (0 = auto)")
    g.add_argument("--no-comments", action="store_true",
                   help="don't read timestamp comments under the video")
    g.add_argument("--no-chat", action="store_true",
                   help="don't read the live chat replay of a stream VOD")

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
    g.add_argument("--layout", choices=["auto", "split", "face", "fill", "band", "blur",
                                        "center"],
                   default="auto",
                   help="auto: split screen (facecam on top, game below) when the stream "
                        "has a facecam, else follow faces, else blurred background. fill: "
                        "full-screen 9:16 without cinematic bars, following faces or "
                        "movement. band: the same camera in a 1080x960 picture between "
                        "black bars, logo on top (default with --content cutscene)")
    g.add_argument("--logo", default="",
                   help="image (PNG with transparency is best) placed at the top of every "
                        "clip: centred in the bar above the picture with --layout band")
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
    # on-video credit is off by default: the credit goes in the post descriptions
    g.add_argument("--credit", dest="no_credit", action="store_false", default=True,
                   help="show the creator credit at the bottom of the video too (default: "
                        "only in the post descriptions); some clipping programs require it")
    g.add_argument("--no-credit", dest="no_credit", action="store_true", default=True,
                   help="no creator credit on the video itself (the default)")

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
    g.add_argument("--no-score", dest="allow_score", action="store_false",
                   help="strict: no music at all in a clip. By default instrumental music "
                        "(a game's score) is allowed and flagged as a possible copyright "
                        "claim; songs with vocals are never used")
    g.add_argument("--allow-score", dest="allow_score", action="store_true",
                   help=argparse.SUPPRESS)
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
    if a.logo:
        if not Path(a.logo).is_file():
            die(f"logo not found: {a.logo}")
        a.logo = str(Path(a.logo).resolve())
    if a.content == "cutscene":
        # cinematic footage: full-screen 9:16 without the black bars, no streamer
        # reactions or mood gate (--layout blur keeps the whole frame instead)
        if a.layout in ("auto", "split", "face"):
            a.layout = "band"
        a.no_effects = True
        a.no_zoom = True            # a steady camera: no punch-in zooms
        a.any_mood = True
        a.allow_score = True
    return a


def main(argv=None) -> None:
    args = parse_args(argv)
    need_ffmpeg(render=not args.plan_only)
    from . import highlights, render, report, rights, source as src_mod, transcribe

    t0 = time.time()
    out_root = Path(args.outdir)
    cache_root = Path(args.cache_dir) if args.cache_dir else out_root / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    from . import music as music_mod, signals as sg
    comments_job = chat_job = None
    vid = src_mod.video_id_from_url(args.source) if src_mod.is_url(args.source) else None
    if vid and not args.no_comments:           # read comments while the video downloads
        (cache_root / vid).mkdir(parents=True, exist_ok=True)
        comments_job = sg.Background("viewer comments", sg.fetch_comments, args.source,
                                     cache_root / vid, args)

    log("1/5  Getting the video")
    source = src_mod.load_source(args.source, cache_root, args)
    log(f"     {source.title} ({fmt_time(source.duration)}, {source.width}x{source.height})")
    if not source.has_audio:
        die("this video has no audio track")
    work = cache_root / (source.video_id or slugify(source.title))
    work.mkdir(parents=True, exist_ok=True)
    if source.live_chat and not args.no_chat and source.url:
        chat_job = sg.Background("live chat replay", sg.fetch_live_chat, source.url, work,
                                 source.duration, args)

    log("2/5  Listening, reading comments and transcribing")
    events = None
    try:
        loud, events = music_mod.analyse_audio(source.video, source.duration, work)
        if events is None:
            log("  sound detector not installed (pip install -r requirements-music.txt); "
                "only transcript markers are checked for music, and moods use words only")
    except Exception as e:  # never let the check silently pass: say so and use markers
        log(f"  sound detector failed ({e}); only loudness and transcript markers are used")
        loud, _ = music_mod.analyse_audio(source.video, source.duration, work, events=False)
    visual = None
    if args.content == "cutscene":
        try:
            visual = sg.visual_scan(source.video, source.duration, work)
        except Exception as e:
            log(f"  picture scan failed ({e})")
    comments = None
    if comments_job:
        raw = comments_job.get(240)
        if raw:
            comments = sg.comment_signal(raw, source.duration)
            log(f"  {len(raw)} comments read, {comments['n_ts']} timestamps in them")
    chat = chat_job.get(1800) if chat_job else None
    if chat:
        log(f"  live chat: {int(chat['messages'].sum())} messages")
    heat, rpeaks = highlights.replay_lift(source.heatmap, source.duration)
    sig = sg.build(source.duration, args.content, loud=loud, events=events,
                   replay=heat if heat.any() else None, comments=comments, chat=chat,
                   visual=visual)
    sig["loud"], sig["events"], sig["visual"] = loud, events, visual
    if sig["components"]:
        log("  signals: " + ", ".join(sig["components"]))

    regions = None
    if (args.scan == "auto" and source.duration > args.scan_after * 60
            and args.transcriber != "captions"):
        budget = (args.scan_minutes * 60 if args.scan_minutes else
                  min(5400.0, max(1200.0, 2.5 * args.max_clips * args.max_len)))
        if budget < 0.6 * source.duration:
            regions = sg.hot_regions(sig["interest"], source.duration, budget,
                                     pre=max(80.0, args.max_len + 10), post=max(50.0, args.max_len * 0.7))
            log(f"  long video: transcribing {len(regions)} promising parts "
                f"({sum(b - a for a, b in regions) / 60:.0f} of {source.duration / 60:.0f} min); "
                "--scan full does everything")
    words, lang = transcribe.get_words(source, work, args, regions)
    sig["covered"] = transcribe.COVERED
    sents = transcribe.to_sentences(words)
    log(f"     {len(words)} words, {len(sents)} sentences, language: {lang}")

    outdir = out_root / slugify(source.title, 60)
    plan_path = outdir / "plan.json"
    plan = None
    if args.resume and plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except ValueError:
            plan = None
    if plan is not None:
        # a run that stopped (portal restart, crash, a failed clip): keep its picks and
        # the clips it already rendered, so neither Claude nor ffmpeg does them again
        clips = [Clip(**{k: v for k, v in d.items() if k in CLIP_FIELDS})
                 for d in plan["clips"]]
        rt = plan["rights"]
        log(f"3/5  Finding the best moments: using the {len(clips)} picked last time "
            "(--resume)")
        log("4/5  Rights check: from last time")
        fill = [q for c in clips
                for q in highlights.untranscribed(sig.get("covered"), c.start, c.end)]
        if fill:                      # captions for the bits picked outside the scan
            words, lang = transcribe.get_words(source, work, args, list(regions) + fill)
        if args.hook_first:           # an older plan may have no teaser picked yet
            if fill:
                sents = transcribe.to_sentences(words)
            for c in clips:
                if not c.has_hook_first:
                    h = highlights.pick_hook(c, sents, loud, heat, args)
                    if h:
                        c.hook_start, c.hook_end = h
    else:
        log("3/5  Finding the best moments")
        from . import mood as mood_mod, safety
        music = None
        if events is not None:
            # cutscenes: the game's own score is part of the scene; songs with vocals are not
            music = events["song"] if args.allow_score else events["music"]
            what = "songs with vocals" if args.allow_score else "music"
            log(f"  {what} found in {int((music >= args.music_threshold).sum())}s of "
                f"{source.duration:.0f}s")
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

        clips = highlights.pick_clips(source, sents, args, music, unsafe, msig, sig)
        fill = [p for c in clips for p in getattr(c, "fill", [])]
        if fill:
            log(f"  transcribing {len(fill)} more bit(s) inside the picked clips "
                f"({sum(b - a for a, b in fill):.0f}s)")
            words, lang = transcribe.get_words(source, work, args, list(regions) + fill)
            sents = transcribe.to_sentences(words)
        if not clips:
            die(f"no {args.min_len:.0f}-{args.max_len:.0f}s moments found that are free of music, "
                "nudity and drugs and have a clear mood; try --mood-min 0.25 or a wider "
                "--min-len/--max-len")
        cm = sig.get("comments") or {}
        for c in clips:
            # say what real viewers pointed at, so the pick can be trusted (or not)
            n_cmt = sum(k["count"] for k in cm.get("clusters", [])
                        if c.start - 5 <= k["t"] <= c.end)
            if n_cmt:
                c.reason = (c.reason + f" · {n_cmt} komentar penonton menunjuk momen ini").strip(" ·")
        for c in clips:
            # always report ALL music in the clip, so allowed game score is still flagged
            allm = events["music"] if events is not None else music
            c.music = music_mod.music_in(allm, c.start, c.end, args.music_threshold)
            if events is not None:
                c.music["vocal_seconds"] = music_mod.music_in(
                    events["song"], c.start, c.end, args.music_threshold)["seconds"]
            c.music["score_allowed"] = bool(args.allow_score)
            if not c.mood and msig is not None:
                m = mood_mod.score(msig, c.start, c.end)
                c.mood, c.mood_strength = m["mood"], m["strength"]
            # swearing: starred in every text we write (the audio is beeped in the render)
            c.title, c.hook = safety.censor_text(c.title), safety.censor_text(c.hook)
            c.description = safety.censor_text(c.description)
            c.commentary = safety.censor_text(c.commentary)
            c.voiceover = safety.strip_swears(c.voiceover)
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
            log("     credit: not shown on the video (--no-credit); it stays in the descriptions")
        if args.hook_first and not args.no_voiceover:
            from . import voiceover
            voiceover.write_scripts(clips, creator.get("name") or creator.get("handle", ""), lang)
            for i, c in enumerate(clips, 1):
                if c.voiceover:
                    log(f"     narration {i:2d}: {c.voiceover}")
        plan = {"version": 1, "clips": [dataclasses.asdict(c) for c in clips],
                "rights": rt, "done": {}}
        if not args.plan_only:        # what --resume picks up if this run stops
            outdir.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, default=float), encoding="utf-8")
    if args.plan_only:
        for i, c in enumerate(clips, 1):        # the copy, to read before rendering
            log(f"     copy {i:2d}: title: {c.title}")
            log(f"              hook: {c.hook}")
            if c.description:
                log(f"              description: {c.description}")
            if c.hashtags:
                log(f"              hashtags: {' '.join(c.hashtags)}")
        return

    log("5/5  Rendering clips")
    outdir.mkdir(parents=True, exist_ok=True)
    facecam = None
    if args.layout in ("auto", "split"):
        from . import facecam as facecam_mod
        facecam = facecam_mod.detect(source.video, source.duration, work, source.width,
                                     source.height)
    credit = "" if args.no_credit else rt["credit"]
    extras = []
    done = plan.setdefault("done", {})
    for i, c in enumerate(clips, 1):
        out = outdir / f"{i:02d}_{slugify(c.title, 40)}.mp4"
        c.file = str(out)
        prev = done.get(str(i))
        if prev and _rendered_ok(out, prev.get("duration_out", 0)):
            log(f"     [{i}/{len(clips)}] {out.name} (already rendered)")
            extras.append(prev)
            continue
        log(f"     [{i}/{len(clips)}] {out.name}")
        try:
            extra = render.render_clip(source, c, words, out, credit, loud,
                                       highlights.HYPE_WORDS, args, lang, facecam)
        except RuntimeError as e:
            die(f"rendering failed for clip {i}:\n{e}\n(run again with --resume to go on "
                "from this clip)")
        extras.append(extra)
        done[str(i)] = extra
        plan_path.write_text(json.dumps(plan, default=float), encoding="utf-8")

    page = report.write_outputs(outdir, source, clips, rt, extras, args, lang)
    log(f"\nDone in {time.time() - t0:.0f}s: {len(clips)} clips in {outdir}")
    log(f"Open {page} to preview them.")
    if rt["status"] == "unverified":
        log("\nWarning: you don't have verified permission to reuse this video. See the "
            "report's rights note before posting.")


def _rendered_ok(path: Path, length: float) -> bool:
    """Is this clip file whole (a run stopped while writing it leaves a broken one)?"""
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        if float(p.stdout.strip()) < max(1.0, length - 1.0):
            return False
    except ValueError:
        return False
    # the length is written at the start of the file, so read it to the end: the audio
    # alone decodes in well under a second and reports a cut-off file ("partial file")
    full = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a",
                           "-f", "null", "-"], capture_output=True, text=True)
    return full.returncode == 0 and not full.stderr.strip()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
