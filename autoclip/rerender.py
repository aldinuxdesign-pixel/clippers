"""Render one clip of a finished run again, e.g. after editing its narration line.

    python -m autoclip.rerender OUTDIR INDEX [--voiceover TEXT] [--vo-voice NAME]
        -- SOURCE [the original autoclip options]

Uses the cached video and transcript, so it takes about as long as one clip render.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import Clip, die, log, need_ffmpeg


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        die("usage: python -m autoclip.rerender OUTDIR INDEX [options] -- SOURCE [autoclip options]")
    k = argv.index("--")
    ap = argparse.ArgumentParser(prog="autoclip.rerender")
    ap.add_argument("outdir")
    ap.add_argument("index", type=int)
    ap.add_argument("--voiceover", default=None, help="new narration line ('' = none)")
    ap.add_argument("--vo-voice", default=None)
    me = ap.parse_args(argv[:k])
    need_ffmpeg()

    from .__main__ import parse_args
    from . import highlights, render, source as src_mod, transcribe

    args = parse_args(argv[k + 1:])
    if me.vo_voice:
        args.vo_voice = me.vo_voice
    outdir = Path(me.outdir)
    cj = outdir / "clips.json"
    data = json.loads(cj.read_text(encoding="utf-8"))
    if not 0 <= me.index < len(data["clips"]):
        die(f"no clip {me.index}")
    d = data["clips"][me.index]

    cache_root = Path(args.cache_dir) if args.cache_dir else Path(args.outdir) / ".cache"
    source = src_mod.load_source(args.source, cache_root, args)
    work = cache_root / (source.video_id or "")
    # only the clip's own stretch: a scanned long video has no full transcript
    words, lang = transcribe.get_words(source, work, args,
                                       [(max(0.0, d["start"] - 30), d["end"] + 30)])

    hk = d.get("hook_first") or {}
    if not hk:   # rendered without narration: the picked hook is still in plan.json
        try:
            pc = json.loads((outdir / "plan.json").read_text(encoding="utf-8"))["clips"][me.index]
            if pc.get("hook_start") is not None and abs(pc["start"] - d["start"]) < 0.5:
                hk = {"start": pc["hook_start"], "end": pc["hook_end"]}
        except (OSError, ValueError, KeyError, IndexError):
            pass
    clip = Clip(start=d["start"], end=d["end"], title=d["title"], hook=d.get("hook", ""),
                emphasis=d.get("emphasis", []), file=str(outdir / d["file"]),
                hook_start=hk.get("start"), hook_end=hk.get("end"),
                mood=d.get("mood", ""), beats=d.get("beats") or [],
                voiceover=(me.voiceover if me.voiceover is not None
                           else d.get("voiceover_script", "")))
    if me.voiceover is None and clip.voiceover.strip() and args.content == "stream":
        from . import voiceover               # an old line: make it name its source
        who = data["rights"].get("creator") or {}
        clip.voiceover = voiceover.credit_line(
            clip.voiceover, (who.get("name") or who.get("handle", "")).lstrip("@") or
            "the streamer", "stream" if source.was_live else "video")
    if not clip.voiceover.strip():
        args.no_voiceover = True
    credit = data["rights"].get("credit", "")
    loud = highlights.loudness_per_second(source.video, source.duration, work)
    facecam = None
    if args.layout in ("auto", "split"):
        from . import facecam as facecam_mod
        facecam = facecam_mod.detect(source.video, source.duration, work, source.width,
                                     source.height)
    log(f"Rendering {d['file']} again")
    # render next to it first, so the portal never serves a half-written file
    tmpdir = outdir / ".rerender"
    tmpdir.mkdir(exist_ok=True)
    tmp_mp4 = tmpdir / d["file"]
    ex = render.render_clip(source, clip, words, tmp_mp4, credit, loud,
                            highlights.HYPE_WORDS, args, data.get("lang") or lang, facecam)
    for f in (tmp_mp4, tmp_mp4.with_suffix(".srt")):
        if f.exists():
            f.replace(outdir / f.name)
    d.update(ex)
    d["voiceover_script"] = clip.voiceover
    tmp = cj.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cj)
    log(json.dumps({"ok": True, "clip": me.index, "duration_out": ex["duration_out"]}))


if __name__ == "__main__":
    main()
