"""Turn a chosen moment into a finished vertical clip.

Per clip, one ffmpeg pass does:
  reframe to 9:16 (face tracking / blurred background / centre crop)
  -> punch-in zooms on key words -> burned-in word-by-word captions
  -> hook title + source credit -> progress bar -> fades -> loudness normalise
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from .common import Clip, Word, log, run

W, H, FPS = 1080, 1920, 30
FONTS_DIR = Path(__file__).parent / "fonts"


# ------------------------------------------------------------------ reframe

def track_faces(video: Path, start: float, dur: float, src_w: int, src_h: int,
                sample_fps: float = 3.0):
    """Return [(t, x_center 0..1 or None)] for sampled frames, using OpenCV."""
    try:
        import cv2
        cv2.CascadeClassifier  # removed in OpenCV 5
    except (ImportError, AttributeError):
        log("    face tracking needs: pip install 'opencv-python-headless<5' (using blur layout)")
        return []
    sw = 480
    sh = int(round(src_h * sw / src_w / 2) * 2)
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video), "-vf", f"fps={sample_fps},scale={sw}:{sh},format=gray",
                        "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    frames = np.frombuffer(p.stdout, dtype=np.uint8)
    n = len(frames) // (sw * sh)
    frames = frames[: n * sw * sh].reshape(n, sh, sw)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    out = []
    for i, f in enumerate(frames):
        faces = cascade.detectMultiScale(f, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(max(16, sw // 25),) * 2)
        if len(faces):
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            out.append((i / sample_fps, (x + w / 2) / sw))
        else:
            out.append((i / sample_fps, None))
    return out


def camera_holds(samples, jump: float = 0.08, settle: int = 3, max_segments: int = 40):
    """Turn noisy face positions into steady camera positions that only move when
    the subject really moves (like an editor cutting between framings)."""
    found = [x for _, x in samples if x is not None]
    if not found:
        return []
    pos = float(np.median(found[:5]))
    segs = [(0.0, pos)]
    pending: list[tuple[float, float]] = []
    for t, x in samples:
        if x is None:
            continue
        if abs(x - pos) > jump:
            pending.append((t, x))
            if len(pending) >= settle and np.ptp([p[1] for p in pending]) < jump:
                pos = float(np.median([p[1] for p in pending]))
                segs.append((pending[0][0], pos))
                pending = []
            elif len(pending) >= settle:
                pending = pending[1:]
        else:
            pending = []
    # drop segments shorter than 1.5 s
    clean = [segs[0]]
    for t, x in segs[1:]:
        if t - clean[-1][0] < 1.5:
            clean[-1] = (clean[-1][0], x)
        else:
            clean.append((t, x))
    return clean[:max_segments]


def reframe_filter(layout: str, src_w: int, src_h: int, holds, inp: str = "0:v",
                   out: str = "rf") -> str:
    """Filter chain from [inp] to a 1080x1920 stream labelled [out]."""
    if src_w and src_h and src_h / src_w >= 1.7:          # already vertical
        return (f"[{inp}]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[{out}]")
    cw = int(src_h * 9 / 16) // 2 * 2
    if layout == "face" and holds:
        def px(x):
            return int(min(max(x * src_w - cw / 2, 0), src_w - cw))
        # nested if(): position k holds from holds[k].t until holds[k+1].t
        expr = str(px(holds[-1][1]))
        for k in range(len(holds) - 2, -1, -1):
            expr = f"if(lt(t\\,{holds[k + 1][0]:.2f})\\,{px(holds[k][1])}\\,{expr})"
        return f"[{inp}]crop={cw}:{src_h}:'{expr}':0,scale={W}:{H}:flags=lanczos,setsar=1[{out}]"
    if layout == "center":
        return f"[{inp}]crop={cw}:{src_h},scale={W}:{H}:flags=lanczos,setsar=1[{out}]"
    # blur: the full frame in the middle over a blurred, zoomed copy of itself
    return (f"[{inp}]split=2[{out}bgs][{out}fgs];"
            f"[{out}bgs]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            f"boxblur=12:2,eq=brightness=-0.12:saturation=1.2,scale={W}:{H},setsar=1[{out}bg];"
            f"[{out}fgs]scale={W}:-2:flags=lanczos,setsar=1[{out}fg];"
            f"[{out}bg][{out}fg]overlay=(W-w)/2:(H-h)/2-80[{out}]")


def shift_holds(holds, offset: float, length: float):
    """Camera holds for a sub-range [offset, offset+length] of the clip."""
    if not holds:
        return []
    cur = holds[0][1]
    for t, x in holds:
        if t <= offset:
            cur = x
    out = [(0.0, cur)] + [(t - offset, x) for t, x in holds if offset < t < offset + length]
    return out


# ------------------------------------------------------------------ captions (ASS)

def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _bgr(hex_rgb: str, alpha: int = 0) -> str:
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _clean(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def _wrap(text: str, width: int = 20) -> str:
    out, line = [], ""
    for w in text.split():
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return "\\N".join(out)


def chunk_words(words: list[Word], max_words: int, max_chars: int = 22):
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        chars = sum(len(x.text) + 1 for x in cur)
        if (nxt is None or len(cur) >= max_words or chars >= max_chars
                or nxt.start - w.end > 0.45 or re.search(r"[.!?,;:]$", w.text)):
            chunks.append(cur)
            cur = []
    return chunks


def build_ass(words: list[Word], dur: float, clip: Clip, credit: str, args,
              teaser: float | None = None) -> str:
    st = args.style
    fs = {"bold": 86, "clean": 70, "minimal": 60}[st]
    outline = {"bold": 7, "clean": 5, "minimal": 3}[st]
    base, hi, emph = _bgr("FFFFFF"), _bgr(args.highlight), _bgr(args.emphasis_color)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{args.font},{fs},{base},{base},&H00000000,&H80000000,0,0,0,0,100,100,1,0,"
        f"1,{outline},3,2,90,90,{args.caption_margin},1",
        f"Style: Hook,{args.font},66,&H00000000,&H00000000,{_bgr(args.hook_bg)},&H00000000,0,0,0,0,"
        f"100,100,0,0,3,22,0,8,90,90,250,1",
        f"Style: Credit,{args.font},40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,"
        f"100,100,1,0,1,3,1,2,60,60,64,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    def ev(a, b, style, text, layer=0):
        lines.append(f"Dialogue: {layer},{_ass_time(a)},{_ass_time(b)},{style},,0,0,0,,{text}")

    if not args.no_captions:
        emphasis = {re.sub(r"\W", "", e.lower()) for e in clip.emphasis}
        chunks = chunk_words(words, args.words_per_line)
        for ci, ch in enumerate(chunks):
            nxt_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else dur
            ch_end = min(nxt_start, ch[-1].end + 0.6)
            toks = []
            for w in ch:
                t = _clean(w.text)
                if st != "minimal":
                    t = re.sub(r"[.,;:]+$", "", t)
                toks.append(t.upper() if args.uppercase else t)
            for k, w in enumerate(ch):
                a = ch[0].start if k == 0 else w.start
                b = ch[k + 1].start if k + 1 < len(ch) else ch_end
                if b - a < 0.02:
                    continue
                parts = []
                for m, t in enumerate(toks):
                    key = re.sub(r"\W", "", ch[m].text.lower())
                    if m == k and st != "minimal":
                        parts.append(f"{{\\c{hi}\\fscx112\\fscy112}}{t}{{\\r}}")
                    elif key in emphasis:
                        parts.append(f"{{\\c{emph}}}{t}{{\\r}}")
                    else:
                        parts.append(t)
                pop = "{\\fscx88\\fscy88\\t(0,90,\\fscx100\\fscy100)}" if k == 0 else ""
                ev(a, b, "Cap", pop + " ".join(parts))

    if clip.hook and not args.no_hook:
        shown = teaser if teaser else (clip.hook_len if clip.has_hook_first else args.hook_seconds)
        ev(0.0, min(max(shown, 1.0), dur), "Hook",
           "{\\fad(120,250)}" + _wrap(_clean(clip.hook.upper()), 22), layer=2)
    if credit:
        ev(0.0, dur, "Credit", _clean(credit), layer=1)
    return "\n".join(lines) + "\n"


def write_srt(words: list[Word], path: Path, max_words: int = 7) -> None:
    def ts(t):
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    out = []
    for i, ch in enumerate(chunk_words(words, max_words, 42), 1):
        out.append(f"{i}\n{ts(ch[0].start)} --> {ts(ch[-1].end)}\n{' '.join(w.text for w in ch)}\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------ punch-ins

def punch_times(words: list[Word], clip: Clip, loud: np.ndarray | None, dur: float,
                hype: list[str]) -> list[float]:
    emph = {re.sub(r"\W", "", e.lower()) for e in clip.emphasis}
    cands = [w.start for w in words if re.sub(r"\W", "", w.text.lower()) in emph]
    if not cands:
        cands = [w.start for w in words
                 if any(re.sub(r"\W", "", w.text.lower()) == h for h in hype)]
    if not cands and loud is not None and len(loud) > 4:
        z = (loud - loud.mean()) / (loud.std() + 1e-9)
        cands = [float(i) for i in np.argsort(-z)[:6] if z[i] > 1.5]
    out: list[float] = []
    for t in sorted(cands):
        if 2.5 < t < dur - 1.5 and (not out or t - out[-1] >= 4.0):
            out.append(t)
    return out[:6]


# ------------------------------------------------------------------ render

def ff_path(p) -> str:
    """A file path as an ffmpeg filter option value (unquoted).
    ffmpeg unescapes twice: once for the filter's option list (: ' \\ are
    special), then once for the filtergraph ([ ] , ; ' \\ are special).
    Windows paths need this for the drive colon, e.g. C:/Users/..."""
    s = str(p).replace("\\", "/")
    s = re.sub(r"([\\':])", r"\\\1", s)
    return re.sub(r"([\\'\[\],;])", r"\\\1", s)


VO_DELAY = 0.15        # narration starts this long after the clip


def _words_between(words: list[Word], a: float, b: float, shift: float) -> list[Word]:
    """Words spoken inside [a, b], moved so that a lands on `shift`."""
    return [Word(max(w.start, a) - a + shift, min(w.end, b) - a + shift, w.text)
            for w in words if w.end > a and w.start < b]


def _spoken_words(text: str, a: float, b: float) -> list[Word]:
    """Narration words spread over [a, b] by length (Kokoro gives no word times here)."""
    ws = text.split()
    total = sum(len(w) + 1 for w in ws) or 1
    out, t = [], a
    for w in ws:
        d = (b - a) * (len(w) + 1) / total
        out.append(Word(t, t + d, w))
        t += d
    return out


def _bleep(inp: str, out: str, iv: list[tuple[float, float]], dur: float, tag: str) -> str:
    """Mute [inp] during iv and put a 1 kHz beep there instead."""
    if not iv:
        return f"[{inp}]aformat=channel_layouts=stereo[{out}]"
    on = "+".join(f"between(t\\,{a:.3f}\\,{b:.3f})" for a, b in iv)
    return (f"[{inp}]aformat=channel_layouts=stereo,volume=0:enable='{on}'[{tag}m];"
            f"sine=frequency=1000:sample_rate=48000:duration={dur + 0.5:.3f},"
            f"aformat=channel_layouts=stereo,volume=1.6,volume=0:enable='not({on})'[{tag}s];"
            f"[{tag}m][{tag}s]amix=inputs=2:duration=first:normalize=0[{out}]")


def render_clip(source, clip: Clip, words: list[Word], out: Path, credit: str,
                loud_all: np.ndarray | None, hype: list[str], args, lang: str = "en") -> dict:
    """Renders [hook teaser] -> smooth transition -> [whole clip], or just the clip."""
    main_len = clip.duration
    hook = clip.has_hook_first
    T = min(args.transition_seconds, clip.hook_len / 2) if hook else 0.0
    # narrator line (Kokoro) over the footage just before the hook moment
    vo, lead = None, 0.0
    if hook:
        from . import voiceover
        vo = voiceover.prepare(clip, out, args, lang)
        if vo:
            lead = min(vo["dur"] + VO_DELAY + 0.35, clip.hook_start)
            if lead < vo["dur"] + VO_DELAY:
                log("    no narration: not enough footage before the hook")
                vo["wav"].unlink(missing_ok=True)
                vo, lead = None, 0.0
    seg_start = clip.hook_start - lead if hook else clip.start
    hook_len = clip.hook_len + lead
    # the clip starts when the transition starts, so the two overlap by T seconds
    main_at = hook_len - T if hook else 0.0
    dur = main_at + main_len

    if hook:
        cw = ((_spoken_words(vo["text"], VO_DELAY, VO_DELAY + vo["dur"]) if vo else [])
              + _words_between(words, clip.hook_start, clip.hook_end - T, lead)
              + _words_between(words, clip.start, clip.end, main_at))
    else:
        cw = _words_between(words, clip.start, clip.end, 0.0)
    # swearing: beep the audio (per input, on its own timeline) and star the captions
    from . import safety
    beep_h = beep_m = []
    if not args.no_bleep:
        beep_m = safety.bleep_intervals(_words_between(words, clip.start, clip.end, 0.0))
        if hook:
            beep_h = safety.bleep_intervals(
                _words_between(words, seg_start, clip.hook_end, 0.0))
        cw = safety.censor_words(cw)

    layout, holds, coverage = args.layout, [], 0.0
    vertical_src = source.height / max(1, source.width) >= 1.7
    if layout in ("auto", "face") and not vertical_src:
        samples = track_faces(source.video, clip.start, main_len, source.width, source.height)
        coverage = sum(1 for _, x in samples if x is not None) / max(1, len(samples))
        holds = camera_holds(samples) if coverage >= 0.3 else []
        if layout == "auto":
            layout = "face" if holds else "blur"
        elif not holds:
            log("    no faces found, using blurred background instead")
            layout = "blur"

    ass_path = out.with_suffix(".ass")
    ass_path.write_text(build_ass(cw, dur, clip, credit, args, hook_len if hook else None),
                        encoding="utf-8")
    write_srt(cw, out.with_suffix(".srt"))

    inputs: list[str] = []
    chain: list[str] = []
    if hook:
        inputs += ["-ss", f"{seg_start:.3f}", "-t", f"{hook_len:.3f}", "-i", str(source.video)]
        inputs += ["-ss", f"{clip.start:.3f}", "-t", f"{main_len:.3f}", "-i", str(source.video)]
        hholds = shift_holds(holds, seg_start - clip.start, hook_len)
        chain.append(reframe_filter(layout, source.width, source.height, hholds, "0:v", "rh"))
        chain.append(reframe_filter(layout, source.width, source.height, holds, "1:v", "rm"))
        norm = f"fps={FPS},format=yuv420p,settb=AVTB"
        chain.append(f"[rh]{norm}[vh];[rm]{norm}[vm]")
        chain.append(f"[vh][vm]xfade=transition={args.transition}:duration={T:.3f}"
                     f":offset={main_at:.3f}[rf]")
        if vo:
            inputs += ["-i", str(vo["wav"])]
            up = max(0.0, lead - 0.35)          # original audio comes back up over 0.35 s
            v = args.vo_volume
            chain.append(_bleep("0:a", "a0", beep_h, hook_len, "bh"))
            chain.append(f"[a0]aresample=48000,volume='{v}+(1-{v})*clip((t-{up:.3f})/0.35\\,0\\,1)'"
                         f":eval=frame[ahd];"
                         f"[2:a]aresample=48000,aformat=channel_layouts=stereo,"
                         f"highpass=f=90,equalizer=f=3200:t=q:w=1.2:g=4,"
                         f"acompressor=threshold=0.1:ratio=3:attack=5:release=80:makeup=2,"
                         f"adelay={int(VO_DELAY * 1000)}:all=1,volume=1.1[vo];"
                         f"[ahd][vo]amix=inputs=2:duration=first:normalize=0[ah]")
        else:
            chain.append(_bleep("0:a", "a0", beep_h, hook_len, "bh"))
            chain.append("[a0]aresample=48000[ah]")
        chain.append(_bleep("1:a", "a1", beep_m, main_len, "bm"))
        chain.append(f"[a1]aresample=48000[am];"
                     f"[ah][am]acrossfade=d={T:.3f}:c1=tri:c2=tri[ax]")
        audio_in = "ax"
    else:
        inputs += ["-ss", f"{clip.start:.3f}", "-t", f"{main_len:.3f}", "-i", str(source.video)]
        chain.append(reframe_filter(layout, source.width, source.height, holds))
        chain.append(_bleep("0:a", "a0", beep_m, main_len, "bm"))
        audio_in = "a0"
    cur = "rf"
    vf = [f"fps={FPS}"]
    loud = None
    if loud_all is not None:
        parts = [loud_all[int(clip.start):int(np.ceil(clip.end))]]
        if hook:
            parts.insert(0, loud_all[int(clip.hook_start):int(np.ceil(clip.hook_end))])
        loud = np.concatenate(parts) if parts else None
    punches = [] if args.no_zoom else punch_times(cw, clip, loud, dur, hype)
    if punches:
        terms = "+".join(f"between(it\\,{t - 0.05:.2f}\\,{t + 1.3:.2f})" for t in punches)
        vf.append(f"zoompan=z='1+{args.zoom_amount}*({terms})':"
                  f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}")
    vf.append(f"ass={ff_path(ass_path)}:fontsdir={ff_path(FONTS_DIR)}")
    if not args.no_progress:
        vf.append(f"drawbox=x=0:y=ih-12:w='iw*t/{dur:.3f}':h=12:color={args.highlight}@0.9:t=fill")
    vf.append(f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(0, dur - 0.35):.3f}:d=0.35")
    chain.append(f"[{cur}]" + ",".join(vf) + "[v]")
    af = (f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.15,"
          f"afade=t=out:st={max(0, dur - 0.35):.3f}:d=0.35,aresample=48000")
    chain.append(f"[{audio_in}]{af}[a]")

    cmd = (["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + inputs +
           ["-filter_complex", ";".join(chain), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
    run(cmd, verbose=args.verbose)
    if not args.keep_ass:
        ass_path.unlink(missing_ok=True)
    if vo:
        vo["wav"].unlink(missing_ok=True)
    return {"layout": layout, "face_coverage": round(coverage, 2), "punch_ins": punches,
            "duration_out": round(dur, 2),
            "hook_first": ({"start": round(clip.hook_start, 2), "end": round(clip.hook_end, 2),
                            "length": round(hook_len, 2), "lead": round(lead, 2),
                            "transition": args.transition}
                           if hook else None),
            "bleeps": len(beep_h) + len(beep_m),
            "voiceover": ({"text": vo["text"], "voice": args.vo_voice,
                           "length": round(vo["dur"], 2)} if vo else None)}
