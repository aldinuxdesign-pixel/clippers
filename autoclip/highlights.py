"""Find the moments most likely to work as short clips.

Two pickers:
  * AI (Claude): reads the whole transcript plus "most replayed" and loudness
    signals, and picks self-contained moments with a strong hook and payoff.
  * Heuristic (no API key needed): scores sliding windows by replay heatmap,
    loudness, speaking pace and hype words.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

import numpy as np

from .common import Clip, Sentence, fmt_time, log

HYPE_WORDS = [
    # Indonesian
    "gila", "anjir", "anjay", "wow", "astaga", "serius", "rahasia", "ternyata", "jangan",
    "kenapa", "parah", "gokil", "sumpah", "bayangin", "bahaya", "penting", "fakta",
    "pertama kali", "nggak nyangka", "gak nyangka", "kaget", "salah", "uang", "juta", "miliar",
    "tips", "cara", "kesalahan", "rahasianya", "masalahnya", "intinya", "jujur",
    # English
    "crazy", "insane", "secret", "never", "always", "mistake", "wrong", "truth", "honestly",
    "million", "billion", "money", "why", "how to", "the problem", "nobody", "everyone",
    "shocking", "unbelievable", "actually", "biggest", "worst", "best", "story",
]


# ------------------------------------------------------------------ signals

def loudness_per_second(video, duration: float) -> np.ndarray:
    """RMS loudness (dB) for each second of the video."""
    sr = 8000
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                        "-ar", str(sr), "-f", "s16le", "-"], stdout=subprocess.PIPE)
    a = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(np.ceil(len(a) / sr)) or 1
    a = np.pad(a, (0, n * sr - len(a)))
    rms = np.sqrt(np.mean(a.reshape(n, sr) ** 2, axis=1) + 1e-10)
    return 20 * np.log10(rms)


def heat_per_second(heatmap: list, duration: float) -> np.ndarray:
    n = int(np.ceil(duration)) or 1
    h = np.zeros(n, dtype=np.float32)
    for seg in heatmap or []:
        a, b = int(seg.get("start_time", 0)), int(np.ceil(seg.get("end_time", 0)))
        h[max(0, a):min(n, b)] = float(seg.get("value", 0))
    return h


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


# ------------------------------------------------------------------ windows

def candidate_windows(sents: list[Sentence], min_len: float, max_len: float,
                      ideal: float) -> list[tuple[int, int]]:
    """(first_sentence, last_sentence) windows that fit the length limits."""
    out = []
    for i in range(len(sents)):
        best = None
        for j in range(i, len(sents)):
            d = sents[j].end - sents[i].start
            if d > max_len:
                break
            if d >= min_len and (best is None or abs(d - ideal) < abs(best[1] - ideal)):
                best = (j, d)
        if best:
            out.append((i, best[0]))
    return out


def heuristic_pick(sents, duration, loud, heat, args) -> list[Clip]:
    wins = candidate_windows(sents, args.min_len, args.max_len, args.ideal_len)
    if not wins:
        return []
    feats = []
    for i, j in wins:
        a, b = int(sents[i].start), max(int(sents[i].start) + 1, int(np.ceil(sents[j].end)))
        text = " ".join(s.text for s in sents[i:j + 1]).lower()
        nwords = sum(len(s.words) for s in sents[i:j + 1])
        first = sents[i].text.lower()
        feats.append([
            heat[a:b].mean() if heat.any() else 0.0,               # most replayed
            loud[a:b].mean(),                                       # energy
            loud[a:b].std(),                                        # dynamics
            nwords / max(1.0, sents[j].end - sents[i].start),      # pace
            sum(text.count(k) for k in HYPE_WORDS) + text.count("!") + text.count("?"),
            1.0 if ("?" in first or any(k in first for k in HYPE_WORDS)) else 0.0,  # hook
        ])
    F = np.array(feats, dtype=np.float32)
    weights = np.array([2.5, 0.8, 0.6, 0.5, 1.0, 0.6], dtype=np.float32)
    if not heat.any():
        weights[0] = 0
    score = sum(_z(F[:, k]) * weights[k] for k in range(F.shape[1])) / weights.sum()

    order = np.argsort(-score)
    chosen: list[tuple[int, int, float]] = []
    for k in order:
        i, j = wins[k]
        s, e = sents[i].start, sents[j].end
        if any(not (e <= cs or s >= ce) for cs, ce, _ in
               ((sents[a].start, sents[b].end, 0) for a, b, _ in chosen)):
            continue
        # keep strong moments; always allow up to min_clips if they exist
        if len(chosen) >= args.min_clips and score[k] < args.threshold:
            break
        chosen.append((i, j, float(score[k])))
        if len(chosen) >= args.max_clips:
            break

    clips = []
    smin = min((c[2] for c in chosen), default=0)
    smax = max((c[2] for c in chosen), default=1)
    for i, j, sc in chosen:
        first = sents[i].text
        title = first if len(first) <= 70 else first[:67].rsplit(" ", 1)[0] + "..."
        pct = 50 + 49 * (sc - smin) / (smax - smin) if smax > smin else 75
        clips.append(Clip(start=sents[i].start, end=sents[j].end, title=title,
                          hook=_short_hook(first),
                          reason="Auto-scored: replay heatmap, loudness, pace, hype words",
                          score=int(pct)))
    return clips


def _short_hook(sentence: str, max_words: int = 8) -> str:
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    cut = " ".join(words[:max_words - 1])
    # prefer ending at a comma inside the cut
    if "," in cut:
        cut = cut[:cut.rfind(",")]
    return cut.rstrip(",;:") + "…"


# ------------------------------------------------------------------ Claude

SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "title": {"type": "string"},
                    "hook": {"type": "string"},
                    "reason": {"type": "string"},
                    "score": {"type": "integer"},
                    "description": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "emphasis_words": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["start_line", "end_line", "title", "hook", "reason", "score",
                             "description", "hashtags", "emphasis_words"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

SYSTEM = """You are an expert short-form video editor who finds the moments in a long video \
that will perform best as standalone vertical clips (YouTube Shorts, TikTok, Reels).

A great clip:
- Opens with a hook in its first 3 seconds: a bold claim, a question, a surprise, conflict, \
or an emotional line. Never start mid-thought or on filler ("so", "um", "jadi gini").
- Is self-contained: a viewer with no context understands it.
- Has a payoff: a punchline, answer, insight, reveal, strong opinion or emotional peak, and \
ends right after it.
- Is high energy or high value: funny, surprising, controversial, useful, relatable or moving.

Rules:
- Only choose genuinely strong moments. Fewer excellent clips beat padding with weak ones.
- Clips must not overlap.
- Respect the requested duration range using the line timestamps.
- Write title, hook, description and hashtags in the same language as the transcript \
unless told otherwise. Titles are catchy but honest (no clickbait that misleads).
- hook: on-screen text of at most 8 words shown during the first seconds.
- emphasis_words: up to 6 single words from the clip worth highlighting in the captions.
- score: 0-100 estimate of how well the clip would perform.
- Rank clips from best to worst."""


def ai_pick(sents: list[Sentence], duration: float, loud, heat, meta: dict, args) -> list[Clip]:
    import anthropic

    lines = [f"[{i}] {fmt_time(s.start)}-{fmt_time(s.end)} {s.text}" for i, s in enumerate(sents)]
    signals = []
    if heat.any():
        top = np.argsort(-heat)[:20]
        signals.append("Most-replayed seconds (YouTube heatmap, strongest first): "
                       + ", ".join(fmt_time(t) for t in sorted(top, key=lambda t: -heat[t])))
    lz = _z(loud)
    peaks = [int(t) for t in np.argsort(-lz)[:25] if lz[t] > 1.5]
    if peaks:
        signals.append("Loudest moments (laughter/shouting/excitement): "
                       + ", ".join(fmt_time(t) for t in sorted(peaks)))
    lang_note = f"Write titles/descriptions/hashtags in: {args.out_lang}." if args.out_lang else ""
    user = f"""Video title: {meta.get('title', '')}
Channel: {meta.get('channel', '')}
Duration: {fmt_time(duration)}

Pick between 1 and {args.max_clips} clips (aim for {args.min_clips}-{args.max_clips} if the \
video has that many strong moments). Each clip must be {args.min_len:.0f}-{args.max_len:.0f} \
seconds long, ideally around {args.ideal_len:.0f} seconds. A clip runs from the start of \
start_line to the end of end_line. {lang_note}

{chr(10).join(signals)}

Transcript (one line per sentence, [index] start-end text):
{chr(10).join(lines)}"""

    client = anthropic.Anthropic()
    log(f"Asking Claude ({args.model}) to pick the best moments...")
    try:
        resp = client.beta.messages.create(
            model=args.model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "high",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        raise SystemExit("error: Anthropic API key was rejected. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        raise SystemExit("error: Claude API rate limit reached. Try again shortly, or use --no-ai.")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"error: Claude API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        raise SystemExit("error: could not reach the Claude API. Check your connection, or use --no-ai.")

    if resp.stop_reason == "refusal":
        raise SystemExit("error: Claude declined to analyse this video. Try --no-ai.")
    if resp.stop_reason == "max_tokens":
        raise SystemExit("error: Claude's answer was cut off. Try a lower --max-clips.")
    text = next(b.text for b in resp.content if b.type == "text")
    data = json.loads(text)

    clips: list[Clip] = []
    for c in data["clips"]:
        i, j = c["start_line"], c["end_line"]
        if not (0 <= i <= j < len(sents)):
            continue
        clip = Clip(start=sents[i].start, end=sents[j].end, title=c["title"].strip(),
                    hook=c["hook"].strip(), reason=c["reason"].strip(),
                    score=int(c["score"]), description=c["description"].strip(),
                    hashtags=[h if h.startswith("#") else "#" + h for h in c["hashtags"]],
                    emphasis=[w.lower() for w in c["emphasis_words"]])
        if clip.duration < args.min_len * 0.6 or clip.duration > args.max_len * 1.5:
            log(f"  skipping '{clip.title}' ({clip.duration:.0f}s is outside the length range)")
            continue
        if any(not (clip.end <= o.start or clip.start >= o.end) for o in clips):
            continue
        clips.append(clip)
    return clips[: args.max_clips]


# ------------------------------------------------------------------ entry

def pick_clips(source, sents: list[Sentence], args) -> list[Clip]:
    log("Measuring loudness...")
    loud = loudness_per_second(source.video, source.duration)
    heat = heat_per_second(source.heatmap, source.duration)
    if heat.any():
        log("Using YouTube 'Most replayed' data as a signal.")

    use_ai = not args.no_ai
    if use_ai and not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                       or _has_ant_profile()):
        log("No Anthropic credentials found (set ANTHROPIC_API_KEY or run `ant auth login`); "
            "using the built-in scorer instead.")
        use_ai = False
    if use_ai:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            log("anthropic package not installed; using the built-in scorer.")
            use_ai = False

    if use_ai:
        clips = ai_pick(sents, source.duration, loud, heat,
                        {"title": source.title, "channel": source.channel}, args)
    else:
        log("Scoring moments with the built-in scorer...")
        clips = heuristic_pick(sents, source.duration, loud, heat, args)

    # small breathing room around speech, kept inside the video
    for c in clips:
        c.start = max(0.0, c.start - 0.15)
        c.end = min(source.duration, c.end + 0.35)
    return clips


def _has_ant_profile() -> bool:
    cfg = os.path.expanduser("~/.config/anthropic")
    return os.path.isdir(cfg) and any(os.scandir(cfg))
