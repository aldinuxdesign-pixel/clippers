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

from .common import (Clip, Sentence, claude_code_auth, claude_code_env, claude_code_exe,
                     fmt_time, log)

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

def loudness_per_second(video, duration: float, workdir=None) -> np.ndarray:
    """RMS loudness (dB) for each second of the video (cached in workdir)."""
    from . import music
    if workdir is not None:
        return music.analyse_audio(video, duration, workdir, events=False)[0]
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        return music.analyse_audio(video, duration, Path(tmp), events=False)[0]


def heat_per_second(heatmap: list, duration: float) -> np.ndarray:
    n = int(np.ceil(duration)) or 1
    h = np.zeros(n, dtype=np.float32)
    for seg in heatmap or []:
        a, b = int(seg.get("start_time", 0)), int(np.ceil(seg.get("end_time", 0)))
        h[max(0, a):min(n, b)] = float(seg.get("value", 0))
    return h


def replay_lift(heatmap: list, duration: float, bad=None,
                intro: float = 60.0) -> tuple[np.ndarray, list[dict]]:
    """YouTube "Most replayed" as a per-second strength 0-1, plus its peaks.

    The raw heatmap is a poor score on its own: the opening is always high (everyone
    starts there), and one huge peak (often exactly the part we may not use: nudity,
    music) flattens every other peak. So: the opening counts as 0, the strength is
    measured from the video's typical level (median) up to the highest *usable* peak,
    and seconds we may not use are 0."""
    n = int(np.ceil(duration)) or 1
    lift = np.zeros(n, dtype=np.float32)
    segs = [(float(s.get("start_time", 0)), float(s.get("end_time", 0)), float(s.get("value", 0)))
            for s in heatmap or [] if s.get("end_time", 0) > s.get("start_time", 0)]
    if len(segs) < 5:
        return lift, []
    badm = np.zeros(n, bool) if bad is None else np.asarray(bad[:n], bool)
    vals = np.array([v for _, _, v in segs])
    base = float(np.median(vals))
    info = []
    for a, b, v in segs:
        ia, ib = int(a), max(int(a) + 1, int(np.ceil(b)))
        frac_bad = float(badm[ia:ib].mean()) if ib <= n and ib > ia else 0.0
        info.append({"start": a, "end": b, "value": v, "intro": a < intro,
                     "usable": a >= intro and frac_bad < 0.5})
    usable = [x["value"] for x in info if x["usable"]]
    top = max(usable) if usable else 0.0
    if top < base * 1.15 + 0.02:                       # flat: nothing stands out
        return lift, []
    seg_lift = np.array([0.0 if x["intro"] else
                         float(np.clip((x["value"] - base) / (top - base), 0, 1))
                         for x in info])
    centers = np.array([(x["start"] + x["end"]) / 2 for x in info])
    lift = np.interp(np.arange(n) + 0.5, centers, seg_lift).astype(np.float32)
    lift[badm] = 0.0
    vmax = float(vals.max())
    peaks = []
    for k, x in enumerate(info):
        v = x["value"]
        left = info[k - 1]["value"] if k else -1
        right = info[k + 1]["value"] if k + 1 < len(info) else -1
        if v >= left and v >= right and not x["intro"] and v > base * 1.15:
            peaks.append({**x, "lift": float(seg_lift[k]),
                          "pct": int(round(100 * v / vmax)) if vmax else 0})
    peaks.sort(key=lambda p: -p["value"])
    return lift, peaks[:12]


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


# ------------------------------------------------------------------ windows

def untranscribed(covered, a: float, b: float) -> list[tuple[float, float]]:
    """Parts of [a, b) that were not transcribed (a long video is only scanned in
    places). `covered` is None when the whole video was transcribed. A pause in the
    talk is not one of these: a silent stretch of a cutscene is fine inside a clip."""
    if covered is None:
        return []
    from .transcribe import _uncovered
    return _uncovered(covered, a, b, min_len=3.0)


def candidate_windows(sents: list[Sentence], min_len: float, max_len: float,
                      ideal: float, covered=None) -> list[tuple[int, int]]:
    """(first_sentence, last_sentence) windows that fit the length limits."""
    out = []
    for i in range(len(sents)):
        best = None
        for j in range(i, len(sents)):
            d = sents[j].end - sents[i].start
            if d > max_len or (j > i and untranscribed(covered, sents[j - 1].end,
                                                       sents[j].start)):
                break
            if d >= min_len and (best is None or abs(d - ideal) < abs(best[1] - ideal)):
                best = (j, d)
        if best:
            out.append((i, best[0]))
    return out


def _music_secs(music, a: float, b: float, thr: float) -> int:
    if music is None:
        return 0
    seg = music[int(a):max(int(a) + 1, int(np.ceil(b)))]
    return int((seg >= thr).sum())


def _unsafe_secs(unsafe, a: float, b: float) -> int:
    if unsafe is None:
        return 0
    return int(unsafe[int(a):max(int(a) + 1, int(np.ceil(b)))].sum())


def heuristic_pick(sents, duration, loud, heat, args, music=None, unsafe=None,
                   msig=None, sig=None) -> list[Clip]:
    from . import mood as mood_mod
    wins = candidate_windows(sents, args.min_len, args.max_len, args.ideal_len,
                             (sig or {}).get("covered"))
    n0 = len(wins)
    if music is not None:
        wins = [(i, j) for i, j in wins if _music_secs(
            music, sents[i].start, sents[j].end, args.music_threshold) < args.music_seconds]
        if n0 and len(wins) < n0:
            log(f"  skipped {n0 - len(wins)} of {n0} candidate moments because they contain music")
    if unsafe is not None:
        n1 = len(wins)
        wins = [(i, j) for i, j in wins if _unsafe_secs(unsafe, sents[i].start, sents[j].end) == 0]
        if len(wins) < n1:
            log(f"  skipped {n1 - len(wins)} more: nudity or drugs on screen / in the talk")
    moods = {}
    if msig is not None:
        allowed = set(args.moods)
        keep = []
        for i, j in wins:
            m = mood_mod.score(msig, sents[i].start, sents[j].end)
            ok = {k: v for k, v in m["scores"].items() if k in allowed}
            if ok and max(ok.values()) >= args.mood_min:
                best = max(ok, key=ok.get)
                m.update(mood=best, strength=ok[best])
                moods[(i, j)] = m
                keep.append((i, j))
        if len(keep) < len(wins):
            log(f"  skipped {len(wins) - len(keep)} more without a clear mood "
                f"({', '.join(args.moods)})")
        wins = keep
    if not wins:
        return []
    interest = sig["interest"] if sig is not None and sig.get("components") else None
    feats = []
    for i, j in wins:
        a, b = int(sents[i].start), max(int(sents[i].start) + 1, int(np.ceil(sents[j].end)))
        text = " ".join(s.text for s in sents[i:j + 1]).lower()
        nwords = sum(len(s.words) for s in sents[i:j + 1])
        first = sents[i].text.lower()
        feats.append([
            heat[a:b].max() if heat.any() else 0.0,                # replay peak inside
            loud[a:b].mean(),                                       # energy
            loud[a:b].std(),                                        # dynamics
            nwords / max(1.0, sents[j].end - sents[i].start),      # pace
            sum(text.count(k) for k in HYPE_WORDS) + text.count("!") + text.count("?"),
            1.0 if ("?" in first or any(k in first for k in HYPE_WORDS)) else 0.0,  # hook
            moods[(i, j)]["strength"] if moods else 0.0,           # clear emotion
            interest[a:b].max() if interest is not None else 0.0,  # comments, chat, sounds...
            interest[a:b].mean() if interest is not None else 0.0,
        ])
    F = np.array(feats, dtype=np.float32)
    weights = np.array([3.0, 0.8, 0.6, 0.5, 1.0, 0.6, 3.0, 2.5, 1.0], dtype=np.float32)
    if getattr(args, "content", "stream") == "cutscene":
        weights[3] = weights[4] = weights[5] = 0.2   # pace and hype words mean little here
    if not moods:
        weights[6] = 0
    if interest is None:
        weights[7] = weights[8] = 0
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
        m = moods.get((i, j))
        c = Clip(start=sents[i].start, end=sents[j].end, title=title,
                 hook=_short_hook(first),
                 reason=(f"{mood_mod.LABEL_ID[m['mood']]}: {m['why']}" if m else
                         "Auto-scored: replay heatmap, loudness, pace, hype words"),
                 score=int(pct))
        if m:
            c.mood, c.mood_strength = m["mood"], m["strength"]
        clips.append(c)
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


# ------------------------------------------------------------------ hook first

def pick_hook(clip: Clip, sents: list[Sentence], loud, heat, args,
              msig=None) -> tuple[float, float] | None:
    """The clip's most gripping 3-10 s (whole sentences), to play first as a teaser.
    Must not be the clip's own opening, otherwise there is nothing to move."""
    inside = [s for s in sents if s.start >= clip.start - 0.01 and s.end <= clip.end + 0.01]
    if len(inside) < 2:
        return None
    lz = _z(loud) if loud is not None and len(loud) > 4 else None
    hz = _z(heat) if heat is not None and heat.any() else None
    best, best_score = None, -1e9
    for i in range(len(inside)):
        if inside[i].start < clip.start + args.hook_min:          # not the opening
            continue
        for j in range(i, len(inside)):
            a, b = inside[i].start, inside[j].end
            d = b - a
            if d > args.hook_max:
                break
            if d < args.hook_min:
                continue
            sa, sb = int(a), max(int(a) + 1, int(np.ceil(b)))
            text = " ".join(s.text for s in inside[i:j + 1]).lower()
            score = 0.0
            if lz is not None:
                score += 1.0 * float(lz[sa:sb].mean()) + 0.6 * float(lz[sa:sb].max())
            if hz is not None:
                score += 1.2 * float(hz[sa:sb].mean())
            score += 0.5 * sum(text.count(k) for k in HYPE_WORDS)
            score += 0.4 * (text.count("!") + text.count("?"))
            score += 0.3 * sum(1 for e in clip.emphasis if e in text)
            if msig is not None and clip.mood:
                from .mood import hook_bonus
                score += hook_bonus(msig, clip.mood, a, b)
            score -= 0.05 * abs(d - 7)                                  # ~7 s reads best
            if score > best_score:
                best, best_score = (a, b), score
    return best


def _title_from(text: str, limit: int = 70) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0]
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
                    "hook_start_line": {"type": "integer"},
                    "hook_end_line": {"type": "integer"},
                    "commentary": {"type": "string"},
                    "voiceover": {"type": "string"},
                    "mood": {"type": "string",
                             "enum": ["funny", "sad", "awkward", "confused", "shocked",
                                      "wholesome"]},
                    "beats": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "line": {"type": "integer"},
                            "kind": {"type": "string",
                                     "enum": ["shocked", "overreact", "hype", "laugh",
                                              "sad", "awkward", "confused", "wholesome"]},
                            "text": {"type": "string"},
                        },
                        "required": ["line", "kind", "text"],
                        "additionalProperties": False}},
                },
                "required": ["start_line", "end_line", "title", "hook", "reason", "score",
                             "description", "hashtags", "emphasis_words", "hook_start_line",
                             "hook_end_line", "commentary", "voiceover", "mood", "beats"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

COPYWRITING = """
Copywriting (this decides whether anyone stops scrolling, so make every word earn its place):
- Be specific to THIS moment: name the person or character and the concrete situation, \
stakes or detail from the transcript (a number, an object, a decision, a quote). A line that \
would fit any other clip is a failed line.
- Create a curiosity gap: make the viewer need to see what happens, never tell them the \
outcome. Tension, stakes, contradiction or a surprising detail beat adjectives.
- Banned filler: "you won't believe", "wait for it", "watch till the end", "insane", \
"crazy", "epic", "this is wild", "must see", "gone wrong" (unless literally true), \
"like and subscribe", emoji in titles, ALL CAPS titles.
- title: 35-60 characters, never more than 60 (count them; cut words, not meaning), the \
strongest word or name first, one clear idea, reads like \
something a person would actually say. Patterns that work: "Speed bet his whole car on one \
heist", "Price had one rule for the cartel. They broke it", "The moment Speed realized \
Lucia lied".
- hook (on-screen text): 3-6 words, does a different job than the title: a quote fragment, \
the stakes or a sharp question, readable in one second. It must not repeat the title.
- voiceover: the first thing heard, spoken over the muted footage of the hook moment, so it \
sets up exactly what the viewer is watching ("This is the second Speed realizes his own \
crew set him up."). 8-16 words, one or two short sentences, present tense, conversational \
rhythm, natural to say out loud (no lists, no parentheses, no abbreviations a voice would \
stumble on; write numbers as words if they are short). It adds tension or context the \
title does not, never repeats the title or hook, never gives the payoff away and never \
says where the video comes from. Vary the structure from clip to clip.
- description: 1-2 sentences that add a concrete detail the title did not, then a \
specific question that makes people comment ("Would you have taken the deal?"), not a \
generic call to action.
- hashtags: 3-5 specific ones (the creator, the game or show, the topic), no generic spam.
"""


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
unless told otherwise. Catchy but honest: no clickbait that misleads.
- emphasis_words: up to 6 single words from the clip worth highlighting in the captions.
- score: 0-100 estimate of how well the clip would perform.
- hook_start_line / hook_end_line: the clip's single most gripping 3-10 seconds (whole \
lines inside the clip, NOT its first line), usually the streamer's biggest reaction. Its \
footage plays muted under the narration at the very start, then the clip plays from its \
first line, so it must make a viewer want to see how it got there.
- commentary: 1-2 sentences of the clipper's own take on the moment (a reaction, context \
or opinion a fan would add), in the same language as the title. Not a summary of the clip.
- voiceover: what a narrator says at the very start over the muted hook footage (see \
Copywriting). Always plain spoken English, no emoji, hashtags or quotes.
- beats: 1-4 moments inside the clip where the edit reacts, each a transcript line where \
the streamer visibly reacts, with kind and a meme caption. Kinds: overreact (the streamer \
screams, jumps or loses it for a second or more; the edit cuts to their face full screen), \
shocked (a sudden surprise, gasp or reveal), hype (a win, clutch play or celebration, \
"LET'S GO"), laugh (the punchline lands), confused, \
awkward (cringe or silence), sad, wholesome. text: a short meme caption in English, 1-3 \
lowercase words (uppercase for overreact and hype), like *shocked*, *visible confusion*, \
*dies inside*, *pure joy*, *LET'S GOOO*; vary them \
and fit the moment. Lines marked [SCREAM], [GASP], [LAUGH], [CRY] or [PAUSE] are where \
those sounds were heard; the strongest beats are usually there. Beats at least 4 seconds \
apart, not on the clip's first line.
- Only pick moments with a clear emotion a viewer feels right away: funny (a joke, a \
fail, laughing fits), sad (a genuine emotional moment), awkward (cringe, silence, a joke \
that lands badly), confused (nobody knows what is going on), shocked (a scare, a reveal) or \
wholesome (kindness, gratitude, pride, a genuinely sweet moment). \
Set mood to the one that fits best. Skip informational or filler moments even if they are \
loud. If fewer moments qualify, return fewer clips.
- Never pick a moment with nudity or sexual content, or with drugs (use, talk about getting \
high, buying or showing drugs); the "Unsafe" signal lists seconds a detector flagged.
- Swearing is fine (it is beeped), but never put a swear word in the title, hook, \
description, commentary or voiceover.
- Never pick a moment that contains music (songs, radio, background music) or other \
third-party content such as TV, films or other creators' videos; skip it even if it is good.
- YouTube "Most replayed" peaks are the strongest evidence you get: real viewers rewound \
to watch those seconds again. When peaks are given, build clips around the hottest usable \
peaks first (the peak holds the payoff, and ideally the hook_start_line/hook_end_line \
teaser), then add other strong moments. A clip without a peak needs a clearly great moment.
- Rank clips from best to worst.""" + COPYWRITING


SYSTEM_CUTSCENE = """You are an expert short-form video editor for gaming channels. The \
video is a game playthrough or a cutscene movie: the people speaking are the game's \
characters, not a streamer. You find the scenes that will go viral as standalone vertical \
clips (YouTube Shorts, TikTok, Reels).

Cutscene moments that go viral:
- a plot twist or reveal, a betrayal, a death or sacrifice, a shocking ending or cliffhanger
- an iconic, quotable or chilling line; a villain monologue; a boss or character entrance
- an emotional peak: a goodbye, a reunion, a breakdown, a confession
- a spectacular action set piece: chase, shootout, explosion, crash, fight choreography
- genuinely funny banter or an absurd moment
A great clip opens on tension or a striking line (never mid-sentence or on a loading \
screen), is understandable without having played the game, and ends right after the payoff.

Rules:
- Only choose genuinely strong scenes. Fewer excellent clips beat padding with weak ones.
- Clips must not overlap. Respect the requested duration range using the line timestamps.
- Prefer cinematic cutscenes (lines marked [CINEMATIC]) over plain gameplay; skip menus, \
loading, tutorials, walking and filler gameplay unless something spectacular happens.
- The game's own score is fine. Lines marked [SONG] contain a song with vocals (often a \
licensed track): a clip must NEVER include one; start and end every clip between them.
- Title, hook, description and hashtags in the language asked for (otherwise the \
transcript's). Titles tease the scene without giving its outcome away; honest, no \
misleading clickbait. Hashtags include the game's name when you can tell it.
- emphasis_words: up to 6 single words from the dialogue worth highlighting in captions.
- score: 0-100 estimate of how well the clip would perform.
- hook_start_line / hook_end_line: the scene's single most gripping 3-10 seconds (whole \
lines inside the clip, NOT its first line): the twist line, the scream, the explosion. Its \
footage plays muted under the narration at the very start, then the clip plays from its \
first line.
- commentary: 1-2 sentences of the clipper's own take (what makes the scene hit), in the \
title's language. Not a summary.
- voiceover: what a narrator says over the muted hook footage (see Copywriting). Always \
plain spoken English, no emoji, hashtags or quotes. Name the character, not the game's \
studio or the video's channel.
- beats: always an empty list.
- mood: the closest of the allowed values (shocked for twists and action, sad for \
emotional scenes, funny, wholesome, awkward, confused).
- Never pick a moment with nudity or sexual content, or with drugs; the "Unsafe" signal \
lists seconds a detector flagged. Swearing is fine (it is beeped), but never in the title, \
hook, description, commentary or voiceover.
- Evidence, strongest first: viewer comments that point at a timestamp, YouTube "Most \
replayed" peaks (only approximate on long videos: a peak covers minutes), then sudden \
loudness, explosions/gunfire, tense or sad score and fast cutting.
- Rank clips from best to worst.""" + COPYWRITING


def _system(args) -> str:
    return SYSTEM_CUTSCENE if getattr(args, "content", "stream") == "cutscene" else SYSTEM

# US$ per million tokens (input, output), Claude API list prices, Dec 2026
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-haiku-5-5": (0.10, 0.50)}


def _log_cost(resp, args) -> None:
    u = resp.usage
    model = getattr(resp, "model", None) or args.model
    p_in, p_out = PRICES.get(model, PRICES.get(args.model, (0.0, 0.0)))
    cost = (u.input_tokens * p_in + u.output_tokens * p_out) / 1e6
    log(f"Claude usage: {u.input_tokens} input + {u.output_tokens} output tokens "
        f"({model}, effort {args.ai_effort}) ~ US${cost:.3f}")


def _ask_api(user: str, args) -> dict:
    """Claude API (billed per token to a Console organization)."""
    import anthropic

    client = anthropic.Anthropic()
    log(f"Asking Claude ({args.model}) to pick the best moments...")
    try:
        resp = client.beta.messages.create(
            model=args.model,
            max_tokens=16000,
            system=_system(args),
            messages=[{"role": "user", "content": user}],
            output_config={"effort": args.ai_effort,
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
    _log_cost(resp, args)
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


def _ask_claude_code(user: str, args, exe: str) -> dict:
    """Claude through the Claude Code CLI in print mode: runs on the user's own Claude
    login, so it only counts against the plan's 5-hour and weekly limits."""
    log(f"Asking Claude ({args.model}, effort {args.ai_effort}) via Claude Code "
        "(counts against your Claude plan limits, no API billing)...")
    # Run it as a plain standalone CLI: drop variables of any Claude session this was
    # started from (desktop app, IDE) and any API key, which would switch it to API billing.
    env = claude_code_env()
    cmd = [exe, "-p", "--output-format", "json", "--model", args.model,
           "--effort", args.ai_effort, "--tools", "", "--no-session-persistence",
           "--strict-mcp-config", "--system-prompt", _system(args),
           "--json-schema", json.dumps(SCHEMA)]
    try:
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=1200)
    except subprocess.TimeoutExpired:
        raise SystemExit("error: Claude Code took too long. Try again, or use --no-ai.")
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        tail = (r.stderr or r.stdout).strip()[-400:]
        raise SystemExit(f"error: Claude Code failed (exit {r.returncode}): {tail}")
    if d.get("is_error") or d.get("subtype") != "success":
        msg = str(d.get("result") or d.get("subtype") or "unknown error")
        # login problems first: "this login reached its time limit" is not a plan limit
        if re.search(r"log ?in|authenticat|credential|expired|sign in", msg, re.I):
            raise SystemExit("error: the Claude login of the `claude` command has expired. "
                             "Run `claude auth login` in a terminal, sign in with your Claude "
                             f"account, then start the job again. ({msg[:160]})")
        if re.search(r"limit|quota|rate", msg, re.I):
            raise SystemExit(f"error: Claude plan limit reached ({msg[:200]}). Wait for the "
                             "limit to reset, or use the built-in scorer (--no-ai).")
        raise SystemExit(f"error: Claude Code: {msg[:300]}")
    u = d.get("usage") or {}
    tin = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) \
        + (u.get("cache_read_input_tokens") or 0)
    log(f"Claude usage: {tin} input + {u.get('output_tokens', 0)} output tokens "
        f"({args.model}, effort {args.ai_effort}) on your Claude plan "
        f"(API list price would be ~US${d.get('total_cost_usd') or 0:.2f}; not billed)")
    data = d.get("structured_output")
    if data is None:
        data = json.loads(d.get("result") or "{}")
    return data


def _ask_claude(user: str, args) -> dict:
    # The API is billed per token: only when explicitly asked for (--ai-backend api).
    # Everything else runs on the Claude subscription through Claude Code.
    if args.ai_backend == "api":
        return _ask_api(user, args)
    return _ask_claude_code(user, args, claude_code_exe())


def ai_pick(sents: list[Sentence], duration: float, loud, heat, meta: dict, args,
            music=None, unsafe=None, msig=None, peaks=None, sig=None) -> list[Clip]:
    from . import signals as sg
    bad_music, bad_unsafe = _bad_lines(sents, music, unsafe, args)
    def hot(s):
        if not heat.any():
            return ""
        a, b = int(s.start), max(int(s.start) + 1, int(np.ceil(s.end)))
        v = float(heat[a:b].max())
        return f" [HOT {int(round(100 * v))}]" if v >= 0.3 else ""

    def heard(i, s):
        """Sounds Claude cannot hear, as tags: laughter, screams, gasps, crying, pauses."""
        if msig is None:
            return ""
        a, b = int(s.start), max(int(s.start) + 1, int(np.ceil(s.end)) + 1)
        tags = []
        for key, tag in (("scream", "SCREAM"), ("gasp", "GASP"), ("laugh", "LAUGH"),
                         ("cry", "CRY")):
            arr = msig.get(key)
            if arr is not None and len(arr) > a and float(arr[a:b].max()) >= 0.35:
                tags.append(tag)
        gap = s.start - (sents[i - 1].end if i else 0.0)
        if i and gap >= 2.0:
            tags.append(f"PAUSE {gap:.0f}s")
        return "".join(f" [{t}]" for t in tags)

    cutscene = getattr(args, "content", "stream") == "cutscene"
    vocals_only = cutscene or getattr(args, "allow_score", False)
    music_tag = " [SONG]" if vocals_only else " [MUSIC]"

    def tags(s):
        if sig is None:
            return ""
        return sg.line_tags(sig, int(s.start), max(int(s.start) + 1, int(np.ceil(s.end))))

    lines = [f"[{i}] {fmt_time(s.start)}-{fmt_time(s.end)}"
             + (music_tag if i in bad_music else "") + (" [UNSAFE]" if i in bad_unsafe else "")
             + hot(s) + tags(s) + heard(i, s) + f" {s.text}" for i, s in enumerate(sents)]
    signals = []
    if peaks:
        rows = []
        for p in peaks:
            span = f"{fmt_time(p['start'])}-{fmt_time(p['end'])}"
            if p["usable"]:
                rows.append(f"- {span}: strength {int(round(100 * p['lift']))}")
            else:
                rows.append(f"- {span}: UNUSABLE (music, nudity or drugs), skip it")
        signals.append(
            "YouTube 'Most replayed' peaks, strongest first (strength 100 = the most replayed "
            "part you may use; the first minute is left out because everyone starts there). "
            "Transcript lines inside a peak are marked [HOT nn] with the same strength:\n"
            + "\n".join(rows))
        seg = meta.get("replay_seg") or 0
        if seg > 45:
            signals.append(f"Note: on this video each replay bar covers {seg:.0f}s, so a peak "
                           "only says roughly where to look; comments, chat and loudness "
                           "pinpoint the moment inside it.")
    if sig is not None:
        signals += sg.describe(sig, duration)
    else:
        lz = _z(loud)
        peaks = [int(t) for t in np.argsort(-lz)[:25] if lz[t] > 1.5]
        if peaks:
            signals.append("Loudest moments (laughter/shouting/excitement): "
                           + ", ".join(fmt_time(t) for t in sorted(peaks)))
    if bad_music or bad_unsafe:
        what = ("a song with vocals (licensed music)" if vocals_only
                else "copyrighted music")
        signals.append(f"Lines marked {music_tag.strip()} contain {what}; lines marked "
                       "[UNSAFE] show nudity or drugs. A clip must NEVER include a marked "
                       "line: start and end every clip between them.")
    if vocals_only and not cutscene:
        signals.append("Music rule for this video: the game's own instrumental score is "
                       "allowed; only songs with vocals (lines marked [SONG]) are not. This "
                       "overrides the general no-music rule.")
    if meta.get("scanned"):
        signals.append("This is a long video: only its most promising parts were "
                       "transcribed, so the transcript jumps in time. Prefer clips inside "
                       "one stretch of lines; a time gap inside a clip is either silence "
                       "(fine in a cutscene) or a part that will be transcribed later.")
    if msig is not None:
        for key, label in (("laugh", "Laughter heard"), ("cry", "Crying or sighing heard"),
                           ("scream", "Screaming heard")):
            arr = msig.get(key)
            if arr is not None:
                top = [int(t) for t in np.argsort(-arr)[:25] if arr[t] >= 0.3]
                if top:
                    signals.append(f"{label}: " + ", ".join(fmt_time(t) for t in sorted(top)))
    lang_note = f"Write titles/descriptions/hashtags in: {args.out_lang}." if args.out_lang else ""
    user = f"""Video title: {meta.get('title', '')}
Channel: {meta.get('channel', '')}
Duration: {fmt_time(duration)}

Pick between 1 and {args.max_clips + 3} clips (aim for {args.min_clips + 2}-{args.max_clips + 3} \
if the video has that many strong moments), best first. Each clip must be {args.min_len:.0f}-{args.max_len:.0f} \
seconds long, ideally around {args.ideal_len:.0f} seconds. A clip runs from the start of \
start_line to the end of end_line. {lang_note}

{chr(10).join(signals)}

Transcript (one line per sentence, [index] start-end text):
{chr(10).join(lines)}"""

    data = _ask_claude(user, args)

    clips: list[Clip] = []
    for c in data["clips"]:
        i, j = c["start_line"], c["end_line"]
        if not (0 <= i <= j < len(sents)):
            continue
        clip = Clip(start=sents[i].start, end=sents[j].end, title=c["title"].strip(),
                    hook=c["hook"].strip(), reason=c["reason"].strip(),
                    score=int(c["score"]), description=c["description"].strip(),
                    hashtags=[h if h.startswith("#") else "#" + h for h in c["hashtags"]],
                    emphasis=[w.lower() for w in c["emphasis_words"]],
                    commentary=c["commentary"].strip(),
                    voiceover=c.get("voiceover", "").strip(),
                    mood=c.get("mood", ""))
        clip.named_beats = [
            {"t0": sents[b["line"]].start, "t1": sents[b["line"]].end, "kind": b["kind"],
             "text": b.get("text", "")}
            for b in c.get("beats") or [] if i <= b.get("line", -1) <= j]
        hi, hj = c["hook_start_line"], c["hook_end_line"]
        if i < hi <= hj <= j:
            hs, he = sents[hi].start, sents[hj].end
            if args.hook_min * 0.8 <= he - hs <= args.hook_max * 1.5:
                clip.hook_start, clip.hook_end = hs, he
        # crossing a part that was not transcribed: keep the clip, that part is
        # transcribed afterwards (see __main__) so its captions are complete
        clip.fill = untranscribed((sig or {}).get("covered"), clip.start, clip.end)
        if clip.duration < args.min_len * 0.6 or clip.duration > args.max_len * 1.5:
            log(f"  skipping '{clip.title}' ({clip.duration:.0f}s is outside the length range)")
            continue
        if any(not (clip.end <= o.start or clip.start >= o.end) for o in clips):
            continue
        clips.append(clip)
    return clips


# ------------------------------------------------------------------ entry

def _bad_lines(sents: list[Sentence], music, unsafe, args) -> tuple[set, set]:
    """Indices of transcript lines whose time span (gap before the line included)
    contains music or unsafe seconds."""
    bm, bu = set(), set()
    prev = 0.0
    for i, s in enumerate(sents):
        a, b = int(prev), max(int(prev) + 1, int(np.ceil(s.end)))
        if music is not None and (music[a:b] >= args.music_threshold).any():
            bm.add(i)
        if unsafe is not None and (unsafe[a:b] > 0).any():
            bu.add(i)
        prev = s.end
    return bm, bu


def _trim_clean(c: Clip, sents: list[Sentence], music, unsafe, args) -> bool:
    """Shrink the clip to its longest run of clean lines (no music, nothing unsafe).
    True if what is left is still long enough."""
    bm, bu = _bad_lines(sents, music, unsafe, args)
    idx = [i for i, s in enumerate(sents) if s.start >= c.start - 0.01 and s.end <= c.end + 0.01]
    best, run = [], []
    for i in idx:
        if i in bm or i in bu:
            run = []
        else:
            run.append(i)
            if sents[run[-1]].end - sents[run[0]].start > (
                    sents[best[-1]].end - sents[best[0]].start if best else -1):
                best = list(run)
    if not best:
        return False
    start, end = sents[best[0]].start, sents[best[-1]].end
    if end - start < args.min_len:
        return False
    c.start, c.end = start, end
    if c.has_hook_first and not (start <= c.hook_start and c.hook_end <= end
                                 and c.hook_start > start + 0.5):
        c.hook_start = c.hook_end = None      # re-picked inside the clean part later
    return True


def _ranges(idx) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for t in map(int, idx):
        if out and t == out[-1][1] + 1:
            out[-1] = (out[-1][0], t)
        else:
            out.append((t, t))
    return out


def pick_clips(source, sents: list[Sentence], args, music=None, unsafe=None,
               msig=None, sig=None) -> list[Clip]:
    loud = sig["loud"] if sig is not None else loudness_per_second(source.video, source.duration)
    n = len(loud)
    bad = np.zeros(n, bool)
    if music is not None:
        bad[:len(music)] |= np.asarray(music[:n]) >= args.music_threshold
    if unsafe is not None:
        bad[:len(unsafe)] |= np.asarray(unsafe[:n]) > 0
    heat, peaks = replay_lift(source.heatmap, source.duration, bad)
    if peaks:
        log("YouTube 'Most replayed' peaks: " + ", ".join(
            f"{fmt_time(p['start'])} ({int(round(100 * p['lift']))})" if p["usable"]
            else f"{fmt_time(p['start'])} (unusable: music/unsafe)" for p in peaks[:8]))
    elif source.heatmap:
        log("YouTube 'Most replayed' data is flat here; not used.")

    use_ai = not args.no_ai
    via_cc = args.ai_backend != "api"     # never falls back to the (billed) API by itself
    if use_ai and via_cc:
        exe = claude_code_exe()
        auth = claude_code_auth(exe) if exe else ""
        if not exe:
            log("Claude Code CLI (`claude`) not found; using the built-in scorer instead.")
            use_ai = False
        elif auth != "claude.ai":
            log(f"Claude Code is not logged in with a Claude subscription (login: "
                f"{auth or 'none'}); refusing, because that would be billed outside your plan. "
                "Using the built-in scorer instead.")
            use_ai = False
    elif use_ai:
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or _has_ant_profile()):
            log("No Claude Code and no Anthropic API credentials found; "
                "using the built-in scorer instead.")
            use_ai = False
        else:
            try:
                import anthropic  # noqa: F401
            except ImportError:
                log("anthropic package not installed; using the built-in scorer.")
                use_ai = False

    if use_ai:
        segs = [h.get("end_time", 0) - h.get("start_time", 0) for h in source.heatmap or []]
        scanned = (sig or {}).get("covered") is not None
        clips = ai_pick(sents, source.duration, loud, heat,
                        {"title": source.title, "channel": source.channel,
                         "replay_seg": float(np.median(segs)) if segs else 0,
                         "scanned": scanned}, args, music, unsafe, msig, peaks, sig)
        if music is not None or unsafe is not None:   # house rules: no music, nudity, drugs
            kept = []
            for c in clips:
                n = _music_secs(music, c.start, c.end, args.music_threshold)
                bad = _unsafe_secs(unsafe, c.start, c.end)
                if n >= args.music_seconds or bad:
                    why = f"{n}s of music" if n >= args.music_seconds else "nudity or drugs"
                    if _trim_clean(c, sents, music, unsafe, args):
                        log(f"  trimmed '{c.title}' to {c.duration:.0f}s ({why} cut out)")
                    else:
                        log(f"  dropped '{c.title}': {why} detected")
                        continue
                kept.append(c)
            clips = kept
        cmt = (sig or {}).get("components", {}).get("comments")
        if heat.any() or cmt is not None:
            # real viewers' replays and timestamp comments count alongside Claude's score
            for c in clips:
                a, b = int(c.start), max(int(c.start) + 1, int(np.ceil(c.end)))
                c.replay = float(heat[a:b].max()) if heat.any() else 0.0
                said = float(cmt[a:b].max()) if cmt is not None else 0.0
                c.score = int(round(0.7 * c.score + 30 * max(c.replay, said)))
            clips.sort(key=lambda c: -c.score)
            for pk in peaks:
                if pk["usable"] and pk["lift"] >= 0.6 and not any(
                        c.start < pk["end"] and c.end > pk["start"] for c in clips):
                    log(f"  note: replay peak {fmt_time(pk['start'])} has no clip")
        clips = clips[: args.max_clips]
        if msig is not None:                    # mood strength for the badge
            from . import mood as mood_mod
            for c in clips:
                m = mood_mod.score(msig, c.start, c.end)
                if c.mood in m["scores"]:
                    c.mood_strength = m["scores"][c.mood]
    else:
        log("Scoring moments with the built-in scorer...")
        clips = heuristic_pick(sents, source.duration, loud, heat, args, music, unsafe, msig,
                               sig)
        for c in clips:
            if heat.any():
                c.replay = float(heat[int(c.start):max(int(c.start) + 1, int(np.ceil(c.end)))].max())

    for c in clips:
        if args.hook_first and not c.has_hook_first:
            h = pick_hook(c, sents, loud, heat, args, msig)
            if h:
                c.hook_start, c.hook_end = h
        if not use_ai and c.has_hook_first:
            # the built-in scorer has no writer: title the clip with its best line
            line = " ".join(s.text for s in sents
                            if s.start >= c.hook_start - 0.01 and s.end <= c.hook_end + 0.01)
            if line:
                c.title = _title_from(line)
                c.hook = _short_hook(c.title)
        if not args.hook_first:
            c.hook_start = c.hook_end = None

    # small breathing room around speech, kept inside the video
    for c in clips:
        c.start = max(0.0, c.start - 0.15)
        c.end = min(source.duration, c.end + 0.35)
        if c.has_hook_first:
            c.hook_start = max(c.start, c.hook_start - 0.1)
            c.hook_end = min(c.end, c.hook_end + 0.3)
    return clips


def _has_ant_profile() -> bool:
    from .common import has_ant_signin
    return has_ant_signin()
