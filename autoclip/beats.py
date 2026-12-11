"""Reaction beats: the seconds inside a clip where the streamer reacts, and the edit
that marks each one.

Where beats come from:
  * Claude names the transcript line and the kind (shocked, overreact, laugh, ...)
    and may write the meme caption ("*visible confusion*"),
  * the audio tells *when* exactly: screams, gasps, laughter and crying per second
    (PANNs) and loudness. Claude cannot hear, so its beats are moved onto the real
    reaction, and an "overreact" without a scream or a loud burst becomes "shocked",
  * without Claude the same audio signals and the mood cue words find them.

Edit per kind (tuned from what clip channels do; numbers are px of 1080x1920 / seconds):
  shocked    snap zoom 118% for 0.8 s, 10 px shake, white flash, boom, "*shocked*"
  overreact  cut to the full-screen facecam (or a 125% snap without a cam) for the
             scream, 24 px shake, flash, boom, "*SHOCKED*"
  hype       a win or celebration ("LET'S GO"): like overreact when they scream,
             plus punchier colour, "*LET'S GOOO*"
  laugh      eased 110% punch on the punchline, "*laughing*"
  confused   eased 110% zoom, boing, "*confused*"
  awkward    slow zoom to 115% over 2 s, crickets, "*awkward silence*"
  sad        black and white + vignette, slow 108% push, "*sad*"
  wholesome  warm colour + soft vignette, slow 106% push, chime, "*wholesome*"
At most one heavy effect (snap, shake, flash, face cut) per 5 s and 4 beats a clip.
"""
from __future__ import annotations

import re

import numpy as np

from .common import Clip, Sentence

KINDS = ["shocked", "overreact", "hype", "laugh", "sad", "awkward", "confused", "wholesome"]
HEAVY = {"shocked", "overreact", "hype"}
LOUD_KINDS = {"overreact", "hype"}          # a face cut needs a real scream or burst
HYPE_RE = re.compile(r"(?<![\w'])(let'?s go+|ye+s+|we did it|come on|goat|clutch|ay+e*|"
                     r"woo+|sheesh|gg|w+|ayo+|gas+|lesgo+|mantap|gas ?keun)(?![\w'])", re.I)
TEXT = {"shocked": "*shocked*", "overreact": "*SHOCKED*", "laugh": "*laughing*",
        "sad": "*sad*", "awkward": "*awkward*", "confused": "*confused*",
        "wholesome": "*wholesome*", "hype": "*LET'S GOOO*"}
# variations for the built-in path (Claude writes its own), so captions don't repeat
VARIANTS = {
    "shocked": ["*shocked*", "*jaw drops*", "*plot twist*", "*wait what*", "*mind blown*"],
    "overreact": ["*SHOCKED*", "*SCREAMING*", "*LOSES IT*", "*NOT READY*"],
    "hype": ["*LET'S GOOO*", "*W*", "*HYPED*", "*CELEBRATES*"],
    "laugh": ["*laughing*", "*dies laughing*", "*can't breathe*", "*wheezing*"],
    "confused": ["*confused*", "*visible confusion*", "*huh?*", "*processing...*"],
    "awkward": ["*awkward*", "*awkward silence*", "*cringe*", "*uhh*"],
    "sad": ["*sad*", "*emotional*", "*heartbroken*", "*pain*"],
    "wholesome": ["*wholesome*", "*so sweet*", "*pure joy*", "*heartwarming*"],
}
MOOD_KIND = {"funny": "laugh", "shocked": "shocked", "sad": "sad", "awkward": "awkward",
             "confused": "confused", "wholesome": "wholesome"}
# how long the look of a beat lasts (grades for sad/wholesome run longer)
SPAN = {"shocked": 1.0, "overreact": 2.5, "laugh": 1.6, "confused": 1.6, "awkward": 2.4,
        "sad": 6.0, "wholesome": 6.0, "hype": 2.5}


def _arr(msig: dict | None, key: str, n: int) -> np.ndarray:
    if msig is None or key not in msig:
        return np.zeros(n, np.float32)
    a = np.asarray(msig[key], np.float32)
    return np.pad(a, (0, max(0, n - len(a))))[:n]


def _loudz(loud: np.ndarray | None, start: float, end: float, n: int) -> np.ndarray:
    """Loudness as a z-score against the clip itself (the streamer's own baseline)."""
    z = np.zeros(n, np.float32)
    if loud is None or len(loud) < 2:
        return z
    a, b = int(start), min(len(loud), int(np.ceil(end)))
    seg = loud[a:b]
    if len(seg) < 3:
        return z
    med, sd = float(np.median(seg)), float(seg.std()) + 1e-6
    z[a:b] = (seg - med) / sd
    return z


def _evidence(kind: str, s: int, sig: dict) -> float:
    if kind in HEAVY:
        return max(sig["scream"][s], sig["gasp"][s]) + 0.12 * max(0.0, sig["z"][s])
    if kind == "laugh":
        return sig["laugh"][s] + 0.05 * max(0.0, sig["z"][s])
    if kind == "sad":
        return sig["cry"][s]
    return 0.0


def _snap_word(t: float, sents: list[Sentence], lo: float, hi: float) -> float:
    """Move t onto the start of the nearest spoken word (beats land on syllables)."""
    best, d = t, 0.7
    for s in sents:
        if s.end < lo - 1 or s.start > hi + 1:
            continue
        for w in s.words:
            if lo <= w.start <= hi and abs(w.start - t) < d:
                best, d = w.start, abs(w.start - t)
    return best


def _refine(kind: str, t0: float, t1: float, clip: Clip, sig: dict, sents) -> dict | None:
    """Put a beat named for [t0, t1] onto the real reaction second."""
    lo, hi = max(clip.start + 0.8, t0 - 0.6), min(clip.end - 0.8, t1 + 1.2)
    if hi <= lo:
        return None
    secs = list(range(int(lo), int(np.ceil(hi))))
    ev = [_evidence(kind, s, sig) for s in secs]
    t = t0
    if secs and max(ev) > 0.08:
        k = int(np.argmax(ev))
        peak = ev[k]
        # the reaction starts where the evidence first reaches 60% of its peak
        while k > 0 and ev[k - 1] >= 0.6 * peak and secs[k] - secs[k - 1] == 1:
            k -= 1
        t = float(secs[k])
    t = min(max(_snap_word(t, sents, lo, hi), lo), hi)
    end = t + SPAN[kind]
    face = False
    if kind in LOUD_KINDS:
        s = int(t)
        run_hi = s
        while run_hi + 1 < len(sig["scream"]) and (sig["scream"][run_hi + 1] >= 0.3
                                                   or sig["z"][run_hi + 1] >= 1.5):
            run_hi += 1
        loud_enough = max(sig["scream"][s:run_hi + 1].max(initial=0),
                          sig["gasp"][s:run_hi + 1].max(initial=0)) >= 0.25 \
            or sig["z"][s:run_hi + 1].max(initial=0) >= 1.5
        if loud_enough:
            face = True
            end = t + float(np.clip(run_hi + 1 - t, 1.6, 4.0))
        elif kind == "overreact":
            kind, end = "shocked", t + SPAN["shocked"]
    return {"t": round(t, 2), "end": round(min(end, clip.end), 2), "kind": kind, "face": face}


def _auto(clip: Clip, sents: list[Sentence], sig: dict) -> list[dict]:
    """Beats from the audio and the words alone (no Claude)."""
    out = []
    a, b = int(clip.start + 1), int(clip.end - 1)
    s = a
    while s < b:
        sc = sig["scream"][s]
        if sc >= 0.45:
            run = s
            while run + 1 < b and sig["scream"][run + 1] >= 0.35:
                run += 1
            peak = float(sig["scream"][s:run + 1].max())
            if run - s >= 1 and (peak >= 0.5 or sig["z"][s:run + 1].max(initial=0) >= 1.0):
                said = " ".join(st.text for st in sents if st.end > s - 1 and st.start < run + 2)
                out.append(("hype" if HYPE_RE.search(said) else "overreact", s, run + 1,
                            2.0 + sc))
            else:
                out.append(("shocked", s, s + 1, 1.5 + sc))
            s = run + 1
            continue
        if sig["gasp"][s] >= 0.4:
            out.append(("shocked", s, s + 1, 1.2 + sig["gasp"][s]))
        elif sig["laugh"][s] >= 0.45:
            out.append(("laugh", s, s + 1, 1.0 + sig["laugh"][s]))
        elif sig["cry"][s] >= 0.4:
            out.append(("sad", s, s + 1, 1.0 + sig["cry"][s]))
        s += 1
    # words and silences only mark the clip's own mood (a cutscene pause in a shocked
    # clip is not an awkward moment)
    own = MOOD_KIND.get(clip.mood, "")
    from .mood import text_cues
    for st in sents:
        if st.start < clip.start + 1 or st.end > clip.end - 0.5:
            continue
        cues = text_cues(st.text)
        for kind, mood in (("confused", "confused"), ("awkward", "awkward"),
                           ("wholesome", "wholesome"), ("sad", "sad")):
            if kind == own and cues.get(mood):
                out.append((kind, st.start, st.end, 0.8 + 0.1 * cues[mood]))
    # awkward silence: 2 s or more without speech after someone talked
    sil = sig["silence"]
    run = 0
    for s in range(a, b if own == "awkward" else a):
        run = run + 1 if sil[s] > 0.5 else 0
        if run == 2:
            out.append(("awkward", s - 1, s + 1, 0.9))
    return [{"kind": k, "t0": float(x), "t1": float(y), "w": w} for k, x, y, w in out]


def clean_text(text: str, kind: str) -> str:
    from .safety import censor_text
    t = re.sub(r"[^\w\s'!?.-]", "", text or "").strip()
    t = " ".join(t.split()[:4])[:26]
    if not t:
        return TEXT[kind]
    t = t.upper() if kind in LOUD_KINDS else t.lower()
    return censor_text(f"*{t}*")


def plan(clip: Clip, sents: list[Sentence], msig: dict | None, loud: np.ndarray | None,
         named: list[dict] | None = None, max_beats: int = 4) -> list[dict]:
    """The beats of one clip, in time order: [{"t", "end", "kind", "text"}] (video time)."""
    n = int(np.ceil(max(clip.end, 1))) + 2
    sig = {k: _arr(msig, k, n) for k in ("scream", "gasp", "laugh", "cry", "silence")}
    sig["z"] = _loudz(loud, clip.start, clip.end, n)
    cands = []
    for b in named or []:                       # Claude's beats come first
        if b.get("kind") in KINDS:
            r = _refine(b["kind"], b["t0"], b["t1"], clip, sig, sents)
            if r:
                r["text"] = clean_text(b.get("text", ""), r["kind"])
                cands.append((3.0, r))
    for b in _auto(clip, sents, sig):
        r = _refine(b["kind"], b["t0"], b["t1"], clip, sig, sents)
        if r:
            r["text"], r["auto"] = TEXT[r["kind"]], True
            cands.append((b["w"], r))
    if not cands and clip.mood in MOOD_KIND:     # every clip gets at least its mood beat
        kind = MOOD_KIND[clip.mood]
        mid = clip.start + min(clip.duration * 0.4, 8.0)
        r = _refine(kind, mid, min(clip.end - 1, mid + clip.duration * 0.4), clip, sig, sents)
        if r:
            r["text"], r["auto"] = TEXT[r["kind"]], True
            cands.append((0.5, r))
    chosen: list[dict] = []
    for w, r in sorted(cands, key=lambda x: -x[0]):
        if len(chosen) >= max_beats:
            break
        gap_ok = all(abs(r["t"] - c["t"]) >= (5.0 if (r["kind"] in HEAVY and c["kind"] in HEAVY)
                                                 else 3.0) for c in chosen)
        if gap_ok:
            chosen.append(r)
    # a sad or wholesome grade does not overlap the next beat
    chosen.sort(key=lambda r: r["t"])
    used = set()
    for k, r in enumerate(chosen):
        if r.get("auto"):
            opts = VARIANTS[r["kind"]]
            first = (int(clip.start) + k) % len(opts)
            pick = next((opts[(first + i) % len(opts)] for i in range(len(opts))
                         if opts[(first + i) % len(opts)] not in used), opts[first])
            r["text"] = pick
        used.add(r["text"])
        r.pop("auto", None)
    for i, r in enumerate(chosen[:-1]):
        r["end"] = round(min(r["end"], chosen[i + 1]["t"] - 0.1), 2)
    return chosen
