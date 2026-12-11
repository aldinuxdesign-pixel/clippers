"""What a moment *feels* like: funny, sad, awkward, confused, shocked or wholesome.

Used by the built-in picker so that only moments with a clear emotion become
clips (no paid AI needed). Signals per second:
  * audio events from the PANNs model: laughter, crying/sighs, screams, gasps
  * cue words in the transcript ("haha", "bro what", "I'm sorry", "wkwk", ...)
  * awkward silences (no speech for 1.5 s or more) and question bursts
"""
from __future__ import annotations

import re

import numpy as np

from .common import Sentence, Word

MOODS = ["funny", "sad", "awkward", "confused", "shocked", "wholesome"]
LABEL_ID = {"funny": "Lucu", "sad": "Sedih", "awkward": "Canggung", "confused": "Bingung",
            "shocked": "Kaget", "wholesome": "Wholesome"}

CUES = {
    "funny": [
        r"ha(ha)+", r"he(he)+", r"lol", r"lmao", r"i'?m dead", r"bro what", r"bruh", r"nah+",
        r"that'?s (so )?funny", r"hilarious", r"i can'?t( breathe)?", r"stop+", r"no way",
        r"what the hell", r"crying", r"💀", r"wk(wk)+", r"awokawok", r"ngakak", r"lucu",
        r"kocak", r"anjir", r"anjay", r"gokil",
    ],
    "sad": [
        r"sad", r"cry(ing)?", r"tears?", r"miss (you|him|her|them)", r"i'?m sorry", r"sorry",
        r"rip", r"passed away", r"died", r"death", r"hurt(s)?", r"heartbroken", r"lonely",
        r"depress\w*", r"goodbye",
        r"sedih", r"nangis", r"kangen", r"maaf", r"meninggal", r"sakit hati", r"kecewa",
    ],
    "awkward": [
        r"awkward", r"um+", r"uh+", r"uhh+", r"cringe", r"embarrass\w*", r"what are you doing",
        r"why would you", r"bro\.{2,}", r"okay\.{2,}", r"anyway", r"moving on", r"that'?s weird",
        r"weird", r"canggung", r"malu", r"aneh", r"garing", r"krik",
    ],
    "confused": [            # explicit confusion only; plain questions are counted apart
        r"huh\??", r"wait,? what\??", r"what\?+", r"what do you mean", r"what is (this|that|going on)",
        r"i don'?t (get it|understand)", r"confus\w*", r"how\?+", r"why\?+", r"i'?m lost",
        r"bingung", r"hah\?+", r"maksudnya", r"gimana sih", r"kok bisa", r"loh",
    ],
    "shocked": [
        r"oh my god", r"omg", r"oh my", r"what the", r"no way", r"holy", r"yo+",
        r"are you serious", r"insane", r"crazy", r"astaga", r"gila", r"serius",
        r"kaget", r"ya allah",
    ],
    "wholesome": [           # kindness, gratitude, pride, a sweet moment
        r"i love (you|y'?all|chat|this)", r"love you( guys| chat| bro)?", r"thank you",
        r"thanks? (so much|a lot|guys|chat|bro)", r"appreciate (it|you|y'?all)",
        r"(so |i'?m )?proud of (you|him|her|them|myself)", r"bless(ed|ings?)?", r"aw+",
        r"so (sweet|cute|nice|kind)", r"that'?s (so )?(sweet|wholesome|beautiful)", r"hug",
        r"wholesome", r"grateful", r"you deserve( it)?", r"my (mom|mother|dad|brother|sister)",
        r"family", r"terima ?kasih", r"makasih", r"sayang", r"bangga", r"peluk", r"terharu",
        r"alhamdulillah", r"baik banget", r"lucu banget",
    ],
}
_CUE_RE = {m: re.compile(r"(?<![\w'])(?:" + "|".join(p) + r")(?![\w'])", re.I)
           for m, p in CUES.items()}


def text_cues(text: str) -> dict:
    return {m: len(r.findall(text)) for m, r in _CUE_RE.items()}


def signals(sents: list[Sentence], words: list[Word], events: dict | None,
            duration: float) -> dict:
    """Per-second arrays used to score any time window."""
    n = int(np.ceil(duration)) + 1
    sig = {f"txt_{m}": np.zeros(n, np.float32) for m in MOODS}
    for s in sents:
        t = min(n - 1, int(s.start))
        for m, c in text_cues(s.text).items():
            sig[f"txt_{m}"][t] += c
    sig["question"] = np.zeros(n, np.float32)
    for s in sents:
        if s.text.rstrip().endswith("?"):
            sig["question"][min(n - 1, int(s.start))] += 1
    speech = np.zeros(n, np.float32)
    for w in words:
        speech[int(w.start):min(n, int(np.ceil(w.end)))] = 1.0
    sig["silence"] = 1.0 - speech
    for k in ("laugh", "cry", "scream", "gasp"):
        sig[k] = (events or {}).get(k, np.zeros(n, np.float32))[:n]
        if len(sig[k]) < n:
            sig[k] = np.pad(sig[k], (0, n - len(sig[k])))
    return sig


def _top(arr: np.ndarray, k: int = 3) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.sort(arr)[-k:].mean())


def _sat(x: float, full: float) -> float:
    return float(min(1.0, x / full))


def _long_pauses(silence: np.ndarray) -> int:
    """Seconds of silence inside runs of 2 s or more (awkward pauses)."""
    run, total = 0, 0
    for v in silence:
        if v > 0.5:
            run += 1
        else:
            if run >= 2:
                total += run
            run = 0
    return total + (run if run >= 2 else 0)


def score(sig: dict, start: float, end: float) -> dict:
    """{mood: 0-1} for [start, end] plus the best mood and why."""
    a, b = int(start), max(int(start) + 1, int(np.ceil(end)))
    t = {m: float(sig[f"txt_{m}"][a:b].sum()) for m in MOODS}
    laugh, cry = _top(sig["laugh"][a:b]), _top(sig["cry"][a:b])
    shock = _top(np.maximum(sig["scream"][a:b], sig["gasp"][a:b]))
    pauses = _long_pauses(sig["silence"][a:b])
    q = float(sig["question"][a:b].sum())
    # sounds alone are not enough (game audio groans, gameplay is often silent): sad and
    # awkward need the streamer's own words too
    sc = {
        "funny": 0.6 * _sat(max(0.0, laugh - 0.06), 0.22) + 0.4 * _sat(t["funny"], 3),
        "sad": (0.5 * _sat(max(0.0, cry - 0.05), 0.3) + 0.5 * _sat(t["sad"], 2))
               * (1.0 if t["sad"] else 0.6),
        "awkward": (0.4 * _sat(pauses, 6) + 0.6 * _sat(t["awkward"], 3))
                   * (1.0 if t["awkward"] else 0.6),
        "confused": 0.7 * _sat(t["confused"], 4) + 0.3 * _sat(q, 8),
        "shocked": 0.55 * _sat(max(0.0, shock - 0.1), 0.45) + 0.45 * _sat(t["shocked"], 4),
        # needs the words: a sweet moment is said, not heard
        "wholesome": (0.8 * _sat(t["wholesome"], 3) + 0.2 * _sat(max(0.0, laugh - 0.06), 0.3))
                     * (1.0 if t["wholesome"] else 0.0),
    }
    best = max(sc, key=sc.get)
    why = {
        "funny": f"tawa terdengar (puncak {laugh:.0%}), {t['funny']:.0f} kata/ekspresi lucu",
        "sad": f"suara sedih/isak (puncak {cry:.0%}), {t['sad']:.0f} kata sedih",
        "awkward": f"{pauses} dtk jeda canggung, {t['awkward']:.0f} kata canggung",
        "confused": f"{t['confused']:.0f} ungkapan bingung, {q:.0f} pertanyaan",
        "shocked": f"teriakan/kaget (puncak {shock:.0%}), {t['shocked']:.0f} kata kaget",
        "wholesome": f"{t['wholesome']:.0f} ungkapan hangat (terima kasih, bangga, sayang)",
    }[best]
    return {"scores": {k: round(v, 3) for k, v in sc.items()}, "mood": best,
            "strength": round(sc[best], 3), "why": why}


def hook_bonus(sig: dict, mood: str, a: float, b: float) -> float:
    """How strongly [a, b] carries the clip's mood (for choosing the hook)."""
    sa, sb = int(a), max(int(a) + 1, int(np.ceil(b)))
    if mood == "funny":
        return 2.0 * _top(sig["laugh"][sa:sb], 2)
    if mood == "sad":
        return 2.0 * _top(sig["cry"][sa:sb], 2)
    if mood == "shocked":
        return 2.0 * _top(np.maximum(sig["scream"][sa:sb], sig["gasp"][sa:sb]), 2)
    return 0.3 * float(sig[f"txt_{mood}"][sa:sb].sum())
