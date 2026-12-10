"""Content safety: swear words (beeped + starred), drug talk, and on-screen nudity /
drug scenes, so clips stay advertiser-friendly.

Visual checks run locally:
  * NudeNet 3.4 (MIT): detects exposed body parts, one frame per second.
  * OpenCLIP ViT-B-32 laion2B (MIT): zero-shot check for drug scenes
    (joints, bongs, pills, syringes, powder lines).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .common import Word, log

# ------------------------------------------------------------------ swearing

_SWEAR = [
    # English
    r"(mother)?f+u+c+k+\w*", r"fuk+\w*", r"fck\w*", r"f+u+k+i+n+g?", r"wtf", r"stfu",
    r"(bull)?shit\w*", r"sh\*t", r"bitch\w*", r"(dumb|jack|smart)?ass(hole)?s?", r"arse(hole)?s?",
    r"dick(head)?s?", r"cock(sucker)?s?", r"pussy|pussies", r"cunts?", r"bastards?",
    r"goddamn\w*", r"n+i+g+g+(a|er|ah|uh)s?z?", r"whores?", r"sluts?", r"twats?", r"wankers?",
    r"retard(ed)?s?", r"fag(got)?s?",
    # Indonesian / Malay / Javanese
    r"anjing|anjeng|njing", r"bangsat", r"kontol", r"memek", r"ngentot|entot\w*", r"jancu?o?k|cok",
    r"bajingan", r"asu", r"pante?k", r"peler", r"tai|tahi", r"puki|pukimak", r"lancau",
]
_SWEAR_RE = re.compile(r"^(?:" + "|".join(_SWEAR) + r")$", re.I)
_LETTERS = re.compile(r"[^\W\d_]+", re.U)


def _core(token: str) -> str:
    return "".join(_LETTERS.findall(token)).lower()


def is_swear(token: str) -> bool:
    c = _core(token)
    return bool(c) and bool(_SWEAR_RE.match(c))


def star(token: str) -> str:
    """'fucking,' -> 'f******,' (first letter kept, other letters starred)."""
    seen = False
    out = []
    for ch in token:
        if ch.isalpha():
            out.append(ch if not seen else "*")
            seen = True
        else:
            out.append(ch)
    return "".join(out)


def censor_text(text: str) -> str:
    return re.sub(r"\S+", lambda m: star(m.group(0)) if is_swear(m.group(0)) else m.group(0),
                  text or "")


def strip_swears(text: str) -> str:
    """For spoken narration: drop swear words instead of starring them."""
    return re.sub(r"\s{2,}", " ", re.sub(r"\S+", lambda m: "" if is_swear(m.group(0))
                                         else m.group(0), text or "")).strip()


def censor_words(words: list[Word]) -> list[Word]:
    return [Word(w.start, w.end, star(w.text)) if is_swear(w.text) else w for w in words]


def bleep_intervals(words: list[Word], pad: float = 0.04) -> list[tuple[float, float]]:
    """Time ranges to beep, merged, from words already placed on a local timeline."""
    out: list[list[float]] = []
    for w in words:
        if not is_swear(w.text):
            continue
        a, b = max(0.0, w.start - pad), w.end + pad
        if out and a <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


# ------------------------------------------------------------------ drug talk

# Only words that almost always mean drugs ("dope", "coke", "crack", "lean" have other
# everyday meanings on stream, so they are left out).
_DRUGS = re.compile(
    r"\b(weed|marijuana|cannabis|blunts?|bongs?|kush|thc|cocaine|meth|heroin|fentanyl|xanax|"
    r"percocets?|mdma|ecstasy|lsd|shrooms|ketamine|stoned|"
    r"(smok\w*|roll\w*|hit\w*) (a |some |the )?(weed|joint|blunt|bong)|getting high|pop(ping)? (a )?perc|"
    r"narkoba|ganja|sabu|ekstasi|putaw|nyabu|pil koplo)\b", re.I)


def drug_talk_per_second(words: list[Word], duration: float) -> np.ndarray:
    """1.0 for every second where drug talk is heard (+-1 s)."""
    out = np.zeros(int(np.ceil(duration)) + 1, dtype=np.float32)
    clean = [re.sub(r"[^\w\s-]", "", w.text.lower()).strip() for w in words]
    for i, w in enumerate(words):
        window = " ".join(clean[i:i + 4])
        m = _DRUGS.match(window)
        if m:
            out[max(0, int(w.start) - 1): int(w.end) + 2] = 1.0
    return out


# ------------------------------------------------------------------ visual checks

NUDE_CLASSES = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
                "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}
# Zero-shot drug check. The long "safe" list matters: with only a few alternatives CLIP
# calls bushes "cannabis" and a face "smoking". Tested on a 35-min GTA stream: the worst
# false alarm dropped from 0.98 to 0.25.
DRUG_PROMPTS = ["a photo of a person smoking a marijuana joint",
                "a photo of a person smoking from a bong", "a close-up photo of marijuana buds",
                "a photo of lines of cocaine on a table",
                "a photo of a syringe injecting drugs into an arm", "a photo of a pile of drug pills",
                "a photo of someone snorting white powder", "a photo of bags of drugs on a table"]
SAFE_PROMPTS = ["a video game screenshot", "a screenshot of a livestream with a facecam",
                "a close-up of a face", "a woman's face in dim light", "a man talking",
                "people talking in a car at night", "a dark room", "green bushes and trees",
                "a forest and plants", "a tropical jungle", "the ocean seen from above",
                "a person swimming", "a boat on the water", "a car on a road", "a city street",
                "a beach", "a prison hallway", "people in orange jumpsuits", "a police car",
                "a person holding a phone", "hands holding an object", "a room with furniture",
                "a gun", "money", "a person smoking a cigarette", "food on a table",
                "a menu screen", "a crowd", "a building", "a sunset", "a map"]
CLIP_ARCH, CLIP_WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"


def problem() -> str | None:
    try:
        import nudenet  # noqa: F401
        import open_clip  # noqa: F401
    except ImportError:
        return "safety models not installed (pip install -r requirements-safety.txt)"
    return None


def _frames(video: Path, width: int = 1280):
    """Yields (second, HxWx3 uint8 RGB) at one frame per second."""
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=width,height", "-of", "csv=p=0",
                                     str(video)], text=True).strip().split(",")
    sw, sh = int(probe[0]), int(probe[1])
    w = min(width, sw // 2 * 2)
    h = int(round(sh * w / sw / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps=1,scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    t = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield t, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            t += 1
    finally:
        p.stdout.close()
        p.wait()


def _tiles(frame: np.ndarray) -> list[np.ndarray]:
    """Square crops (left, middle, right) of a wide frame. NudeNet shrinks its input to
    320 px; on a whole 16:9 frame people get too small and scores drop (0.29 vs 0.64)."""
    h, w, _ = frame.shape
    if w <= h * 1.2:
        return [frame]
    return [frame[:, x:x + h] for x in (0, (w - h) // 2, w - h)]


def _clip_model():
    import open_clip

    from .transcribe import models_dir
    model, _, prep = open_clip.create_model_and_transforms(
        CLIP_ARCH, pretrained=CLIP_WEIGHTS, cache_dir=str(models_dir() / "openclip"))
    return model.eval(), prep, open_clip.get_tokenizer(CLIP_ARCH)


def drug_scores(emb: np.ndarray, model=None, tok=None) -> np.ndarray:
    """Per-frame drug probability from stored CLIP image embeddings; a hit must also be
    seen in a neighbouring second (real drug scenes last; single-frame hits are noise)."""
    import torch
    if model is None:
        model, _, tok = _clip_model()
    with torch.no_grad():
        tf = model.encode_text(tok(DRUG_PROMPTS + SAFE_PROMPTS)).float()
        tf = tf / tf.norm(dim=-1, keepdim=True)
        p = (100.0 * torch.from_numpy(emb.astype(np.float32)) @ tf.T).softmax(dim=-1).numpy()
    raw = p[:, :len(DRUG_PROMPTS)].sum(axis=1)
    prev = np.concatenate([[0.0], raw[:-1]])
    nxt = np.concatenate([raw[1:], [0.0]])
    return np.minimum(raw, np.maximum(prev, nxt)).astype(np.float32)


def visual_per_second(video: Path, duration: float, workdir: Path) -> dict | None:
    """{'nudity': per-second score 0-1, 'drugs': per-second score 0-1}. NudeNet scores and
    CLIP image embeddings are cached, so the drug prompts can change without a rescan."""
    nude_cache = workdir / "safety_nudity_tiles.json"
    emb_cache = workdir / f"clip_{CLIP_ARCH}_{CLIP_WEIGHTS}.npy"
    if nude_cache.exists() and emb_cache.exists():
        if problem():
            return None
        nude = np.array(json.loads(nude_cache.read_text(encoding="utf-8")), np.float32)
        return {"nudity": nude, "drugs": drug_scores(np.load(emb_cache))}
    if problem():
        return None
    import torch
    from nudenet import NudeDetector
    from PIL import Image

    log("Checking for nudity and drug scenes (one frame per second, slow the first time)...")
    det = NudeDetector()
    model, prep, tok = _clip_model()
    n = int(np.ceil(duration)) + 1
    nude = np.zeros(n, np.float32)
    embs = np.zeros((n, model.visual.output_dim), np.float16)
    batch: list = []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            x = torch.stack([prep(Image.fromarray(f)) for _, f in batch])
            e = model.encode_image(x)
            e = (e / e.norm(dim=-1, keepdim=True)).numpy()
        for (t, _), v in zip(batch, e):
            embs[t] = v
        batch.clear()

    for t, frame in _frames(video):
        if t >= n:
            break
        best = 0.0
        for tile in _tiles(frame):
            dets = det.detect(np.ascontiguousarray(tile[:, :, ::-1]))   # NudeNet wants BGR
            best = max([best] + [d["score"] for d in dets if d["class"] in NUDE_CLASSES])
        nude[t] = best
        batch.append((t, frame))
        if len(batch) >= 32:
            flush()
        if t and t % 300 == 0:
            log(f"  ...{t * 100 // max(1, int(duration))}%")
    flush()
    np.save(emb_cache, embs)
    nude_cache.write_text(json.dumps([round(float(x), 3) for x in nude]), encoding="utf-8")
    return {"nudity": nude, "drugs": drug_scores(embs.astype(np.float32), model, tok)}


def flags_in(signals: dict, start: float, end: float, args) -> dict:
    """What a time range contains: seconds of nudity, drug scenes, drug talk."""
    a, b = int(start), int(np.ceil(end))
    out = {}
    for key, thr in (("nudity", args.nudity_threshold), ("drugs", args.drug_threshold),
                     ("drug_talk", 0.5)):
        arr = signals.get(key)
        if arr is None:
            continue
        out[key] = int((arr[a:b] >= thr).sum())
    return out


def is_unsafe(signals: dict, start: float, end: float, args) -> str:
    f = flags_in(signals, start, end, args)
    why = [k for k, v in f.items() if v > 0]
    return ", ".join({"nudity": "nudity", "drugs": "drug scene", "drug_talk": "drug talk"}[k]
                     for k in why)
