"""Hook commentary: one short narrator line per clip, voiced locally with Kokoro.

The line plays over the few seconds just before the hook moment (original audio
ducked under it), so the hook itself is heard in full. Kokoro-82M is an
Apache-2.0 open-weight TTS model; it runs on the CPU and costs nothing per use.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from .common import log

SR = 24000
# Kokoro's language codes. There is no Indonesian/Malay voice.
KOKORO_LANG = {"en": "a", "es": "e", "fr": "f", "hi": "h", "it": "i", "pt": "p"}
VOICES = {
    "am_fenrir": "Fenrir (pria, US, paling ekspresif)", "am_puck": "Puck (pria, US, cepat)",
    "am_michael": "Michael (pria, US, tenang)", "af_heart": "Heart (wanita, US)",
    "af_bella": "Bella (wanita, US)", "bm_george": "George (pria, UK)",
    "bf_emma": "Emma (wanita, UK)",
}
# am_fenrir had the widest pitch range of all voices on upbeat lines (4.1 semitones vs ~3)
DEFAULT_VOICE = "am_fenrir"

# Upbeat teasers per mood: the clipper's own reaction, never the payoff. {n} = creator.
# Exclamation marks make Kokoro read them with more energy.
TEMPLATES = {
    "funny": [
        "Okay, this is hilarious. Wait for it!",
        "{n} had the whole chat dying with this one!",
        "I cannot stop laughing at what {n} does here!",
        "This might be the funniest moment of the whole stream!",
        "Watch till the end, {n} is way too funny here!",
    ],
    "sad": [
        "This one actually hit different. Watch till the end.",
        "Not gonna lie, this moment from {n} got me.",
        "{n} got real for a second here.",
        "You can tell {n} meant every word of this.",
    ],
    "awkward": [
        "Oh no, this got awkward real fast!",
        "The silence after this is unreal!",
        "{n} did not know what to say here!",
        "Somebody please save {n} from this moment!",
    ],
    "confused": [
        "Wait, what is even happening right now?",
        "{n} was so confused, and honestly, same!",
        "Nobody in chat understood this one!",
        "Can someone explain what {n} just saw?",
    ],
    "shocked": [
        "{n} was not ready for what happens next!",
        "Wait for it, {n}'s reaction is insane!",
        "Nobody expected this, not even {n}!",
        "Turn your sound up for this one!",
    ],
    "wholesome": [
        "This is the sweetest side of {n} you'll ever see!",
        "Okay, this moment from {n} is pure wholesome!",
        "{n} just made everybody's day with this!",
        "Faith in humanity restored, watch this!",
    ],
}
TEMPLATES["any"] = [t for k in ("shocked", "funny", "confused") for t in TEMPLATES[k]]
TEMPLATES_EN = TEMPLATES["any"]
WORDS_MAX = 16
STREAM_WORDS_MAX = 28        # a credit plus a real comment


def lang_ok(lang: str) -> bool:
    return (lang or "en").split("-")[0] in KOKORO_LANG


def clean(text: str, words_max: int = WORDS_MAX) -> str:
    """One spoken line: no emoji/hashtags/links, at most `words_max` words."""
    t = re.sub(r"https?://\S+|[#@]\w+", "", text or "")
    t = re.sub(r"[^\w\s.,!?'’\-:;]", "", t)
    words = t.split()
    if len(words) > words_max:
        words = words[:words_max]
        words[-1] = words[-1].rstrip(",;:") + "."
    return " ".join(words).strip()


def credit_line(line: str, name: str, what: str) -> str:
    """Make sure the narration names its source first ("From IShowSpeed's stream:"),
    so the intro is commentary that credits the creator, not an anonymous repost."""
    line = (line or "").strip()
    low = name.lower().replace(" ", "")
    head = [w.strip(".,!?:;'’s").lower() for w in line.split()[:8]]
    if any(len(w) >= 4 and (w in low or low in w) for w in head) and \
            any(w in ("from", "stream", "video", "vod", "live") for w in head):
        return line                                # credits the source already
    if not line:
        return f"From {name}'s {what}."
    first = line.split()[0].strip(".,!?:;").lower()
    if first in _COMMON_STARTS:                    # a sentence start, not a name
        line = line[:1].lower() + line[1:]
    return f"From {name}'s {what}: {line}"


_COMMON_STARTS = {"this", "the", "that", "wait", "okay", "ok", "watch", "nobody", "not",
                  "you", "he", "she", "they", "what", "when", "so", "and", "but", "honestly",
                  "somebody", "can", "turn", "oh", "faith", "it", "there", "here", "chat",
                  "everyone", "no", "yes", "now", "just", "imagine", "look", "listen"}


def write_scripts(clips, creator: str, lang: str, content: str = "stream",
                  what: str = "stream") -> None:
    """Give each clip without a line (Claude writes its own) an upbeat teaser that fits
    its mood, never the same line twice in one video. On a stream every line opens by
    naming the creator, so the intro credits the source."""
    if (lang or "en").split("-")[0] != "en":
        return                                     # only English templates exist
    name = (creator or "").lstrip("@").strip() or "the streamer"
    if content == "stream":
        for c in clips:
            if c.voiceover:
                c.voiceover = credit_line(c.voiceover, name, what)
    used: set[str] = set()
    for c in clips:
        if c.voiceover:
            continue
        pool = TEMPLATES.get(c.mood or "any") or TEMPLATES["any"]
        free = [t for t in pool if t not in used] or [t for t in TEMPLATES["any"] if t not in used]
        free = free or pool
        h = int(hashlib.md5(f"{c.start:.1f}{c.title}".encode()).hexdigest(), 16)
        t = free[h % len(free)]
        used.add(t)
        line = t.format(n=name)
        line = line[0].upper() + line[1:]
        c.voiceover = credit_line(line, name, what) if content == "stream" else line


# ------------------------------------------------------------------ Kokoro

# Kokoro-82M as ONNX (kokoro-onnx): the same Apache-2.0 model, run with onnxruntime,
# so it needs no torch (the torch build Kokoro wants does not run on Intel Macs).
ONNX_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
ONNX_FILES = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
# kokoro-onnx language codes; British voices (b*_) read with the British accent
ONNX_LANG = {"en": "en-us", "es": "es", "fr": "fr-fr", "hi": "hi", "it": "it", "pt": "pt-br"}

_engine: dict = {}


def problem() -> str | None:
    try:
        import kokoro_onnx  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError:
        return "Kokoro is not installed (pip install -r requirements-voice.txt)"
    return None


def _files() -> tuple[Path, Path]:
    """Model and voices, downloaded once into models/kokoro-onnx (~350 MB), checked."""
    import hashlib
    import urllib.request

    from .transcribe import models_dir
    d = models_dir() / "kokoro-onnx"
    d.mkdir(parents=True, exist_ok=True)
    for name, sha in ONNX_FILES.items():
        path = d / name
        if path.exists():
            continue
        log(f"  downloading the narration voice model {name} to {d} ...")
        part = path.with_suffix(".part")
        h = hashlib.sha256()
        with urllib.request.urlopen(ONNX_RELEASE + name, timeout=120) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"narration model download is corrupt ({name})")
        part.replace(path)
    return d / "kokoro-v1.0.onnx", d / "voices-v1.0.bin"


def synth(text: str, voice: str, lang: str, out: Path, speed: float = 1.05) -> float:
    """Speak `text` into a 24 kHz mono WAV; returns its length in seconds."""
    import soundfile as sf

    voice = voice if voice in VOICES else DEFAULT_VOICE
    if "k" not in _engine:
        from kokoro_onnx import Kokoro
        model, voices = _files()
        _engine["k"] = Kokoro(str(model), str(voices))
    code = ONNX_LANG[(lang or "en").split("-")[0]]
    if code == "en-us" and voice.startswith("b"):
        code = "en-gb"
    wav, sr = _engine["k"].create(text, voice=voice, speed=speed, lang=code)
    wav = np.asarray(wav, dtype=np.float32)
    if not wav.size:
        raise RuntimeError("Kokoro returned no audio")
    # trim the silence Kokoro leaves at both ends
    loud = np.flatnonzero(np.abs(wav) > 0.01)
    if loud.size:
        wav = wav[max(0, loud[0] - 600): loud[-1] + 2400]
    peak = float(np.abs(wav).max()) or 1.0
    wav = wav * min(1.0, 0.89 / peak)
    sf.write(str(out), wav, sr, subtype="PCM_16")
    return len(wav) / sr


def prepare(clip, outbase: Path, args, lang: str) -> dict | None:
    """Voice clip.voiceover; returns {"wav", "dur", "text"} or None (and why, in the log)."""
    text = clean(clip.voiceover, STREAM_WORDS_MAX)
    if not text or args.no_voiceover or not clip.has_hook_first:
        return None
    if not lang_ok(lang):
        log(f"    no narration: Kokoro has no voice for language '{lang}'")
        return None
    why = problem()
    if why:
        log(f"    no narration: {why}")
        return None
    wav = outbase.with_suffix(".vo.wav")
    try:
        dur = synth(text, args.vo_voice, lang, wav, args.vo_speed)
    except Exception as e:                      # narration is optional: never fail the clip
        log(f"    no narration: Kokoro failed ({e})")
        return None
    return {"wav": wav, "dur": dur, "text": text}
