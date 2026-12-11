"""Word-level transcript: Whisper (best) or YouTube captions (fast)."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from .common import Sentence, Word, log

_TS = r"(?:\d+:)?\d{1,2}:\d{2}[.,]\d{3}"


def _t(s: str) -> float:
    parts = s.replace(",", ".").split(":")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def words_from_captions(text: str) -> list[Word]:
    """Parse VTT/SRT into timed words. YouTube auto-captions carry per-word
    times (<00:00:01.500><c> word</c>); other captions get evenly spread times."""
    words: list[Word] = []
    recent: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = re.match(rf"\s*({_TS})\s*-->\s*({_TS})", line)
            if not m:
                continue
            st, en = _t(m.group(1)), _t(m.group(2))
            body = [ln for ln in lines[i + 1:] if ln.strip()]
            new_lines = []
            for ln in body:
                plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", ln)).strip()
                if plain and plain not in recent:
                    new_lines.append(ln)
                recent = (recent + [plain])[-4:]
            for ln in new_lines:
                if "<" in ln and re.search(rf"<{_TS}>", ln):
                    # word-timed line: first chunk at cue start, the rest at their tags
                    pieces = re.split(rf"<({_TS})>", ln)
                    times = [st] + [_t(x) for x in pieces[1::2]]
                    texts = pieces[0::2]
                    for t0, tx in zip(times, texts):
                        tx = re.sub(r"<[^>]+>", "", tx).strip()
                        if tx:
                            words.append(Word(t0, t0, tx))
                else:
                    toks = re.sub(r"<[^>]+>", "", ln).split()
                    if toks:
                        step = (en - st) / len(toks)
                        for k, tk in enumerate(toks):
                            words.append(Word(st + k * step, st + (k + 1) * step, tk))
            break
    words.sort(key=lambda w: w.start)
    for a, b in zip(words, words[1:]):           # fill in word end times
        if a.end <= a.start:
            a.end = min(b.start, a.start + 1.0)
    if words and words[-1].end <= words[-1].start:
        words[-1].end = words[-1].start + 0.5
    return words


GPU_HELP = ("To use the GPU, install the CUDA 12 libraries into this Python: "
            "pip install -r requirements-gpu.txt")

# CUDA 12 / cuDNN 9 libraries that ctranslate2 4.x loads when it runs on the GPU
_CUDA_LIBS = {"win32": ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll"],
              "linux": ["libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9"]}


_dll_dirs_added: set[str] = set()


def _add_pip_cuda_dirs() -> None:
    """Make CUDA DLLs installed by the nvidia-*-cu12 pip packages findable.
    Two lists matter on Windows: PATH (used by ctranslate2's own LoadLibrary) and
    os.add_dll_directory (used by Python's ctypes). PATH is inherited by child
    processes but DLL directories are not, so each process adds its own."""
    if sys.platform != "win32":
        return
    import site
    roots = [Path(p) for p in site.getsitepackages() + [site.getusersitepackages()]]
    for root in roots:
        for d in sorted((root / "nvidia").glob("*/bin")):
            d = str(d)
            if d in _dll_dirs_added:
                continue
            _dll_dirs_added.add(d)
            if d not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def _cuda_problem() -> str | None:
    """None if Whisper can run on the GPU, else the reason it can't."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() == 0:
            return "no NVIDIA GPU found"
    except Exception as e:
        return f"ctranslate2 can't use CUDA ({e})"
    _add_pip_cuda_dirs()
    import ctypes
    missing = []
    for lib in _CUDA_LIBS.get(sys.platform, []):
        try:
            ctypes.CDLL(lib)
        except OSError:
            missing.append(lib)
    if missing:
        return "the GPU's CUDA libraries are missing (" + ", ".join(missing) + ")"
    return None


def pick_device(requested: str = "auto") -> str:
    """'cuda' or 'cpu'. auto uses the GPU only when its libraries actually load."""
    if requested == "cpu":
        return "cpu"
    problem = _cuda_problem()
    if problem is None:
        return "cuda"
    if requested == "cuda":
        raise SystemExit(f"error: can't use the GPU: {problem}.\n{GPU_HELP}")
    if problem != "no NVIDIA GPU found":
        log(f"  GPU not used: {problem}. Using the CPU instead.\n  {GPU_HELP}")
    return "cpu"


def _is_cuda_error(e: Exception) -> bool:
    return bool(re.search(r"cuda|cublas|cudnn|\.dll|\.so", str(e), re.I))


# --whisper-model auto: the most accurate model that is still quick on that device
AUTO_MODEL = {"cuda": "large-v3-turbo", "cpu": "small"}

# Whisper copies the style of its prompt. large-v3-turbo often writes everything
# in lower case with no punctuation, which breaks sentence splitting, captions
# and titles; a short punctuated prompt in the spoken language fixes that.
PUNCT_PROMPT = {
    "en": "Hello, welcome back! How are you? I'm good. Let's go.",
    "id": "Halo, selamat datang! Apa kabar? Baik. Ayo kita mulai.",
    "ms": "Helo, selamat datang! Apa khabar? Baik. Jom kita mula.",
}


def resolve_model(name: str | None, device: str) -> str:
    return AUTO_MODEL[device] if name in (None, "", "auto") else name


def models_dir() -> Path:
    """Whisper models are kept next to the project (big files: 0.5-3 GB each),
    not in the user's home cache. Override with AUTOCLIP_MODELS."""
    d = Path(os.environ.get("AUTOCLIP_MODELS") or Path(__file__).resolve().parent.parent / "models")
    d.mkdir(parents=True, exist_ok=True)
    return d


def words_from_whisper(video: Path, args, device: str) -> tuple[list[Word], str, str]:
    """Returns (words, language, model name actually used)."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows copies instead
    if device == "cuda":
        _add_pip_cuda_dirs()
    from faster_whisper import WhisperModel
    # decode audio with ffmpeg ourselves (avoids PyAV version problems)
    import subprocess
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "f32le", "-"], stdout=subprocess.PIPE).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)

    def run(dev: str) -> tuple[list[Word], str, str]:
        name = resolve_model(args.whisper_model, dev)
        log(f"Transcribing with Whisper '{name}' on the {dev.upper()} (this is the slow step"
            f"{'' if dev == 'cuda' else '; a GPU makes it much faster'})...")
        model = WhisperModel(name, device=dev, download_root=str(models_dir()),
                             compute_type="float16" if dev == "cuda" else "int8")
        lang = args.lang
        if not lang:
            lang, prob, _ = model.detect_language(audio)
            log(f"  detected language: {lang} ({prob:.0%})")
        segments, info = model.transcribe(audio, language=lang, word_timestamps=True,
                                          vad_filter=True, beam_size=5,
                                          initial_prompt=PUNCT_PROMPT.get(lang))
        words: list[Word] = []
        last = -1
        for seg in segments:
            for w in seg.words or []:
                txt = w.word.strip()
                if txt:
                    words.append(Word(float(w.start), float(w.end), txt))
            pct = int(100 * seg.end / max(info.duration, 1))
            if pct // 10 != last // 10:
                log(f"  ...{pct}%")
                last = pct
        return words, info.language, name

    try:
        return run(device)
    except RuntimeError as e:
        if device != "cuda" or not _is_cuda_error(e) or getattr(args, "device", "auto") == "cuda":
            raise
        log(f"  GPU failed ({e}). Starting again on the CPU.\n  {GPU_HELP}")
        return run("cpu")


def join_split_words(words: list[Word]) -> list[Word]:
    """Whisper splits hyphenated words into two tokens ("benar", "-benar";
    "pre", "-order"), which would show up as two caption words. Indonesian
    reduplication (anak-anak, benar-benar) makes this common. Join them back."""
    out: list[Word] = []
    for w in words:
        prev = out[-1] if out else None
        if (prev and re.match(r"-\w", w.text) and re.search(r"\w$", prev.text)) or \
           (prev and re.search(r"\w-$", prev.text) and re.match(r"\w", w.text)):
            out[-1] = Word(prev.start, w.end, prev.text + w.text)
        else:
            out.append(w)
    return out


def get_words(source, workdir: Path, args) -> tuple[list[Word], str]:
    mode = args.transcriber
    if mode == "auto":
        try:
            import faster_whisper  # noqa: F401
            mode = "whisper"
        except ImportError:
            mode = "captions"
            log("faster-whisper not installed; using YouTube captions instead.")

    lang_key = args.lang or "auto"
    device = None
    if mode == "whisper":
        device = pick_device(getattr(args, "device", "auto"))
        key = f"whisper_{resolve_model(args.whisper_model, device)}"
    else:
        key = "captions"
    cache = workdir / f"transcript_{key}_{lang_key}.json"
    # a run that auto-detected the same language counts too
    for c in (cache, workdir / f"transcript_{key}_auto.json"):
        if not c.exists():
            continue
        d = json.loads(c.read_text(encoding="utf-8"))
        if c != cache and d.get("language") != args.lang:
            continue
        log(f"Using cached transcript ({key.replace('_', ' ')}, {len(d['words'])} words)")
        return join_split_words([Word(**w) for w in d["words"]]), d["language"]

    if mode == "captions":
        if not source.captions:
            raise SystemExit("error: this video has no captions. Install Whisper "
                             "(pip install faster-whisper) to transcribe it.")
        words = words_from_captions(source.captions.read_text(encoding="utf-8", errors="replace"))
        m = re.search(r"\.([\w-]+)\.vtt$", source.captions.name)
        lang = (m.group(1).replace("-orig", "") if m else (args.lang or "en"))
    else:
        words, lang, used = words_from_whisper(source.video, args, device)
        # a GPU failure falls back to the CPU model: file it under the model really used
        cache = workdir / f"transcript_whisper_{used}_{lang_key}.json"

    if not words:
        raise SystemExit("error: no speech found in this video")
    words = join_split_words(words)
    cache.write_text(json.dumps({"language": lang, "words": [w.__dict__ for w in words]}))
    return words, lang


def to_sentences(words: list[Word], max_words: int = 30, gap: float = 0.8) -> list[Sentence]:
    out: list[Sentence] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end_punct = re.search(r"[.!?…。！？]['\")\]]*$", w.text)
        long_gap = nxt is not None and nxt.start - w.end > gap
        if nxt is None or end_punct or long_gap or len(cur) >= max_words:
            out.append(Sentence(cur[0].start, cur[-1].end,
                                " ".join(x.text for x in cur), cur))
            cur = []
    return out
