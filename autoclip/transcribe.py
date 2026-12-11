"""Word-level transcript: Whisper (best) or YouTube captions (fast)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from .common import Sentence, Word, fmt_time, log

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


def _decode(video: Path, a: float | None = None, b: float | None = None):
    """16 kHz mono float32 audio of the whole video or of [a, b) (decoded by ffmpeg
    ourselves: avoids PyAV version problems)."""
    import subprocess
    import numpy as np
    seek = [] if a is None else ["-ss", f"{a:.2f}", "-t", f"{b - a:.2f}"]
    pcm = subprocess.run(["ffmpeg", "-v", "error"] + seek + ["-i", str(video), "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "f32le", "-"], stdout=subprocess.PIPE).stdout
    return np.frombuffer(pcm, dtype=np.float32)


def _load_model(name: str, dev: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=dev, download_root=str(models_dir()),
                        compute_type="float16" if dev == "cuda" else "int8")


def _words_of(model, audio, lang: str, offset: float = 0.0, progress: bool = False):
    segments, info = model.transcribe(audio, language=lang, word_timestamps=True,
                                      vad_filter=True, beam_size=5,
                                      initial_prompt=PUNCT_PROMPT.get(lang))
    words: list[Word] = []
    last = -1
    for seg in segments:
        for w in seg.words or []:
            txt = w.word.strip()
            if txt:
                words.append(Word(round(float(w.start) + offset, 3),
                                  round(float(w.end) + offset, 3), txt))
        if progress:
            pct = int(100 * seg.end / max(info.duration, 1))
            if pct // 10 != last // 10:
                log(f"  ...{pct}%")
                last = pct
    return words, info.language


def _with_cpu_fallback(device: str, args, fn):
    try:
        return fn(device)
    except RuntimeError as e:
        if device != "cuda" or not _is_cuda_error(e) or getattr(args, "device", "auto") == "cuda":
            raise
        log(f"  GPU failed ({e}). Starting again on the CPU.\n  {GPU_HELP}")
        return fn("cpu")


def _say_model(name: str, dev: str) -> None:
    log(f"Transcribing with Whisper '{name}' on the {dev.upper()} (this is the slow step"
        f"{'' if dev == 'cuda' else '; a GPU makes it much faster'})...")


def words_from_whisper(video: Path, args, device: str) -> tuple[list[Word], str, str]:
    """The whole video. Returns (words, language, model name actually used)."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows copies instead
    if device == "cuda":
        _add_pip_cuda_dirs()
    audio = _decode(video)

    def run(dev: str) -> tuple[list[Word], str, str]:
        name = resolve_model(args.whisper_model, dev)
        _say_model(name, dev)
        model = _load_model(name, dev)
        lang = args.lang
        if not lang:
            lang, prob, _ = model.detect_language(audio)
            log(f"  detected language: {lang} ({prob:.0%})")
        words, lang = _words_of(model, audio, lang, progress=True)
        return words, lang, name

    return _with_cpu_fallback(device, args, run)


def _uncovered(spans: list, a: float, b: float, min_len: float = 8.0) -> list[tuple[float, float]]:
    """Parts of [a, b) not inside any of the spans."""
    parts = [(a, b)]
    for sa, sb in sorted(spans):
        nxt = []
        for pa, pb in parts:
            if sb <= pa or sa >= pb:
                nxt.append((pa, pb))
                continue
            if sa > pa:
                nxt.append((pa, sa))
            if sb < pb:
                nxt.append((sb, pb))
        parts = nxt
    return [(pa, pb) for pa, pb in parts if pb - pa >= min_len]


def words_from_regions(video: Path, regions: list, args, device: str,
                       store: Path) -> tuple[list[Word], str, str]:
    """Only the given (start, end) regions of a long video. Transcribed spans are kept
    in `store`, so a later run only transcribes what it has not seen yet."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if device == "cuda":
        _add_pip_cuda_dirs()
    data = {"language": args.lang, "spans": [], "words": []}
    if store.exists():
        try:
            old = json.loads(store.read_text(encoding="utf-8"))
            if not args.lang or old.get("language") == args.lang:
                data = old
        except ValueError:
            pass
    todo = [p for a, b in regions for p in _uncovered(data["spans"], a, b)]
    total = sum(b - a for a, b in todo)

    def run(dev: str):
        name = resolve_model(args.whisper_model, dev)
        if not todo:
            return name
        _say_model(name, dev)
        log(f"  only the {len(todo)} most promising parts: {total / 60:.0f} min of audio")
        model = _load_model(name, dev)
        t0, done = time.time(), 0.0
        for k, (a, b) in enumerate(todo, 1):
            audio = _decode(video, a, b)
            lang = data["language"]
            if not lang:
                lang, prob, _ = model.detect_language(audio)
                log(f"  detected language: {lang} ({prob:.0%})")
            words, lang = _words_of(model, audio, lang, offset=a)
            data["language"] = lang
            data["words"] = [w for w in data["words"] if not a <= w["start"] < b] + \
                [w.__dict__ for w in words]
            data["spans"].append([a, b])
            store.write_text(json.dumps(data))           # keep progress if stopped
            done += b - a
            left = (total - done) * (time.time() - t0) / max(done, 1e-6)
            log(f"  ...{int(100 * done / max(total, 1))}% (part {k}/{len(todo)}, "
                f"{fmt_time(a)}-{fmt_time(b)}, ~{fmt_time(left)} left)")
        return name

    name = _with_cpu_fallback(device, args, run)
    wanted = [w for w in data["words"] if any(a <= w["start"] < b for a, b in regions)]
    wanted.sort(key=lambda w: w["start"])
    return [Word(**w) for w in wanted], data["language"] or (args.lang or "en"), name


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


COVERED = None   # after get_words: the (start, end) parts transcribed, None = all of it


def get_words(source, workdir: Path, args, regions=None) -> tuple[list[Word], str]:
    """Words of the whole video, or (Whisper only) of `regions` [(start, end), ...]
    when a long video is scanned. A full transcript in the cache always wins.
    Sets COVERED to what the words cover."""
    global COVERED
    COVERED = None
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
    elif regions:
        name = resolve_model(args.whisper_model, device)
        store = workdir / f"transcript_whisper_{name}_{lang_key}_parts.json"
        words, lang, _ = words_from_regions(source.video, regions, args, device, store)
        COVERED = sorted((float(a), float(b)) for a, b in regions)
        if not words:
            raise SystemExit("error: no speech found in the scanned parts of this video; "
                             "try --scan full")
        return join_split_words(words), lang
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
