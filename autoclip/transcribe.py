"""Word-level transcript: Whisper (best) or YouTube captions (fast)."""
from __future__ import annotations

import json
import re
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


def words_from_whisper(video: Path, args) -> tuple[list[Word], str]:
    from faster_whisper import WhisperModel
    log(f"Transcribing with Whisper '{args.whisper_model}' (this is the slow step; "
        f"a GPU makes it much faster)...")
    try:
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    model = WhisperModel(args.whisper_model, device="cuda" if gpu else "cpu",
                         compute_type="float16" if gpu else "int8")
    # decode audio with ffmpeg ourselves (avoids PyAV version problems)
    import subprocess
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "f32le", "-"], stdout=subprocess.PIPE).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)
    segments, info = model.transcribe(audio, language=args.lang, word_timestamps=True,
                                      vad_filter=True, beam_size=5)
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
    return words, info.language


def get_words(source, workdir: Path, args) -> tuple[list[Word], str]:
    cache = workdir / f"transcript_{args.transcriber}_{args.whisper_model}_{args.lang or 'auto'}.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        log(f"Using cached transcript ({len(d['words'])} words)")
        return [Word(**w) for w in d["words"]], d["language"]

    mode = args.transcriber
    if mode == "auto":
        try:
            import faster_whisper  # noqa: F401
            mode = "whisper"
        except ImportError:
            mode = "captions"
            log("faster-whisper not installed; using YouTube captions instead.")

    if mode == "captions":
        if not source.captions:
            raise SystemExit("error: this video has no captions. Install Whisper "
                             "(pip install faster-whisper) to transcribe it.")
        words = words_from_captions(source.captions.read_text(encoding="utf-8", errors="replace"))
        m = re.search(r"\.([\w-]+)\.vtt$", source.captions.name)
        lang = (m.group(1).replace("-orig", "") if m else (args.lang or "en"))
    else:
        words, lang = words_from_whisper(source.video, args)

    if not words:
        raise SystemExit("error: no speech found in this video")
    cache.write_text(json.dumps({"language": lang, "words": [w.__dict__ for w in words]}), encoding="utf-8")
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
