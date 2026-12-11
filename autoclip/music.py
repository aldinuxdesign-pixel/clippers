"""Listen to the whole video once, second by second: loudness, plus (with the
sound tagger) music, songs with vocals, laughter, crying, screams, gasps,
explosions/gunfire, crowds and the mood of the score.

Clips never contain third-party music (songs, in-game radio, background music),
even under someone talking. For game cutscenes the game's own score is allowed,
but songs with vocals (licensed tracks) are still kept out.

Uses PANNs Cnn14_16k, an AudioSet sound tagger:
  model code  (c) Qiuqiang Kong, MIT licence, github.com/qiuqiangkong/audioset_tagging_cnn
  weights     Kong et al. 2020, CC BY 4.0, zenodo.org/records/3987831
Needs:  pip install -r requirements-music.txt   (torch only)
and the checkpoint in models/panns/ (downloaded on first use).

Without it, only transcript markers (♪, [Music]) are used, which misses
instrumental background music. Audio is decoded and analysed in chunks, so a
6-hour stream needs about as little memory as a 6-minute video.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from .common import fmt_time, log

SR = 16000
WIN = 2.0                                  # seconds per analysed window
CHUNK = 120                                # seconds of audio decoded at a time
BATCH = 16                                 # windows per model call
CKPT_NAME = "Cnn14_16k_mAP=0.438.pth"
CKPT_URL = "https://zenodo.org/api/records/3987831/files/Cnn14_16k_mAP=0.438.pth/content"
CKPT_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"

# AudioSet classes grouped into the events we use (indices into the 527 outputs,
# checked against metadata/class_labels_indices.csv of the PANNs repo)
EVENTS = {
    "music": [137, 27],                          # Music, Singing
    "song": [27, 32, 33, 36, 266, 216, 217, 219],  # Singing, Male/Female singing, Rapping,
                                                 # Song, Pop, Hip hop, Rock music
    "laugh": [16, 18, 19, 20, 21],               # Laughter, Giggle, Snicker, Belly laugh, Chuckle
    "cry": [22, 24, 25, 26],                     # Crying/sobbing, Whimper, Wail/moan, Sigh
    "scream": [14, 8, 11],                       # Screaming, Shout, Yell
    "gasp": [44, 38],                            # Gasp, Groan
    "action": [426, 427, 428, 429, 430, 436, 466, 469, 470, 443, 312, 313],
                                                 # Explosion, Gunshot, Machine gun, Fusillade,
                                                 # Artillery, Boom, Bang, Smash, Breaking,
                                                 # Shatter, Skidding, Tire squeal
    "crowd": [66, 67],                           # Cheering, Applause
    "speech": [0],                               # Speech
    "tense_music": [280, 281, 282],              # Exciting, Angry, Scary music
    "sad_music": [278, 279],                     # Sad, Tender music
}
CACHE_VERSION = 2
_IN_CHILD = False


# ------------------------------------------------------------------ model (PANNs, MIT)

def _mel_filters(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Slaney-style mel filter bank, the same as librosa.filters.mel's default
    (htk=False, norm='slaney'), which the PANNs weights were trained with.
    Shape (n_fft // 2 + 1, n_mels)."""
    def hz_to_mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        lin = f / (200.0 / 3)
        log_part = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
        return np.where(f >= 1000.0, log_part, lin)

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        lin = m * (200.0 / 3)
        log_part = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0))
        return np.where(m >= 15.0, log_part, lin)

    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.T.astype(np.float32)


@contextlib.contextmanager
def _quiet_stderr():
    """torch 2.2 (the last build for Intel Macs) prints a long NumPy 2 warning on import."""
    with contextlib.redirect_stderr(io.StringIO()):
        yield


def _torch():
    with _quiet_stderr():
        import torch
    return torch


def _build_model():
    torch = _torch()
    import torch.nn as nn
    import torch.nn.functional as F

    mel = _mel_filters(SR, 512, 64, 50, 8000)

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.bn2 = nn.BatchNorm2d(cout)

        def forward(self, x, pool=(2, 2)):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool)

    class Cnn14_16k(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("window", torch.hann_window(512, periodic=True))
            self.register_buffer("melW", torch.frombuffer(bytearray(mel.tobytes()),
                                                          dtype=torch.float32).reshape(mel.shape))
            self.bn0 = nn.BatchNorm2d(64)
            chans = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
            self.fc1 = nn.Linear(2048, 2048, bias=True)
            self.fc_audioset = nn.Linear(2048, 527, bias=True)

        def forward(self, wav):
            # power spectrogram + log-mel, as torchlibrosa's Spectrogram/LogmelFilterBank
            spec = torch.stft(wav, 512, hop_length=160, win_length=512, window=self.window,
                              center=True, pad_mode="reflect", return_complex=True)
            power = spec.real ** 2 + spec.imag ** 2              # (B, F, T)
            x = torch.matmul(power.transpose(1, 2), self.melW)   # (B, T, 64)
            x = 10.0 * torch.log10(torch.clamp(x, min=1e-10))
            x = x.unsqueeze(1)                                   # (B, 1, T, 64)
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            for i in range(1, 6):
                x = getattr(self, f"conv_block{i}")(x)
            x = self.conv_block6(x, pool=(1, 1))
            x = torch.mean(x, dim=3)
            x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
            x = F.relu_(self.fc1(x))
            return torch.sigmoid(self.fc_audioset(x))

    return Cnn14_16k()


def _checkpoint() -> Path:
    from .transcribe import models_dir
    d = models_dir() / "panns"
    d.mkdir(parents=True, exist_ok=True)
    p = d / CKPT_NAME
    if p.exists():
        return p
    log(f"  downloading the sound detector model (~330 MB) to {d} ...")
    part = p.with_suffix(".part")
    md5 = hashlib.md5()
    with urllib.request.urlopen(CKPT_URL) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            md5.update(chunk)
            f.write(chunk)
    if md5.hexdigest() != CKPT_MD5:
        part.unlink(missing_ok=True)
        raise RuntimeError("sound model download is corrupt (checksum mismatch)")
    part.replace(p)
    return p


def _load_model():
    torch = _torch()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = _build_model()
    ckpt = _checkpoint()
    sg = getattr(torch.serialization, "safe_globals", None)
    if sg is not None:
        # the checkpoint (old torch format) also stores numpy counters: allow only those
        import numpy.dtypes as npd
        try:
            from numpy._core.multiarray import _reconstruct
        except ImportError:                               # numpy 1.x
            from numpy.core.multiarray import _reconstruct
        allow = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype] + [
            getattr(npd, n) for n in dir(npd) if n.endswith("DType")]
        with sg(allow):
            state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    else:
        # torch < 2.5 (Intel Macs stop at 2.2): no allow-list API. The file's MD5 was
        # checked against the published one when it was downloaded.
        with _quiet_stderr():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    missing, _ = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k not in ("window", "melW")]
    if missing:
        raise RuntimeError(f"sound model weights did not load: {missing[:5]}")
    model.eval()
    return model


def available() -> bool:
    """Is torch installed? (without importing it: see analyse_audio)"""
    import importlib.util
    return importlib.util.find_spec("torch") is not None


# ------------------------------------------------------------------ the one audio pass

def _pcm_chunks(video: Path, seconds: int = CHUNK):
    """16 kHz mono float32 audio, `seconds` at a time, without holding it all."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], stdout=subprocess.PIPE)
    size = seconds * SR * 4
    try:
        while True:
            buf = p.stdout.read(size)
            if not buf:
                break
            yield np.frombuffer(buf, dtype=np.float32)
    finally:
        p.stdout.close()
        p.wait()


def _load_cache(path: Path, keys, n: int) -> dict | None:
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if d.get("v") != CACHE_VERSION or not all(len(d.get(k, [])) == n for k in keys):
        return None
    return {k: np.array(d[k], dtype=np.float32) for k in keys}


def analyse_audio(video: Path, duration: float, workdir: Path,
                  events: bool = True) -> tuple[np.ndarray, dict | None]:
    """(loudness in dB per second, {event: probability 0-1 per second} or None).

    One ffmpeg decode for both; both are cached in workdir. events=False (or no
    torch) skips the sound tagger."""
    n = int(np.ceil(duration)) or 1
    lcache, ecache = workdir / "loudness.json", workdir / "audio_events.json"
    loud = _load_cache(lcache, ["loud"], n)
    ev = _load_cache(ecache, EVENTS, n) if events else None
    want_ev = events and ev is None and available()
    if loud is not None and not want_ev:
        return loud["loud"], ev

    if want_ev and not _IN_CHILD:
        # torch and Whisper (ctranslate2) each bring their own OpenMP runtime, and two
        # in one process abort ("OMP: Error #15"). Run the tagger in its own process;
        # that also gives its memory back before Whisper starts.
        r = subprocess.run([sys.executable, "-m", "autoclip.music", str(video),
                            str(duration), str(workdir)])
        if r.returncode != 0:
            raise RuntimeError(f"sound detector process failed (exit {r.returncode})")
        loud = _load_cache(lcache, ["loud"], n)
        ev = _load_cache(ecache, EVENTS, n)
        if loud is None or ev is None:
            raise RuntimeError("sound detector wrote no results")
        return loud["loud"], ev

    model = _load_model() if want_ev else None
    torch = _torch() if want_ev else None
    if want_ev:
        log("Listening to the audio: music, songs, laughter, screams, explosions, crowd...")
    else:
        log("Measuring loudness...")
    loud_parts: list[np.ndarray] = []
    probs = {k: [] for k in EVENTS}
    step = int(WIN * SR)
    started = last = time.time()
    done = 0.0
    for pcm in _pcm_chunks(video):
        secs = int(np.ceil(len(pcm) / SR))
        a = np.pad(pcm, (0, secs * SR - len(pcm)))
        rms = np.sqrt(np.mean(a.reshape(secs, SR) ** 2, axis=1) + 1e-10)
        loud_parts.append(20 * np.log10(rms))
        if model is not None:
            nwin = int(np.ceil(len(pcm) / step)) or 1
            wins = np.pad(pcm, (0, nwin * step - len(pcm))).reshape(nwin, step)
            with torch.inference_mode():
                for i in range(0, nwin, BATCH):
                    b = np.ascontiguousarray(wins[i:i + BATCH])
                    x = torch.frombuffer(bytearray(b.tobytes()), dtype=torch.float32).reshape(b.shape)
                    out = np.array(model(x).tolist(), dtype=np.float32)
                    for k, idx in EVENTS.items():
                        probs[k].append(out[:, idx].max(axis=1))
        done += len(pcm) / SR
        if model is not None and duration > 900 and time.time() - last > 30:
            last = time.time()
            rate = done / (last - started)
            log(f"  ...{fmt_time(done)} of {fmt_time(duration)} "
                f"(~{fmt_time((duration - done) / max(rate, 1e-6))} left)")
    loud_arr = np.concatenate(loud_parts) if loud_parts else np.full(n, -90.0, np.float32)
    loud_arr = np.pad(loud_arr, (0, max(0, n - len(loud_arr))), constant_values=-90.0)[:n]
    lcache.write_text(json.dumps({"v": CACHE_VERSION,
                                  "loud": [round(float(x), 2) for x in loud_arr]}))
    if model is None:
        return loud_arr.astype(np.float32), ev
    res = {}
    for k, parts in probs.items():
        per_sec = np.repeat(np.concatenate(parts), int(WIN))[:n]
        res[k] = np.pad(per_sec, (0, n - len(per_sec))).astype(np.float32)
    ecache.write_text(json.dumps({"v": CACHE_VERSION,
                                  **{k: [round(float(x), 3) for x in v] for k, v in res.items()}}))
    return loud_arr.astype(np.float32), res


def audio_events(video: Path, duration: float, workdir: Path) -> dict | None:
    """Per-second probability (0-1) of each EVENTS group. None if the detector isn't
    installed. Cached in workdir."""
    return analyse_audio(video, duration, workdir, events=True)[1]


MARKER = re.compile(r"♪|\[(music|musik|lagu|song)\]|\((music|musik)\)", re.I)


def markers_per_second(words, duration: float) -> np.ndarray:
    """Fallback signal: seconds where the transcript marks music (♪, [Music])."""
    n = int(np.ceil(duration)) or 1
    m = np.zeros(n, dtype=np.float32)
    for w in words:
        if MARKER.search(w.text):
            m[int(w.start):min(n, int(np.ceil(w.end)) + 1)] = 1.0
    return m


def music_in(music: np.ndarray | None, start: float, end: float, thr: float) -> dict:
    """How much music is inside [start, end]: seconds above the threshold and the peak."""
    if music is None or not len(music):
        return {"checked": False, "seconds": 0, "peak": 0.0}
    seg = music[int(start):max(int(start) + 1, int(np.ceil(end)))]
    return {"checked": True, "seconds": int((seg >= thr).sum()),
            "peak": round(float(seg.max()) if len(seg) else 0.0, 2)}


if __name__ == "__main__":          # python -m autoclip.music VIDEO DURATION WORKDIR
    _IN_CHILD = True
    analyse_audio(Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]), events=True)
