"""Find music in a video, second by second, so clips never contain third-party
music (songs, in-game radio, background music), even under someone talking.

Uses PANNs Cnn14_16k, an AudioSet sound tagger:
  model code  (c) Qiuqiang Kong, MIT licence, github.com/qiuqiangkong/audioset_tagging_cnn
  weights     Kong et al. 2020, CC BY 4.0, zenodo.org/records/3987831
Needs:  pip install -r requirements-music.txt   (torch + torchlibrosa)
and the checkpoint in models/panns/ (downloaded on first use).

Without them, only transcript markers (♪, [Music]) are used, which misses
instrumental background music.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from .common import log

SR = 16000
WIN = 2.0                                  # seconds per analysed window
CKPT_NAME = "Cnn14_16k_mAP=0.438.pth"
CKPT_URL = "https://zenodo.org/api/records/3987831/files/Cnn14_16k_mAP=0.438.pth/content"
CKPT_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"
MUSIC, SINGING = 137, 27                   # AudioSet class indices


# ------------------------------------------------------------------ model (PANNs, MIT)

def _build_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchlibrosa.stft import LogmelFilterBank, Spectrogram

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
            self.spectrogram_extractor = Spectrogram(
                n_fft=512, hop_length=160, win_length=512, window="hann", center=True,
                pad_mode="reflect", freeze_parameters=True)
            self.logmel_extractor = LogmelFilterBank(
                sr=SR, n_fft=512, n_mels=64, fmin=50, fmax=8000, ref=1.0, amin=1e-10,
                top_db=None, freeze_parameters=True)
            self.bn0 = nn.BatchNorm2d(64)
            chans = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
            self.fc1 = nn.Linear(2048, 2048, bias=True)
            self.fc_audioset = nn.Linear(2048, 527, bias=True)

        def forward(self, wav):
            x = self.logmel_extractor(self.spectrogram_extractor(wav))   # (B,1,T,64)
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
    log(f"  downloading the music detector model (~360 MB) to {d} ...")
    part = p.with_suffix(".part")
    md5 = hashlib.md5()
    with urllib.request.urlopen(CKPT_URL) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            md5.update(chunk)
            f.write(chunk)
    if md5.hexdigest() != CKPT_MD5:
        part.unlink(missing_ok=True)
        raise RuntimeError("music model download is corrupt (checksum mismatch)")
    part.replace(p)
    return p


def available() -> bool:
    try:
        import torch  # noqa: F401
        import torchlibrosa  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------ analysis

# AudioSet classes grouped into the events we use (indices into the 527 outputs)
EVENTS = {
    "music": [137, 27],                          # Music, Singing
    "laugh": [16, 18, 19, 20, 21],               # Laughter, Giggle, Snicker, Belly laugh, Chuckle
    "cry": [22, 24, 25, 26],                     # Crying/sobbing, Whimper, Wail/moan, Sigh
    "scream": [14, 8, 11],                       # Screaming, Shout, Yell
    "gasp": [44, 38],                            # Gasp, Groan
}


def audio_events(video: Path, duration: float, workdir: Path) -> dict | None:
    """Per-second probability (0-1) of music, laughter, crying, screaming and gasps.
    None if the detector isn't installed. Cached in workdir."""
    cache = workdir / "audio_events_cnn14.json"
    n = int(np.ceil(duration)) or 1
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if all(len(d.get(k, [])) == n for k in EVENTS):
            return {k: np.array(d[k], dtype=np.float32) for k in EVENTS}
    if not available():
        return None
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = _build_model()
    # the checkpoint (old torch format) also stores numpy counters: allow only those types
    import numpy.dtypes as npd
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:                                   # numpy 1.x
        from numpy.core.multiarray import _reconstruct
    allow = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype] + [
        getattr(npd, n) for n in dir(npd) if n.endswith("DType")]
    with torch.serialization.safe_globals(allow):
        state = torch.load(_checkpoint(), map_location="cpu", weights_only=True)["model"]
    missing, _ = model.load_state_dict(state, strict=False)
    if any(not k.startswith(("spectrogram_extractor", "logmel_extractor")) for k in missing):
        raise RuntimeError(f"music model weights did not load: {missing[:5]}")
    model.eval()

    log("Listening for music, laughter, crying, screams (third-party music is never used)...")
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], stdout=subprocess.PIPE).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)
    step = int(WIN * SR)
    nwin = int(np.ceil(len(audio) / step)) or 1
    audio = np.pad(audio, (0, nwin * step - len(audio)))
    wins = audio.reshape(nwin, step)
    probs = {k: np.zeros(nwin, dtype=np.float32) for k in EVENTS}
    with torch.inference_mode():
        for i in range(0, nwin, 48):
            out = model(torch.from_numpy(np.ascontiguousarray(wins[i:i + 48]))).numpy()
            for k, idx in EVENTS.items():
                probs[k][i:i + 48] = out[:, idx].max(axis=1)
    res = {}
    for k, pr in probs.items():
        per_sec = np.repeat(pr, int(WIN))[:n]
        res[k] = np.pad(per_sec, (0, n - len(per_sec)))
    cache.write_text(json.dumps({k: [round(float(x), 3) for x in v] for k, v in res.items()}),
                     encoding="utf-8")
    return res


def music_per_second(video: Path, duration: float, workdir: Path) -> np.ndarray | None:
    """Probability (0-1) that each second contains music or singing (None: not installed)."""
    ev = audio_events(video, duration, workdir)
    return None if ev is None else ev["music"]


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
