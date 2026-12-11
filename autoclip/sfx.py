"""Sound effects for the edit, synthesized from scratch (no samples, so nobody's
copyright is involved): boom, whoosh, chime, crickets, boing.

Each is a short 48 kHz stereo WAV, made once and cached next to the renders."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000
KINDS = ("boom", "whoosh", "chime", "crickets", "boing")


def _t(sec: float) -> np.ndarray:
    return np.arange(int(SR * sec)) / SR


def _lowpass(x: np.ndarray, alpha) -> np.ndarray:
    """One-pole low-pass; alpha can change per sample (0..1, higher = brighter)."""
    a = np.broadcast_to(np.asarray(alpha, np.float64), x.shape)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def boom() -> np.ndarray:
    """Deep hit: a 70->38 Hz sine sweep with drive and a soft click on top."""
    t = _t(1.1)
    f = 38 + 32 * np.exp(-t * 6)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 3.2)
    body = np.tanh(2.8 * body) / np.tanh(2.8)
    rng = np.random.default_rng(7)
    click = _lowpass(rng.standard_normal(len(t)), 0.25) * np.exp(-t * 60) * 0.6
    return 0.9 * body + click


def whoosh() -> np.ndarray:
    """Air rushing past: noise through a filter that opens then closes."""
    t = _t(0.5)
    rng = np.random.default_rng(3)
    env = np.sin(np.pi * np.clip(t / 0.5, 0, 1)) ** 2
    bright = 0.04 + 0.30 * env
    x = _lowpass(rng.standard_normal(len(t)), bright)
    x -= _lowpass(x, 0.02)                     # take the rumble out
    return x / (np.abs(x).max() + 1e-9) * env * 0.8


def chime() -> np.ndarray:
    """Two soft bell notes (E6 then B6)."""
    t = _t(1.3)
    out = np.zeros_like(t)
    for start, f in ((0.0, 1318.5), (0.11, 1975.5)):
        tt = np.clip(t - start, 0, None)
        on = t >= start
        note = sum(np.sin(2 * np.pi * f * k * tt) * g for k, g in ((1, 1.0), (2, 0.25), (3, 0.1)))
        out += on * note * np.exp(-tt * 3.5)
    return out / (np.abs(out).max() + 1e-9) * 0.55


def crickets() -> np.ndarray:
    """'Awkward silence' crickets: short high chirps."""
    t = _t(1.8)
    out = np.zeros_like(t)
    for start in (0.0, 0.32, 0.9, 1.22):
        tt = t - start
        on = (tt >= 0) & (tt < 0.16)
        trill = 0.5 + 0.5 * np.sin(2 * np.pi * 32 * tt)
        out += on * np.sin(2 * np.pi * 4600 * tt) * trill * np.sin(np.pi * np.clip(tt / 0.16, 0, 1))
    return out * 0.35


def boing() -> np.ndarray:
    """Cartoon spring: a wobbling pitch that settles."""
    t = _t(0.7)
    f = 260 + 140 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 4) + 60 * np.exp(-t * 8)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t * 4.5)
    return x * 0.7


def path(kind: str, folder: Path) -> Path:
    """The WAV for `kind`, written once into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"sfx_{kind}.wav"
    if p.exists():
        return p
    x = globals()[kind]()
    x = np.clip(x, -1, 1)
    fade = min(len(x), int(SR * 0.01))
    x[-fade:] *= np.linspace(1, 0, fade)
    pcm = (x * 32000).astype("<i2")
    st = np.repeat(pcm[:, None], 2, axis=1)
    tmp = p.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(st.tobytes())
    tmp.replace(p)
    return p
