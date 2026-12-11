"""Turn a chosen moment into a finished vertical clip.

Per clip, one ffmpeg pass does:
  reframe to 9:16 (face tracking / blurred background / centre crop)
  -> punch-in zooms on key words -> burned-in word-by-word captions
  -> hook title + source credit -> progress bar -> fades -> loudness normalise
"""
from __future__ import annotations

import re
import os
import subprocess
from pathlib import Path

import numpy as np

from .common import Clip, Word, log, run

W, H, FPS = 1080, 1920, 30
FONTS_DIR = Path(__file__).parent / "fonts"
FILL_BOTTOM_TRIM = 0.12     # layout fill: share of the picture's bottom left out
TRACK_SMOOTH_S = 0.6       # layout fill: how smooth (seconds) the camera follows a moving subject
TRACK_SPEED = 0.45          # ... at most this share of the width a second
FILL_MIN_FIT = 0.85         # layout fill: below this share of face moments fitting, show the whole frame


# ------------------------------------------------------------------ reframe

def track_faces(video: Path, start: float, dur: float, src_w: int, src_h: int,
                sample_fps: float = 3.0):
    """Return [(t, x_center 0..1 or None)] for sampled frames, using OpenCV."""
    try:
        import cv2
        cv2.CascadeClassifier  # removed in OpenCV 5
    except (ImportError, AttributeError):
        log("    face tracking needs: pip install 'opencv-python-headless<5' (using blur layout)")
        return []
    sw = 480
    sh = int(round(src_h * sw / src_w / 2) * 2)
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video), "-vf", f"fps={sample_fps},scale={sw}:{sh},format=gray",
                        "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    frames = np.frombuffer(p.stdout, dtype=np.uint8)
    n = len(frames) // (sw * sh)
    frames = frames[: n * sw * sh].reshape(n, sh, sw)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    out = []
    for i, f in enumerate(frames):
        faces = cascade.detectMultiScale(f, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(max(16, sw // 25),) * 2)
        if len(faces):
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            out.append((i / sample_fps, (x + w / 2) / sw))
        else:
            out.append((i / sample_fps, None))
    return out


def active_area(video: Path, start: float, dur: float, src_w: int, src_h: int):
    """(y, h) of the picture inside cinematic black bars, or (0, src_h)."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}",
                        "-t", f"{dur:.3f}", "-i", str(video), "-an",
                        "-vf", "fps=1,cropdetect=limit=24:round=2:reset=1", "-f", "null", "-"],
                       stderr=subprocess.PIPE, text=True, errors="replace")
    import re
    found = [tuple(map(int, m.groups())) for m in
             re.finditer(r"crop=(\d+):(\d+):(\d+):(\d+)", p.stderr)]
    if not found:
        return 0, src_h
    # the bars stay put in a cutscene; a dark frame reads as all-bars, so take the
    # tallest area seen in most frames (the median of the heights)
    hs = sorted(f[1] for f in found)
    h = hs[len(hs) // 2]
    ys = sorted(f[3] for f in found if f[1] == h) or [0]
    y = ys[len(ys) // 2]
    if h >= src_h * 0.94 or h < src_h * 0.5:
        return 0, src_h
    return y, h


YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             + YUNET_NAME)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _yunet_model() -> Path | None:
    """OpenCV's YuNet face detector (opencv_zoo, MIT, ~230 KB), fetched once into
    models/yunet. It finds the close-ups, turned heads and small faces of game
    cutscenes that the old Haar cascades miss."""
    from .transcribe import models_dir
    d = models_dir() / "yunet"
    path = d / YUNET_NAME
    if path.exists():
        return path
    try:
        import hashlib
        import urllib.request
        d.mkdir(parents=True, exist_ok=True)
        log("    downloading the face detector model (~230 KB) ...")
        data = urllib.request.urlopen(YUNET_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != YUNET_SHA256:
            log("    face detector download is corrupt; using the basic detector")
            return None
        path.write_bytes(data)
        return path
    except Exception as e:
        log(f"    could not get the face detector ({e}); using the basic detector")
        return None


class FaceFinder:
    """Faces in BGR frames: YuNet when it is there, else OpenCV's Haar cascades."""

    def __init__(self):
        self.cv2 = self.yunet = self.front = self.side = None
        try:
            import cv2
        except ImportError:
            return
        self.cv2 = cv2
        model = _yunet_model() if hasattr(cv2, "FaceDetectorYN") else None
        if model is not None:
            try:
                self.yunet = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.5, 0.3, 50)
            except Exception:
                self.yunet = None
        if self.yunet is None:
            d = cv2.data.haarcascades
            self.front = cv2.CascadeClassifier(d + "haarcascade_frontalface_default.xml")
            self.side = cv2.CascadeClassifier(d + "haarcascade_profileface.xml")

    def __bool__(self):
        return self.cv2 is not None

    def boxes(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, found = self.yunet.detect(img)
            return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]))
                    for f in (found if found is not None else []) if f[2] >= w / 60]
        g = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY)
        mins = (max(14, w // 30),) * 2
        out = [tuple(b) for b in self.front.detectMultiScale(g, 1.1, 5, minSize=mins)]
        out += [tuple(b) for b in self.side.detectMultiScale(g, 1.1, 5, minSize=mins)]
        out += [(w - x - bw, y, bw, bh) for x, y, bw, bh in
                self.side.detectMultiScale(g[:, ::-1].copy(), 1.1, 5, minSize=mins)]
        return [b for b in out if b[3] <= h * 0.8]   # Haar's giant boxes are mistakes


def _faces_in(finder: FaceFinder, img: np.ndarray) -> list[tuple[float, float]]:
    """Horizontal extents (x0, x1) of the faces in a frame, in its pixels.
    Small background faces next to a big one are left out."""
    boxes = finder.boxes(img)
    if not boxes:
        return []
    big = max(w for _, _, w, _ in boxes)
    spans = sorted((x, x + w) for x, _, w, _ in boxes if w >= big * 0.3)
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        # the same face found twice: boxes mostly overlapping
        ov = merged[-1][1] - a
        if ov > 0.5 * min(b - a, merged[-1][1] - merged[-1][0]):
            merged[-1] = [min(merged[-1][0], a), max(merged[-1][1], b)]
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _shot_cuts(video: Path, start: float, dur: float) -> list[float]:
    """Times (from the clip start) where the shot changes. ffmpeg's scene score is low
    in dark footage (cutscenes often are), so a cut is a score that stands out from
    the frames around it rather than one fixed threshold."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}",
                        "-t", f"{dur:.3f}", "-i", str(video), "-an", "-vf",
                        "fps=15,scale=160:-2,select='gte(scene,0)',"
                        "metadata=print:key=lavfi.scene_score", "-f", "null", "-"],
                       stderr=subprocess.PIPE, text=True, errors="replace")
    import re
    ts, sc, t = [], [], None
    for line in p.stderr.splitlines():
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t = float(m.group(1))
            continue
        m = re.search(r"scene_score=([\d.]+)", line)
        if m and t is not None:
            ts.append(t)
            sc.append(float(m.group(1)))
    if len(sc) < 5:
        return []
    sc = np.array(sc)
    cuts = []
    for i in range(1, len(sc)):
        around = np.concatenate([sc[max(0, i - 15):i], sc[i + 1:i + 16]])
        base = float(np.median(around)) if len(around) else 0.0
        local_max = sc[i] >= sc[max(0, i - 4):i + 5].max()
        if sc[i] > 0.06 and sc[i] > 4 * base + 0.03 and local_max:
            if 0.3 < ts[i] < dur - 0.3 and (not cuts or ts[i] - cuts[-1] > 0.4):
                cuts.append(round(ts[i], 3))
    return cuts


# interval sets: sorted lists of (lo, hi)
def _iv_and(a, b):
    out = [(max(x0, y0), min(x1, y1)) for x0, x1 in a for y0, y1 in b]
    return sorted((lo, hi) for lo, hi in out if lo <= hi)


def _iv_near(ivs, x):
    """The point of the set closest to x (None if the set is empty)."""
    best = None
    for lo, hi in ivs:
        y = min(max(x, lo), hi)
        if best is None or abs(y - x) < abs(best - x):
            best = y
    return best


def _window_options(faces, cw: float, xmax: float):
    """Where the window's left edge may go so that the biggest face is whole and every
    other face is either whole inside or wholly outside: never cut in half.
    Returns (allowed interval set, preferred x)."""
    main = max(faces, key=lambda f: f[1] - f[0])
    allowed = [(max(0.0, main[1] - cw), min(xmax, main[0]))]
    if allowed[0][0] > allowed[0][1]:
        # a close-up: the face (with its margin) is as wide as the frame; centre it
        c = min(max((main[0] + main[1]) / 2 - cw / 2, 0.0), xmax)
        slack = cw * 0.04
        return [(max(0.0, c - slack), min(xmax, c + slack))], c
    for f in faces:
        if f is main:
            continue
        ok = [(0.0, min(xmax, f[0] - cw)),         # face right of the window
              (max(0.0, f[1]), xmax),              # face left of the window
              (max(0.0, f[1] - cw), min(xmax, f[0]))]   # face inside it
        allowed = _iv_and(allowed, [(lo, hi) for lo, hi in ok if lo <= hi])
    L, R = min(f[0] for f in faces), max(f[1] for f in faces)
    if R - L <= cw:                                 # everyone fits: frame them all
        pref = (L + R) / 2 - cw / 2
    else:                                           # else centre the main face
        pref = (main[0] + main[1]) / 2 - cw / 2
    return allowed, min(max(pref, 0.0), xmax)


PHI = 0.618034


def _saliency(f: np.ndarray) -> np.ndarray:
    """Spectral-residual saliency (Hou & Zhang 2007) of a grey frame, 0..1, at 64 px
    wide: what stands out from its surroundings (people, machines), not flat sky."""
    h, w = f.shape
    sw_, sh_ = 64, max(8, int(round(64 * h / w)))
    ys = (np.arange(sh_) * h / sh_).astype(int)
    xs = (np.arange(sw_) * w / sw_).astype(int)
    small = f[ys][:, xs].astype(np.float32) / 255.0
    F = np.fft.fft2(small)
    amp = np.log(np.abs(F) + 1e-6)
    k = np.ones((3, 3), np.float32) / 9.0
    pad = np.pad(amp, 1, mode="edge")
    avg = sum(pad[i:i + amp.shape[0], j:j + amp.shape[1]] * k[i, j]
              for i in range(3) for j in range(3))
    sal = np.abs(np.fft.ifft2(np.exp(amp - avg + 1j * np.angle(F)))) ** 2
    sal = np.convolve(sal.ravel(), np.ones(3) / 3, "same").reshape(sal.shape)
    return sal / max(float(sal.max()), 1e-9)


def _interest(f: np.ndarray, prev, faces) -> np.ndarray:
    """How much there is to look at in each column of a grey frame (sums to 1):
    faces most, then what stands out, edges/shapes and movement; sky and flat walls
    least. The focal points a 9:16 window should keep."""
    h, w = f.shape
    sal = _saliency(f).sum(axis=0)
    sal = np.interp(np.linspace(0, len(sal) - 1, w), np.arange(len(sal)), sal)
    g = f.astype(np.float32)
    edges = np.abs(np.diff(g, axis=1, prepend=g[:, :1])) + np.abs(np.diff(g, axis=0, prepend=g[:1]))
    edges = np.minimum(edges, np.percentile(edges, 99) + 1).sum(axis=0)
    parts = [sal / max(sal.sum(), 1e-9), 0.6 * edges / max(edges.sum(), 1e-9)]
    if prev is not None:
        mo = np.abs(g - prev.astype(np.float32))
        if 3 < mo.mean() < 60:                          # not a cut, not a still frame
            mo = mo.sum(axis=0)
            parts.append(0.8 * mo / max(mo.sum(), 1e-9))
    face = np.zeros(w, np.float32)
    for a, b in faces:
        face[max(0, int(a)):min(w, int(b) + 1)] += 1.0
    if face.sum():
        parts.append(3.0 * face / face.sum())
    prof = np.convolve(sum(parts), np.ones(9) / 9, "same")
    return prof / max(prof.sum(), 1e-9)


def _subject(prof: np.ndarray, faces: list) -> tuple[float, float]:
    """The shot's main subject as (start, end) in profile columns: its biggest face
    (median over the shot), else the strongest block of interest."""
    if faces:
        c = float(np.median([(a + b) / 2 for a, b in faces]))
        w = float(np.median([b - a for a, b in faces]))
        return c - w / 2, c + w / 2
    pk = int(np.argmax(prof))
    lim = prof[pk] * 0.5
    a = pk
    while a > 0 and prof[a - 1] >= lim:
        a -= 1
    b = pk
    while b < len(prof) - 1 and prof[b + 1] >= lim:
        b += 1
    return float(a), float(b + 1)


def _best_framing(ivs, prof: np.ndarray, k: float, cw: float, xmax: float,
                  subject: tuple[float, float]) -> float:
    """The window position (left edge, source px) inside the allowed set `ivs`:
    the subject whole, as much else to look at as fits, and composed on the golden
    ratio: a small subject on a phi line (38.2% or 61.8% across, the open side
    towards what else is there), a big one (a close-up) in the middle."""
    csum = np.concatenate([[0.0], np.cumsum(prof)])
    n = len(prof)
    wpx = cw / k                                     # window width in profile columns
    sa, sb = subject
    sc, sw_ = (sa + sb) / 2, sb - sa
    lines = [(0.5, 1.0)] if sw_ >= 0.45 * wpx else [(1 - PHI, 1.0), (PHI, 1.0), (0.5, 0.6)]
    best, bx = -1e9, None
    for lo, hi in ivs:
        for x in np.unique(np.concatenate([np.arange(lo, hi + 1e-6, max(2.0, k * 2)), [lo, hi]])):
            a = x / k
            ia, ib = int(round(a)), min(n, int(round(a + wpx)))
            if ib <= ia:
                continue
            kept = csum[ib] - csum[ia]               # share of the interest in the window
            pos = (sc - a) / wpx                     # where the subject sits across it
            comp = max(wt * np.exp(-((pos - ln) / 0.06) ** 2) for ln, wt in lines)
            cut = max(0.0, a - sa) + max(0.0, sb - (a + wpx))   # subject outside the window
            score = kept + 0.25 * comp - 1.5 * cut / max(sw_, 1.0)
            if score > best:
                best, bx = score, float(x)
    return bx if bx is not None else xmax / 2


def plan_fill(video: Path, start: float, dur: float, src_w: int, area_y: int, area_h: int,
              cw: int, sample_fps: float = 6.0) -> dict:
    """Where a full-height 9:16 window (width cw) sits over time, like a camera
    operator would place it: the main face whole, no face cut in half, everyone in
    when they fit; the window still for a whole shot when it can be, else a slow
    pan; it only jumps at a cut. No zooming.
    Returns {"path": [(t, x_left)], "fit": share of face moments framed cleanly,
    "cuts": n}."""
    finder = FaceFinder()
    sw = 480
    sh = int(round(area_h * sw / src_w / 2) * 2)
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(video), "-vf",
                        f"crop={src_w}:{area_h}:0:{area_y},fps={sample_fps},scale={sw}:{sh}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    frames = np.frombuffer(p.stdout, dtype=np.uint8)
    n = len(frames) // (sw * sh * 3)
    frames = frames[: n * sw * sh * 3].reshape(n, sh, sw, 3)
    k = src_w / sw
    xmax = float(src_w - cw)
    cols = np.arange(sw, dtype=np.float32)
    anywhere = [(0.0, xmax)]

    need, prefer, faced, clean, profs, mains, prev = [], [], [], [], [], [], None
    for img in frames:
        f = img.mean(axis=2).astype(np.uint8)          # grey, for the picture measures
        faces = _faces_in(finder, img) if finder else []
        profs.append(_interest(f, prev, faces))
        mains.append(max(faces, key=lambda s_: s_[1] - s_[0]) if faces else None)
        ivs, pref = anywhere, None
        if faces:
            # room around each face for hair, ears and a bit of shoulder
            faces = [((a - m) * k, (b + m) * k) for a, b in faces
                     for m in [max(0.0, min(0.3 * (b - a), (cw / k - (b - a)) / 2))]]
            ivs, pref = _window_options(faces, cw, xmax)
            faced.append(True)
            clean.append(bool(ivs))
        elif prev is not None:
            diff = np.abs(f.astype(np.int16) - prev.astype(np.int16))
            if 4 < diff.mean() < 60:
                e = np.convolve(diff.sum(axis=0).astype(np.float32), np.ones(31) / 31, "same")
                m = float((e * cols).sum() / max(e.sum(), 1)) * k
                lo = min(max(m - cw * 0.75, 0.0), xmax)       # action in the middle half
                ivs = [(lo, max(min(m - cw * 0.25, xmax), lo))]
                pref = min(max(m - cw / 2, 0.0), xmax)
            faced.append(False)
        else:
            faced.append(False)
        need.append(ivs)
        prefer.append(pref)
        prev = f
    if not need:
        return {"path": [(0.0, xmax / 2, True)], "fit": 1.0, "cuts": 0}

    cuts = _shot_cuts(video, start, dur)
    times = [i / sample_fps for i in range(len(need))]
    bounds = [0.0] + cuts + [dur + 1]
    path: list[tuple[float, float]] = []
    for s0, s1 in zip(bounds, bounds[1:]):
        idx = [i for i, t in enumerate(times) if s0 <= t < s1]
        if not idx:
            continue
        prefs = [prefer[i] for i in idx if prefer[i] is not None]
        want = float(np.median(prefs)) if prefs else (path[-1][1] if path else xmax / 2)
        # faces are the hard rule; where things move only says where to aim
        hard = [i for i in idx if faced[i] and need[i]]
        both = anywhere
        for i in hard:
            both = _iv_and(both, need[i])
        drop = 0
        while not both and drop < len(hard) * 0.15:     # a stray detection or two
            drop += 1
            keep = sorted(hard, key=lambda i: abs((_iv_near(need[i], want)) - want))
            both = anywhere
            for i in keep[:len(keep) - drop]:
                both = _iv_and(both, need[i])
        if both:                                        # one framing holds the whole shot:
            prof = np.sum([profs[i] for i in idx], axis=0)   # what the whole shot shows
            subj = _subject(prof, [mains[i] for i in idx if mains[i] is not None])
            pts = [(s0, _best_framing(both, prof, k, cw, xmax, subj), True)]
        else:
            # the subject moves through the shot: track it like a camera on a gimbal.
            # Aim every sample at the main face (inside what keeps all faces whole),
            # then smooth that both ways in time, so the camera starts moving a little
            # before the subject does and never jitters, and cap its speed.
            aim = []
            for i in idx:
                if faced[i] and need[i] and mains[i] is not None:
                    c = (mains[i][0] + mains[i][1]) / 2 * k - cw / 2
                    aim.append(_iv_near(need[i], min(max(c, 0.0), xmax)))
                else:
                    aim.append(None)
            known = [j for j, v in enumerate(aim) if v is not None]
            xs = np.interp(np.arange(len(aim)), known, [aim[j] for j in known])
            vmax = cw * TRACK_SPEED / sample_fps

            def smooth(v, sec):
                sig = max(sec * sample_fps, 0.5)
                ker = np.exp(-0.5 * (np.arange(-int(3 * sig), int(3 * sig) + 1) / sig) ** 2)
                v = np.convolve(np.pad(v, len(ker) // 2, mode="edge"), ker / ker.sum(), "valid")
                fwd, bwd = v.copy(), v.copy()
                for j in range(1, len(v)):
                    fwd[j] = fwd[j - 1] + max(-vmax, min(vmax, fwd[j] - fwd[j - 1]))
                for j in range(len(v) - 2, -1, -1):
                    bwd[j] = bwd[j + 1] + max(-vmax, min(vmax, bwd[j] - bwd[j + 1]))
                return np.clip((fwd + bwd) / 2, 0.0, xmax)

            xs = smooth(xs, TRACK_SMOOTH_S)
            # smoothing rounds the corners; pull the path back to where no face is
            # cut and smooth again, a few times: smooth and still keeping faces whole
            for sec in (0.4, 0.3, 0.25, 0.2):
                tgt = xs.copy()
                for j, i in enumerate(idx):
                    if faced[i] and need[i]:
                        tgt[j] = _iv_near(need[i], xs[j])
                xs = smooth(tgt, sec)
            track = [(s0, float(xs[0]), False)] + [
                (max(s0, times[i]), float(v), False) for i, v in zip(idx, xs)]
            track.append((s1 - 0.002 if s1 < dur else dur, float(xs[-1]), False))
            pts = _simplify(track, tol=1.5)
        if path and s0 > 0:                            # cut: hold the old framing up to it
            path.append((max(path[-1][0], s0 - 0.001), path[-1][1], True))
        path += pts
    for j in range(1, len(path)):                      # rounding must not go back in time
        if path[j][0] < path[j - 1][0]:
            path[j] = (path[j - 1][0],) + tuple(path[j][1:])
    face_n = sum(faced)
    return {"path": path, "fit": (sum(clean) / face_n) if face_n else 1.0,
            "cuts": len(cuts)}


def _simplify(path, tol: float = 1.5):
    """Fewer points on the same path: straight stretches of a tracked move become
    one segment. Points are (t, x, eased)."""
    if len(path) < 3:
        return list(path)
    (t0, x0, _), (t1, x1, _) = path[0], path[-1]
    best, bi = -1.0, 0
    for i in range(1, len(path) - 1):
        t, x = path[i][0], path[i][1]
        exp = x0 + (x1 - x0) * (t - t0) / (t1 - t0) if t1 > t0 else x0
        if abs(x - exp) > best:
            best, bi = abs(x - exp), i
    if best <= tol:
        return [path[0], path[-1]]
    return _simplify(path[:bi + 1], tol)[:-1] + _simplify(path[bi:], tol)


def _path_at(path, t: float) -> float:
    """x of the window path at time t (eased or straight, as each segment says)."""
    if t <= path[0][0]:
        return path[0][1]
    for (t0, x0, _), (t1, x1, eased) in zip(path, path[1:]):
        if t0 <= t <= t1:
            if t1 <= t0:
                return x1
            u = (t - t0) / (t1 - t0)
            return x0 + (x1 - x0) * (u * u * (3 - 2 * u) if eased else u)
    return path[-1][1]


def shift_path(path, offset: float, length: float):
    """The window path for a sub-range [offset, offset+length] of the clip."""
    return [(0.0, _path_at(path, offset), True)] + [
        (t - offset, x, e) for t, x, e in path if offset < t < offset + length]


def path_expr(path) -> str:
    """ffmpeg expression for x at time t, following the path (eased in between).
    A balanced tree of if()s: a long path nested one by one is too deep for ffmpeg."""
    segs = []
    for (t0, x0, _), (t1, x1, eased) in zip(path, path[1:]):
        if t1 - t0 < 1e-6:
            continue
        if abs(x1 - x0) < 0.5:
            segs.append((t1, f"{x0:.1f}"))
        elif eased:                                         # a pan: ease in and out
            u = f"(t-{t0:.3f})/{t1 - t0:.3f}"
            segs.append((t1, f"{x0:.1f}+({x1 - x0:.1f})*{u}*{u}*(3-2*{u})"))
        else:                                               # part of a smooth track
            segs.append((t1, f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f}"))
    last = f"{path[-1][1]:.1f}"

    def tree(lo, hi):                     # segments lo..hi-1, then `last` after them
        if lo >= hi:
            return last
        if hi - lo == 1:
            return f"if(lt(t\\,{segs[lo][0]:.3f})\\,{segs[lo][1]}\\,{last})"
        mid = (lo + hi) // 2
        # t before the end of segment mid-1: look left, else right
        return (f"if(lt(t\\,{segs[mid - 1][0]:.3f})\\,{tree_left(lo, mid)}\\,"
                f"{tree(mid, hi)})")

    def tree_left(lo, hi):                # t is known to be < end of segment hi-1
        if hi - lo == 1:
            return segs[lo][1]
        mid = (lo + hi) // 2
        return (f"if(lt(t\\,{segs[mid - 1][0]:.3f})\\,{tree_left(lo, mid)}\\,"
                f"{tree_left(mid, hi)})")
    return tree(0, len(segs))


def camera_holds(samples, jump: float = 0.08, settle: int = 3, max_segments: int = 40):
    """Turn noisy face positions into steady camera positions that only move when
    the subject really moves (like an editor cutting between framings)."""
    found = [x for _, x in samples if x is not None]
    if not found:
        return []
    pos = float(np.median(found[:5]))
    segs = [(0.0, pos)]
    pending: list[tuple[float, float]] = []
    for t, x in samples:
        if x is None:
            continue
        if abs(x - pos) > jump:
            pending.append((t, x))
            if len(pending) >= settle and np.ptp([p[1] for p in pending]) < jump:
                pos = float(np.median([p[1] for p in pending]))
                segs.append((pending[0][0], pos))
                pending = []
            elif len(pending) >= settle:
                pending = pending[1:]
        else:
            pending = []
    # drop segments shorter than 1.5 s
    clean = [segs[0]]
    for t, x in segs[1:]:
        if t - clean[-1][0] < 1.5:
            clean[-1] = (clean[-1][0], x)
        else:
            clean.append((t, x))
    return clean[:max_segments]


def fill_size(area_h: int, layout: str = "fill") -> tuple[int, int]:
    """(height, width) of the camera window over a picture area_h tall: 9:16 for
    fill, the band's shape (1080x960) for band. Games burn their own subtitles into
    the bottom; a crop would leave half-lines of them (and our captions say the
    same), so that strip is left out."""
    ah = int(area_h * (1 - FILL_BOTTOM_TRIM)) // 2 * 2
    aspect = W / BAND_H if layout == "band" else 9 / 16
    return ah, int(ah * aspect) // 2 * 2


def reframe_filter(layout: str, src_w: int, src_h: int, holds, inp: str = "0:v",
                   out: str = "rf", area=None) -> str:
    """Filter chain from [inp] to a 1080x1920 stream labelled [out]."""
    if src_w and src_h and src_h / src_w >= 1.7:          # already vertical
        return (f"[{inp}]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[{out}]")
    cw = int(src_h * 9 / 16) // 2 * 2
    if layout in ("fill", "band"):
        # zoomed in, without cinematic bars; `holds` is the window path here. fill:
        # the whole 9:16 screen; band: a 1080x960 picture between black bars
        ay, ah = area or (0, src_h)
        ah, cw = fill_size(ah, layout)
        expr = path_expr(holds) if holds else str((src_w - cw) // 2)
        if layout == "band":
            return (f"[{inp}]crop={cw}:{ah}:'{expr}':{ay},scale={W}:{BAND_H}:flags=lanczos,"
                    f"pad={W}:{H}:0:{BAND_TOP}:black,setsar=1[{out}]")
        return (f"[{inp}]crop={cw}:{ah}:'{expr}':{ay},scale={W}:{H}:flags=lanczos,"
                f"setsar=1[{out}]")
    if layout == "face" and holds:
        def px(x):
            return int(min(max(x * src_w - cw / 2, 0), src_w - cw))
        # nested if(): position k holds from holds[k].t until holds[k+1].t
        expr = str(px(holds[-1][1]))
        for k in range(len(holds) - 2, -1, -1):
            expr = f"if(lt(t\\,{holds[k + 1][0]:.2f})\\,{px(holds[k][1])}\\,{expr})"
        return f"[{inp}]crop={cw}:{src_h}:'{expr}':0,scale={W}:{H}:flags=lanczos,setsar=1[{out}]"
    if layout == "center":
        return f"[{inp}]crop={cw}:{src_h},scale={W}:{H}:flags=lanczos,setsar=1[{out}]"
    # blur: the full frame in the middle over a blurred, zoomed copy of itself
    return (f"[{inp}]split=2[{out}bgs][{out}fgs];"
            f"[{out}bgs]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            f"boxblur=12:2,eq=brightness=-0.12:saturation=1.2,scale={W}:{H},setsar=1[{out}bg];"
            f"[{out}fgs]scale={W}:-2:flags=lanczos,setsar=1[{out}fg];"
            f"[{out}bg][{out}fg]overlay=(W-w)/2:(H-h)/2-80[{out}]")


def shift_holds(holds, offset: float, length: float):
    """Camera holds for a sub-range [offset, offset+length] of the clip."""
    if not holds:
        return []
    cur = holds[0][1]
    for t, x in holds:
        if t <= offset:
            cur = x
    out = [(0.0, cur)] + [(t - offset, x) for t, x in holds if offset < t < offset + length]
    return out


# ------------------------------------------------------------------ captions (ASS)

def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _bgr(hex_rgb: str, alpha: int = 0) -> str:
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _clean(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def _wrap(text: str, width: int = 20) -> str:
    out, line = [], ""
    for w in text.split():
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return "\\N".join(out)


def chunk_words(words: list[Word], max_words: int, max_chars: int = 22):
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        chars = sum(len(x.text) + 1 for x in cur)
        if (nxt is None or len(cur) >= max_words or chars >= max_chars
                or nxt.start - w.end > 0.45 or re.search(r"[.!?,;:]$", w.text)):
            chunks.append(cur)
            cur = []
    return chunks


TOP = 768              # split screen: facecam panel height (40%), gameplay below
BAND_H = 960           # layout band: the picture's height, black bars above and below
BAND_TOP = (1920 - BAND_H) // 2


def _layout_pos(layout: str, t: float, face_win, kind: str) -> tuple[int, int] | None:
    """Where captions ('cap') or meme text ('meme') go at time t, or None = style default."""
    in_face = any(a <= t < b for a, b in face_win)
    if layout == "split":
        if in_face:
            return (540, 1560) if kind == "cap" else (540, 1330)
        return (540, TOP) if kind == "cap" else (800, 560)
    if layout == "band":                     # captions in the black bar below
        return (540, BAND_TOP + BAND_H + 150) if kind == "cap" else (540, BAND_TOP + 220)
    if kind == "meme":
        return (540, 640)
    return None


MEME_COLOR = {"overreact": "FFD60A", "laugh": "FFD60A", "sad": "9EC5FF",
              "wholesome": "FF8FC7", "hype": "3DFF8B"}


def build_ass(words: list[Word], dur: float, clip: Clip, credit: str, args,
              intro: float = 0.0, layout: str = "blur", face_win=(), beats=()) -> str:
    """Captions, title, meme text and credit. intro = seconds of narration at the start
    (the title shows over it); face_win / beats are in output time."""
    st = args.style
    fs = {"bold": 86, "clean": 70, "minimal": 60}[st]
    outline = {"bold": 7, "clean": 5, "minimal": 3}[st]
    base, hi, emph = _bgr("FFFFFF"), _bgr(args.highlight), _bgr(args.emphasis_color)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{args.font},{fs},{base},{base},&H00000000,&H80000000,0,0,0,0,100,100,1,0,"
        f"1,{outline},3,2,90,90,{args.caption_margin},1",
        f"Style: Hook,{args.font},66,&H00000000,&H00000000,{_bgr(args.hook_bg)},&H00000000,0,0,0,0,"
        f"100,100,0,0,3,22,0,8,90,90,250,1",
        f"Style: Credit,{args.font},40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,"
        f"100,100,1,0,1,3,1,2,60,60,64,1",
        f"Style: Meme,{args.font},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,0,0,0,0,"
        f"100,100,1,0,1,6,3,5,40,40,40,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    def ev(a, b, style, text, layer=0):
        lines.append(f"Dialogue: {layer},{_ass_time(a)},{_ass_time(b)},{style},,0,0,0,,{text}")

    def at(x, y, an=5):
        return f"{{\\an{an}\\pos({x},{y})}}"

    if not args.no_captions:
        emphasis = {re.sub(r"\W", "", e.lower()) for e in clip.emphasis}
        chunks = chunk_words(words, args.words_per_line)
        for ci, ch in enumerate(chunks):
            nxt_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else dur
            ch_end = min(nxt_start, ch[-1].end + 0.6)
            toks = []
            for w in ch:
                t = _clean(w.text)
                if st != "minimal":
                    t = re.sub(r"[.,;:]+$", "", t)
                toks.append(t.upper() if args.uppercase else t)
            pos = _layout_pos(layout, ch[0].start, face_win, "cap")
            if layout == "split" and intro and ch[0].start < intro:   # under the title box
                pos = (540, TOP + 250)
            lead = at(*pos) if pos else ""
            for k, w in enumerate(ch):
                a = ch[0].start if k == 0 else w.start
                b = ch[k + 1].start if k + 1 < len(ch) else ch_end
                if b - a < 0.02:
                    continue
                parts = []
                for m, t in enumerate(toks):
                    key = re.sub(r"\W", "", ch[m].text.lower())
                    if m == k and st != "minimal":
                        parts.append(f"{{\\c{hi}\\fscx112\\fscy112}}{t}{{\\r}}")
                    elif key in emphasis:
                        parts.append(f"{{\\c{emph}}}{t}{{\\r}}")
                    else:
                        parts.append(t)
                pop = "{\\fscx88\\fscy88\\t(0,90,\\fscx100\\fscy100)}" if k == 0 else ""
                ev(a, b, "Cap", lead + pop + " ".join(parts))

    if clip.hook and not args.no_hook:
        shown = intro + 0.8 if intro else args.hook_seconds
        lead = at(540, TOP) if layout == "split" else ""
        if layout == "band":     # in the bar above, or at the picture's top under a logo
            lead = at(540, BAND_TOP + 110) if getattr(args, "logo", "") else at(540, BAND_TOP // 2)
        ev(0.0, min(max(shown, 1.0), dur), "Hook",
           lead + "{\\fad(120,250)}" + _wrap(_clean(clip.hook.upper()), 22), layer=2)
    for b in beats:
        a = b["at"]
        long = b["kind"] in ("sad", "wholesome", "awkward")
        e = min(dur - 0.1, a + (2.2 if long else 1.3))
        if e - a < 0.4:
            continue
        x, y = _layout_pos(layout, a + 0.05, face_win, "meme") or (540, 640)
        big = b["kind"] in ("overreact", "hype")
        col = MEME_COLOR.get(b["kind"])
        text = _clean(b["text"])
        # keep long text inside the frame: estimate its width (measured ~0.44 em per
        # lowercase character in this font, 0.5 leaves room), shrink if still too wide
        size = 118 if big else 80
        w = len(text) * size * (0.62 if text.isupper() else 0.5)
        if w > 1000:
            size, w = int(size * 1000 / w), 1000
        x = int(min(max(x, 40 + w / 2), 1040 - w / 2))
        style = (f"{{\\an5\\pos({x},{y})\\frz{-4 if big else 6}"
                 + (f"\\c{_bgr(col)}" if col else "") + f"\\fs{size}"
                 + "\\fscx70\\fscy70\\t(0,130,\\fscx100\\fscy100)\\fad(0,220)}")
        ev(a, e, "Meme", style + text, layer=3)
    if credit:
        ev(0.0, dur, "Credit", _clean(credit), layer=1)
    return "\n".join(lines) + "\n"


def write_srt(words: list[Word], path: Path, max_words: int = 7) -> None:
    def ts(t):
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    out = []
    for i, ch in enumerate(chunk_words(words, max_words, 42), 1):
        out.append(f"{i}\n{ts(ch[0].start)} --> {ts(ch[-1].end)}\n{' '.join(w.text for w in ch)}\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------ punch-ins

def punch_times(words: list[Word], clip: Clip, loud: np.ndarray | None, dur: float,
                hype: list[str]) -> list[float]:
    emph = {re.sub(r"\W", "", e.lower()) for e in clip.emphasis}
    cands = [w.start for w in words if re.sub(r"\W", "", w.text.lower()) in emph]
    if not cands:
        cands = [w.start for w in words
                 if any(re.sub(r"\W", "", w.text.lower()) == h for h in hype)]
    if not cands and loud is not None and len(loud) > 4:
        z = (loud - loud.mean()) / (loud.std() + 1e-9)
        cands = [float(i) for i in np.argsort(-z)[:6] if z[i] > 1.5]
    out: list[float] = []
    for t in sorted(cands):
        if 2.5 < t < dur - 1.5 and (not out or t - out[-1] >= 4.0):
            out.append(t)
    return out[:6]


# ------------------------------------------------------------------ render

_GRAPH_OPT: str | None = None


def _graph_option() -> str:
    """The option that reads a filtergraph from a file: -/filter_complex on
    ffmpeg 7+, -filter_complex_script on older builds (e.g. Ubuntu's 6.x)."""
    global _GRAPH_OPT
    if _GRAPH_OPT is None:
        try:
            head = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True,
                                  text=True, errors="replace").stdout.split("\n")[0]
            m = re.search(r"version n?(\d+)\.", head)
            new = bool(m) and int(m.group(1)) >= 7
        except OSError:
            new = True
        _GRAPH_OPT = "-/filter_complex" if new else "-filter_complex_script"
    return _GRAPH_OPT


def ff_path(p) -> str:
    """A file path as an ffmpeg filter option value (unquoted).
    ffmpeg unescapes twice: once for the filter's option list (: ' \\ are
    special), then once for the filtergraph ([ ] , ; ' \\ are special).
    Windows paths need this for the drive colon, e.g. C:/Users/..."""
    s = str(p).replace("\\", "/")
    s = re.sub(r"([\\':])", r"\\\1", s)
    return re.sub(r"([\\'\[\],;])", r"\\\1", s)

VO_DELAY = 0.15        # narration starts this long after the clip
INTRO_TAIL = 0.45      # footage after the narration ends, before the clip starts


def _words_between(words: list[Word], a: float, b: float, shift: float) -> list[Word]:
    """Words spoken inside [a, b], moved so that a lands on `shift`."""
    return [Word(max(w.start, a) - a + shift, min(w.end, b) - a + shift, w.text)
            for w in words if w.end > a and w.start < b]


def _spoken_words(text: str, a: float, b: float) -> list[Word]:
    """Narration words spread over [a, b] by length (Kokoro gives no word times here)."""
    ws = text.split()
    total = sum(len(w) + 1 for w in ws) or 1
    out, t = [], a
    for w in ws:
        d = (b - a) * (len(w) + 1) / total
        out.append(Word(t, t + d, w))
        t += d
    return out


def _bleep(inp: str, out: str, iv: list[tuple[float, float]], dur: float, tag: str) -> str:
    """Mute [inp] during iv and put a 1 kHz beep there instead."""
    if not iv:
        return f"[{inp}]aformat=channel_layouts=stereo[{out}]"
    on = "+".join(f"between(t\\,{a:.3f}\\,{b:.3f})" for a, b in iv)
    return (f"[{inp}]aformat=channel_layouts=stereo,volume=0:enable='{on}'[{tag}m];"
            f"sine=frequency=1000:sample_rate=48000:duration={dur + 0.5:.3f},"
            f"aformat=channel_layouts=stereo,volume=1.6,volume=0:enable='not({on})'[{tag}s];"
            f"[{tag}m][{tag}s]amix=inputs=2:duration=first:normalize=0[{out}]")


def _intro_window(clip: Clip, loud_all, length: float) -> float:
    """Start of the footage under the narration: the clip's biggest reaction (a scream
    or shock beat), else its best moment (the hook) centred on its loudest second.
    Kept inside the clip, which is checked for music and unsafe content."""
    a, b = (clip.hook_start, clip.hook_end) if clip.has_hook_first else (clip.start, clip.end)
    peak = (a + b) / 2
    rank = {"overreact": 3, "hype": 3, "shocked": 2}
    big = sorted((b_ for b_ in clip.beats if b_["kind"] in rank),
                 key=lambda b_: (-rank[b_["kind"]] - (1 if b_.get("face") else 0), b_["t"]))
    if big:
        return float(min(max(big[0]["t"] + 0.6 - 0.5 * length, clip.start),
                         max(clip.start, clip.end - length)))
    if loud_all is not None:
        seg = loud_all[int(a):int(np.ceil(b))]
        if len(seg):
            peak = int(a) + int(np.argmax(seg)) + 0.5
    lo, hi = clip.start, max(clip.start, clip.end - length)
    return float(min(max(peak - 0.55 * length, lo), hi))


# ------------------------------------------------------------------ split screen

def split_filter(src_w: int, src_h: int, cam: dict, face_x: float, inp: str, out: str,
                 face_win=(), divider: str = "FFD60A") -> str:
    """Facecam on top (1080x768), gameplay below (1080x1152); during face_win
    (input time) the face fills the whole screen."""
    cx0, cy0, cw0, ch0 = cam["x"], cam["y"], cam["w"], cam["h"]
    face_px = cx0 + face_x * cw0
    # top panel: the cam cropped to the panel's shape around the face
    tw = min(cw0, int(ch0 * W / TOP) // 2 * 2)
    th = ch0 if tw < cw0 else min(ch0, int(cw0 * TOP / W) // 2 * 2)
    tx = int(min(max(face_px - tw / 2, cx0), cx0 + cw0 - tw))
    ty = cy0 + (ch0 - th) // 2
    # bottom panel: the game, moved off the cam if they overlap
    gw = min(src_w, int(src_h * W / (H - TOP)) // 2 * 2)
    gx = (src_w - gw) // 2
    if cx0 < gx + gw and cx0 + cw0 > gx:
        gx = (min(src_w - gw, cx0 + cw0) if cx0 + cw0 / 2 < src_w / 2
              else max(0, cx0 - gw))
    n = 2 + len(face_win)
    parts = [f"[{inp}]split={n}[{out}a][{out}b]" + "".join(f"[{out}c{k}]"
                                                             for k in range(len(face_win))),
             f"[{out}a]crop={tw}:{th}:{tx}:{ty},scale={W}:{TOP}:flags=lanczos,"
             f"unsharp=5:5:0.5[{out}t]",
             f"[{out}b]crop={gw}:{src_h}:{gx}:0,scale={W}:{H - TOP}:flags=lanczos[{out}g]",
             f"[{out}t][{out}g]vstack=inputs=2,drawbox=x=0:y={TOP - 3}:w={W}:h=6:"
             f"color=0x{divider}:t=fill,setsar=1" + (f"[{out}s]" if face_win else f"[{out}]")]
    if face_win:
        # the face is only made for its own seconds (an 8x upscale is costly)
        fh = ch0
        fw = min(cw0, int(fh * 9 / 16) // 2 * 2)
        fx = int(min(max(face_px - fw / 2, cx0), cx0 + cw0 - fw))
        cur = f"{out}s"
        for k, (a, b) in enumerate(face_win):
            parts.append(f"[{out}c{k}]trim=start={a:.3f}:end={b:.3f},crop={fw}:{fh}:{fx}:{cy0},"
                         f"scale={W}:{H}:flags=lanczos,unsharp=5:5:0.9,setsar=1[{out}f{k}]")
            nxt = out if k == len(face_win) - 1 else f"{out}o{k}"
            parts.append(f"[{cur}][{out}f{k}]overlay=0:0:eof_action=pass[{nxt}]")
            cur = nxt
    return ";".join(parts)


# ------------------------------------------------------------------ effects

def _bump(t0: float, rise: float, hold: float, fall: float, peak: float) -> str:
    """`peak` from t0+rise to t0+rise+hold, linear ramps either side, 0 elsewhere
    (zoompan input time `it`)."""
    rise, fall = max(rise, 0.001), max(fall, 0.001)
    return (f"{peak:.4f}*clip((it-{t0:.3f})/{rise:.3f}\\,0\\,1)"
            f"*clip(({t0 + rise + hold + fall:.3f}-it)/{fall:.3f}\\,0\\,1)")


def _shake(t0: float, amp: float, d: float, w: float) -> str:
    return (f"{amp:.1f}*exp(-(it-{t0:.3f})*{4.0 / d:.2f})*sin((it-{t0:.3f})*{w:.1f})"
            f"*between(it\\,{t0:.3f}\\,{t0 + d:.3f})")


SFX_OF = {"shocked": "boom", "overreact": "boom", "hype": "boom", "confused": "boing",
          "awkward": "crickets", "wholesome": "chime"}
SFX_VOL = {"boom": 0.55, "whoosh": 0.35, "chime": 0.35, "crickets": 0.3, "boing": 0.4}


def effects_plan(beats: list[dict], layout: str, dur: float):
    """zoom terms, shake terms (x, y), grade windows, flash times and sound effects
    for the beats (output time)."""
    zoom, sx, sy, grades, flashes, sounds = [], [], [], [], [], []
    for b in beats:
        a, u, k = b["at"], max(b["until"], b["at"] + 0.5), b["kind"]
        if k == "shocked":
            zoom.append(_bump(a, 0.067, 0.7, 0.3, 0.18))
            sx.append(_shake(a, 10, 0.35, 71))
            sy.append(_shake(a, 8, 0.35, 53))
            flashes.append(a)
        elif k in ("overreact", "hype"):
            if k == "hype":
                grades.append(("hype", a, min(u, a + 2.5)))
            if layout == "split" and (k == "overreact" or b.get("face")):
                # the cut to the face already zooms in
                zoom.append(_bump(a, 0.001, 0.0, 0.14, 0.08))
            else:
                zoom.append(_bump(a, 0.067, max(0.3, min(u - a, 2.0) - 0.4), 0.35,
                                  0.25 if k == "overreact" else 0.15))
            zoom.append(_bump(a, 0.001, 0.45, 0.1, 0.05))      # room for the shake
            sx.append(_shake(a, 24, 0.45, 67))
            sy.append(_shake(a, 18, 0.45, 49))
            flashes.append(a)
        elif k in ("laugh", "confused"):
            zoom.append(_bump(a, 0.35, 0.9, 0.4, 0.10))
        elif k == "awkward":
            zoom.append(_bump(a, 2.0, max(0.0, u - a - 2.0), 0.5, 0.15))
        elif k == "sad":
            zoom.append(_bump(a, 4.0, max(0.0, u - a - 4.0), 0.6, 0.08))
            grades.append(("sad", a, u))
        elif k == "wholesome":
            zoom.append(_bump(a, 3.5, max(0.0, u - a - 3.5), 0.6, 0.06))
            grades.append(("wholesome", a, u))
        if k in SFX_OF and a < dur - 0.3:
            sounds.append((a + (0.3 if k == "awkward" else 0.0), SFX_OF[k]))
    return zoom, sx, sy, grades, flashes, sounds


def _grade_filters(grades) -> list[str]:
    out = []
    for kind, a, b in grades:
        en = f"enable='between(t\\,{a:.3f}\\,{b:.3f})'"
        if kind == "sad":
            out += [f"hue=s=0:{en}", f"vignette=angle=PI/4:{en}"]
        elif kind == "hype":
            out += [f"eq=saturation=1.3:contrast=1.08:{en}"]
        elif kind == "wholesome":
            out += [f"colorbalance=rs=0.08:gs=0.02:bs=-0.07:rm=0.05:bm=-0.04:{en}",
                    f"eq=saturation=1.12:{en}", f"vignette=angle=PI/6:{en}"]
    return out


# ------------------------------------------------------------------ render

def render_clip(source, clip: Clip, words: list[Word], out: Path, credit: str,
                loud_all: np.ndarray | None, hype: list[str], args, lang: str = "en",
                facecam: dict | None = None) -> dict:
    """[narration over muted footage of the best moment] -> the clip from its start,
    in split screen when the stream has a facecam, with reaction effects on its beats."""
    from . import safety
    main_len = clip.duration
    vo = None
    if args.hook_first and not args.no_voiceover:
        from . import voiceover
        vo = voiceover.prepare(clip, out, args, lang)
    intro = T = 0.0
    bg_start = None
    if vo:
        intro = vo["dur"] + VO_DELAY + INTRO_TAIL
        T = min(args.transition_seconds, 0.5)
        bg_start = _intro_window(clip, loud_all, intro)
    main_at = intro - T if vo else 0.0
    dur = main_at + main_len

    # layout: split screen when the facecam is on screen in this clip
    layout, holds, coverage, cam, cam_fx = args.layout, [], 0.0, None, 0.5
    vertical_src = source.height / max(1, source.width) >= 1.7
    if facecam and layout in ("auto", "split") and not vertical_src:
        from . import facecam as facecam_mod
        seen, track = facecam_mod.visible_in(source.video, facecam, clip.start, main_len)
        if seen:
            layout, cam = "split", facecam
            cam_fx = float(np.median([x for _, x in track])) if track else 0.5
            coverage = round(len(track) / 6, 2)
        else:
            log("    facecam hidden in this clip (full-screen scene): whole frame instead")
            layout = "blur"
    if layout == "split" and cam is None:
        layout = "auto"
    area = None
    if layout in ("fill", "band") and not vertical_src:
        area = active_area(source.video, clip.start, main_len, source.width, source.height)
        if area[1] < source.height:
            log(f"    cinematic bars cut off: picture is {source.width}x{area[1]}")
        fh, fw = fill_size(area[1], layout)
        plan = plan_fill(source.video, clip.start, main_len, source.width, area[0], fh, fw)
        coverage = plan["fit"]
        if plan["fit"] < FILL_MIN_FIT:
            # faces too far apart for a 9:16 window: show the whole frame rather than
            # cut someone off (no zooming in and out within a clip)
            log(f"    faces don't fit the frame in {1 - plan['fit']:.0%} of the clip: "
                "whole frame on a blurred background instead")
            layout, area = "blur", None
        else:
            holds = plan["path"]
            log(f"    {layout} camera: {plan['cuts']} shot changes, {len(holds)} framing points")
    elif layout in ("fill", "band"):
        layout = "blur"
    if layout in ("auto", "face") and not vertical_src:
        samples = track_faces(source.video, clip.start, main_len, source.width, source.height)
        coverage = sum(1 for _, x in samples if x is not None) / max(1, len(samples))
        holds = camera_holds(samples) if coverage >= 0.3 else []
        if layout == "auto":
            layout = "face" if holds else "blur"
        elif not holds:
            log("    no faces found, using blurred background instead")
            layout = "blur"

    # reaction beats in output time; overreactions cut to the face (split screen only)
    fx = []
    if not args.no_effects:
        for b in clip.beats:
            if clip.start + 0.3 <= b["t"] < clip.end - 0.5:
                fx.append({**b, "at": b["t"] - clip.start + main_at,
                           "until": min(b["end"], clip.end - 0.2) - clip.start + main_at})
    face_in = []                                   # main input time
    if layout == "split":
        for b in fx:
            if b["kind"] == "overreact" or b.get("face"):
                a = b["t"] - clip.start
                e = max(a + 1.5, min(b["end"], clip.end) - clip.start)
                if face_in and a <= face_in[-1][1] + 1.5:
                    face_in[-1] = (face_in[-1][0], e)
                else:
                    face_in.append((a, e))
    face_out = [(a + main_at, b + main_at) for a, b in face_in]

    cw = ((_spoken_words(vo["text"], VO_DELAY, VO_DELAY + vo["dur"]) if vo else [])
          + _words_between(words, clip.start, clip.end, main_at))
    beep_h = beep_m = []
    if not args.no_bleep:
        beep_m = safety.bleep_intervals(_words_between(words, clip.start, clip.end, 0.0))
        if vo:
            beep_h = safety.bleep_intervals(
                _words_between(words, bg_start, bg_start + intro, 0.0))
        cw = safety.censor_words(cw)

    ass_path = out.with_suffix(".ass")
    ass_path.write_text(build_ass(cw, dur, clip, credit, args, intro if vo else 0.0, layout,
                                  face_out, fx), encoding="utf-8")
    write_srt(cw, out.with_suffix(".srt"))

    def compose(inp: str, label: str, hl, face_win=()):
        if layout == "split":
            return split_filter(source.width, source.height, cam, cam_fx, inp, label, face_win,
                                args.highlight.lstrip("#"))
        return reframe_filter(layout, source.width, source.height, hl, inp, label, area)

    inputs: list[str] = []
    chain: list[str] = []
    if vo:
        inputs += ["-ss", f"{bg_start:.3f}", "-t", f"{intro:.3f}", "-i", str(source.video)]
        inputs += ["-ss", f"{clip.start:.3f}", "-t", f"{main_len:.3f}", "-i", str(source.video)]
        inputs += ["-i", str(vo["wav"])]
        chain.append(compose("0:v", "rh",
                             (shift_path if layout in ("fill", "band") and holds else shift_holds)(
                                 holds, bg_start - clip.start, intro)))
        chain.append(compose("1:v", "rm", holds, face_in))
        norm = f"fps={FPS},format=yuv420p,settb=AVTB"
        chain.append(f"[rh]{norm}[vh];[rm]{norm}[vm]")
        chain.append(f"[vh][vm]xfade=transition={args.transition}:duration={T:.3f}"
                     f":offset={main_at:.3f}[rf]")
        chain.append(_bleep("0:a", "a0", beep_h, intro, "bh"))
        chain.append(f"[a0]aresample=48000,volume={args.vo_volume}[ahd];"
                     f"[2:a]aresample=48000,aformat=channel_layouts=stereo,"
                     f"highpass=f=90,equalizer=f=3200:t=q:w=1.2:g=4,"
                     f"acompressor=threshold=0.1:ratio=3:attack=5:release=80:makeup=2,"
                     f"adelay={int(VO_DELAY * 1000)}:all=1,volume=1.1[vo];"
                     f"[ahd][vo]amix=inputs=2:duration=first:normalize=0[ah]")
        chain.append(_bleep("1:a", "a1", beep_m, main_len, "bm"))
        chain.append(f"[a1]aresample=48000[am];"
                     f"[ah][am]acrossfade=d={T:.3f}:c1=tri:c2=tri[ax]")
        nxt = 3
    else:
        inputs += ["-ss", f"{clip.start:.3f}", "-t", f"{main_len:.3f}", "-i", str(source.video)]
        chain.append(compose("0:v", "rf", holds, face_in))
        chain.append(_bleep("0:a", "ax", beep_m, main_len, "bm"))
        nxt = 1

    zoom, sx, sy, grades, flashes, sounds = effects_plan(fx, layout, dur)
    if vo:
        zoom.append(_bump(0.0, intro, 0.0, T, 0.06))          # slow push under the narration
        sounds.append((max(0.0, main_at - 0.2), "whoosh"))
    # sound effects (synthesized), mixed under the voice
    audio_in = "ax"
    if sounds:
        from . import sfx as sfx_mod
        folder = Path(args.cache_dir or Path(args.outdir) / ".cache") / "sfx"
        mix = []
        for k, (t, kind) in enumerate(sounds):
            inputs += ["-i", str(sfx_mod.path(kind, folder))]
            chain.append(f"[{nxt + k}:a]aresample=48000,aformat=channel_layouts=stereo,"
                         f"volume={SFX_VOL[kind]},adelay={int(t * 1000)}:all=1[sx{k}]")
            mix.append(f"[sx{k}]")
        chain.append(f"[ax]{''.join(mix)}amix=inputs={len(mix) + 1}:duration=first:"
                     f"normalize=0[axm]")
        audio_in = "axm"

    vf = [f"fps={FPS}"]
    loud = None
    if loud_all is not None:
        loud = loud_all[int(clip.start):int(np.ceil(clip.end))]
        if vo:
            loud = np.concatenate([np.full(int(np.ceil(main_at)), float(np.median(loud))
                                           if len(loud) else -40.0), loud])
    punches = [] if args.no_zoom else [
        t for t in punch_times(cw, clip, loud, dur, hype)
        if t > main_at + 1.0 and all(abs(t - b["at"]) > 2.5 for b in fx)]
    if args.no_zoom:
        zoom = []
    zoom += [_bump(t - 0.05, 0.25, 0.9, 0.35, args.zoom_amount) for t in punches]
    if zoom or sx:
        z = "+".join(zoom) if zoom else "0"
        xs = "+".join(sx) if sx else "0"
        ys = "+".join(sy) if sy else "0"
        vf.append(f"zoompan=z='1+{z}':"
                  f"x='clip(iw/2-(iw/zoom/2)+{xs}\\,0\\,iw-iw/zoom)':"
                  f"y='clip(ih/2-(ih/zoom/2)+{ys}\\,0\\,ih-ih/zoom)':"
                  f"d=1:s={W}x{H}:fps={FPS}")
    vf += _grade_filters(grades)
    for t in flashes:
        vf.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.6:t=fill:"
                  f"enable='between(t\\,{t:.3f}\\,{t + 0.067:.3f})'")
    src_v = "rf"
    logo = getattr(args, "logo", "") or ""
    if logo:
        # the logo: centred in the bar above the picture (band), else at the top
        n_logo = sum(1 for a in inputs if a == "-i")
        inputs += ["-i", str(logo)]
        bw, bh, cy = (860, 300, BAND_TOP // 2) if layout == "band" else (560, 190, 150)
        chain.append(f"[rf]{','.join(vf)}[rpre]")
        chain.append(f"[{n_logo}:v]format=rgba,scale={bw}:{bh}:force_original_aspect_ratio="
                     f"decrease:flags=lanczos[logo]")
        chain.append(f"[rpre][logo]overlay=x=(W-w)/2:y={cy}-h/2:eof_action=repeat[rl]")
        src_v, vf = "rl", []
    vf.append(f"ass={ff_path(ass_path)}:fontsdir={ff_path(FONTS_DIR)}")
    fades = f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(0, dur - 0.35):.3f}:d=0.35"
    if args.no_progress:
        chain.append(f"[{src_v}]" + ",".join(vf + [fades]) + "[v]")
    else:
        # progress bar: a strip sliding in from the left. (drawbox's w='iw*t/..' is not
        # evaluated per frame, and ffmpeg 9 rejects it outright; overlay's x is.)
        chain.append(f"[{src_v}]" + ",".join(vf) + "[vb]")
        chain.append(f"color=c={args.highlight}@0.9:s={W}x12:r={FPS},format=yuva420p[pbar]")
        chain.append(f"[vb][pbar]overlay=x='-w+W*t/{dur:.3f}':y=H-12:shortest=1,{fades}[v]")
    af = (f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.15,"
          f"afade=t=out:st={max(0, dur - 0.35):.3f}:d=0.35,aresample=48000")
    chain.append(f"[{audio_in}]{af}[a]")

    part = out.with_name(out.stem + ".part.mp4")
    graph = out.with_suffix(".graph.txt")
    graph.write_text(";\n".join(chain), encoding="utf-8")
    cmd = (["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + inputs +
           [_graph_option(), str(graph), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(part)])
    # written under another name first: a run stopped half-way never leaves a broken
    # clip under the real name (--resume trusts files with the real name)
    run(cmd, verbose=args.verbose)
    os.replace(part, out)
    graph.unlink(missing_ok=True)
    if not args.keep_ass:
        ass_path.unlink(missing_ok=True)
    if vo:
        vo["wav"].unlink(missing_ok=True)
    return {"layout": layout, "face_coverage": round(coverage, 2), "punch_ins": punches,
            "duration_out": round(dur, 2),
            "hook_first": ({"start": round(bg_start, 2), "end": round(bg_start + intro, 2),
                            "length": round(intro, 2), "lead": 0.0, "under_narration": True,
                            "transition": args.transition} if vo else None),
            "beats": [{k: b.get(k) for k in ("t", "end", "kind", "text", "face")} for b in fx],
            "face_cuts": [[round(a, 2), round(b, 2)] for a, b in face_out],
            "sfx": [k for _, k in sounds],
            "bleeps": len(beep_h) + len(beep_m),
            "voiceover": ({"text": vo["text"], "voice": args.vo_voice,
                           "length": round(vo["dur"], 2)} if vo else None)}
