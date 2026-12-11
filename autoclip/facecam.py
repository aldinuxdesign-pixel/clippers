"""Find the streamer's webcam box ("facecam") in a gameplay stream.

A facecam overlay sits at a fixed place for the whole stream while the game under
it keeps changing. So, over ~48 frames spread across the video:
  * a face that keeps showing up at the same spot = the streamer,
  * pixels that barely change around it = the cam's room background,
  * the box is the still region around that face, snapped to its border lines.

Result (source pixels): {"x", "y", "w", "h", "face_x", "face_y", "face_w"} or None
when the video has no cam overlay (IRL / full-cam videos use face tracking instead).
"""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import log

SW, SH, N = 960, 540, 48
VERSION = 1


def _frames(video: Path, times: list[float], w: int = SW, h: int = SH) -> np.ndarray:
    out = []
    for t in times:
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        if len(p.stdout) == w * h * 3:
            out.append(np.frombuffer(p.stdout, np.uint8).reshape(h, w, 3))
    return np.stack(out) if out else np.zeros((0, h, w, 3), np.uint8)


def _cascade():
    try:
        import cv2
        return cv2, cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except (ImportError, AttributeError):
        return None, None


def _snap(edge: np.ndarray, pos: int, inward: int, axis: int, span: tuple[int, int],
          size: int) -> int:
    """Move a box side to the cam's border: a straight line that runs along the whole
    side (overlay text under the cam is static too, but has no full-length line).
    `inward` is +1 for the left/top side, -1 for the right/bottom side."""
    a, b = span
    limit = edge.shape[0] if axis == 0 else edge.shape[1]
    if pos <= 2 or pos >= limit - 3:          # the cam touches the frame edge
        return 0 if pos <= 2 else limit - 1
    base = float(np.median(edge))
    best, best_v = pos, 0.0
    for p in range(pos - 6 * inward, pos + int(0.15 * size) * inward, inward):
        if not 0 <= p < limit:
            continue
        v = float(edge[p, a:b].mean()) if axis == 0 else float(edge[a:b, p].mean())
        if v > best_v:
            best, best_v = p, v
    return best if best_v > 3.0 * base + 4 else pos


def detect(video: Path, duration: float, workdir: Path, src_w: int, src_h: int) -> dict | None:
    cache = workdir / "facecam.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("version") == VERSION:
            return d.get("box")
    cv2, casc = _cascade()
    if casc is None or duration < 20 or not src_w or src_h / max(1, src_w) > 1.2:
        return None
    log("Looking for the streamer's facecam...")
    times = [duration * (0.04 + 0.92 * k / (N - 1)) for k in range(N)]
    F = _frames(video, times)
    box = None
    if len(F) >= 12:
        box = _find(F, cv2, casc)
    if box:
        seen = box.pop("seen_pct", 0)
        sx, sy = src_w / SW, src_h / SH
        box = {k: int(round(v * (sx if k in ("x", "w", "face_x", "face_w") else sy)))
               for k, v in box.items()}
        box["w"] -= box["w"] % 2
        box["h"] -= box["h"] % 2
        log(f"  facecam at x={box['x']} y={box['y']} {box['w']}x{box['h']} "
            f"(face seen in {seen}% of frames)")
    else:
        log("  no facecam overlay found")
    cache.write_text(json.dumps({"version": VERSION, "box": box}), encoding="utf-8")
    return box


def _find(F: np.ndarray, cv2, casc) -> dict | None:
    n = len(F)
    faces = []
    for i, f in enumerate(F):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in casc.detectMultiScale(g, 1.1, 5, minSize=(18, 18)):
            faces.append((i, x + w / 2, y + h / 2, w))
    if not faces:
        return None
    # the streamer: a face at (almost) the same spot in many frames
    bins = defaultdict(set)
    for i, cx, cy, w in faces:
        for dx in (0, 1):
            for dy in (0, 1):
                bins[(int(cx // 40) - dx, int(cy // 40) - dy)].add(i)
    (bx, by), frames_with = max(bins.items(), key=lambda kv: len(kv[1]))
    if len(frames_with) < 0.35 * n:
        return None
    near = np.array([(cx, cy, w) for i, cx, cy, w in faces
                     if bx * 40 - 20 <= cx < bx * 40 + 100 and by * 40 - 20 <= cy < by * 40 + 100])
    cx, cy, fw = (float(np.median(near[:, k])) for k in range(3))
    if fw > 0.2 * SW:                      # a face this big is a full-screen cam, not an overlay
        return None
    std = F.astype(np.float32).std(axis=0).mean(axis=2)
    thr = max(10.0, 0.45 * float(np.median(std)))
    still = (std < thr).astype(np.uint8)
    k = int(fw * 1.6) | 1
    still = cv2.morphologyEx(still, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # the face itself moves: count it as part of the box
    r = int(fw * 0.9)
    cv2.rectangle(still, (int(cx - r), int(cy - r)), (int(cx + r), int(cy + r)), 1, -1)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(still, connectivity=4)
    L = lab[int(cy), int(cx)]
    if L == 0:
        return None
    x, y, w, h = (int(v) for v in stats[L][:4])
    area = w * h / (SW * SH)
    if not (0.008 <= area <= 0.35) or not (0.6 <= w / max(1, h) <= 3.0) \
            or not (0.06 <= fw / w <= 0.6):
        return None
    gray = F.mean(axis=3).astype(np.float32)
    edge = np.median(np.stack([np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0),
                                        cv2.Sobel(g, cv2.CV_32F, 0, 1)) for g in gray]), axis=0)
    x0 = _snap(edge, x, +1, 1, (y, y + h), w)
    x1 = _snap(edge, x + w - 1, -1, 1, (y, y + h), w)
    y0 = _snap(edge, y, +1, 0, (x0, x1), h)
    y1 = _snap(edge, y + h - 1, -1, 0, (x0, x1), h)
    pad = 3                                # stay inside the cam's border line
    x0 = x0 + pad if x0 > 0 else 0
    y0 = y0 + pad if y0 > 0 else 0
    x1 = x1 - pad if x1 < SW - 1 else SW
    y1 = y1 - pad if y1 < SH - 1 else SH
    if x1 - x0 < 2 * fw or y1 - y0 < 2 * fw:
        return None
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "face_x": cx, "face_y": cy,
            "face_w": fw, "seen_pct": int(round(100 * len(frames_with) / n))}


def visible_in(video: Path, box: dict, start: float, dur: float,
               samples: int = 6) -> tuple[bool, list[tuple[float, float]]]:
    """Is the cam on screen during this clip (not hidden by a full-screen scene)?
    Also returns [(t, face x inside the box 0..1)] for framing the face."""
    cv2, casc = _cascade()
    if casc is None:
        return False, []
    w, h = box["w"], box["h"]
    times = [start + dur * (k + 0.5) / samples for k in range(samples)]
    hits, track = 0, []
    for t in times:
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf",
                            f"crop={w}:{h}:{box['x']}:{box['y']}", "-f", "rawvideo",
                            "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
        if len(p.stdout) != w * h:
            continue
        g = np.frombuffer(p.stdout, np.uint8).reshape(h, w)
        fs = casc.detectMultiScale(g, 1.1, 4, minSize=(max(16, w // 12),) * 2)
        if len(fs):
            x, y, fw, fh = max(fs, key=lambda r: r[2] * r[3])
            hits += 1
            track.append((t - start, (x + fw / 2) / w))
    return hits >= max(2, samples // 2), track
