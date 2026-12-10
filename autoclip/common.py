"""Shared helpers and data types."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field


def log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def need(binary: str) -> None:
    if not shutil.which(binary):
        die(f"'{binary}' not found on PATH. Install it first.")


def run(cmd: list[str], verbose: bool = False) -> str:
    """Run a command; raise RuntimeError with the tail of stderr on failure."""
    if verbose:
        log("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{r.stderr[-3000:]}")
    return r.stdout


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def slugify(s: str, maxlen: int = 50) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE).strip().lower()
    s = re.sub(r"[\s_-]+", "_", s)
    return s[:maxlen].rstrip("_") or "clip"


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Sentence:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str = ""
    reason: str = ""
    score: int = 0
    description: str = ""
    hashtags: list[str] = field(default_factory=list)
    emphasis: list[str] = field(default_factory=list)
    file: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start
