"""Shared helpers and data types."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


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
    # the clip's strongest moment, played first as a teaser (absolute video times)
    hook_start: float | None = None
    hook_end: float | None = None
    commentary: str = ""                 # the clipper's own take, for the post caption
    voiceover: str = ""                  # narrator line spoken before the hook (Kokoro)
    mood: str = ""                       # funny / sad / awkward / confused / shocked
    mood_strength: float = 0.0
    replay: float = 0.0          # 0-1, YouTube 'Most replayed' strength inside the clip
    music: dict = field(default_factory=dict)
    # reaction beats inside the clip: [{"t", "end", "kind", "text"}] (video time)
    beats: list = field(default_factory=list)
    named_beats: list = field(default_factory=list)   # Claude's, before checking the audio

    @property
    def has_hook_first(self) -> bool:
        return self.hook_start is not None and self.hook_end is not None

    @property
    def hook_len(self) -> float:
        return (self.hook_end - self.hook_start) if self.has_hook_first else 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


def ant_config_dir() -> Path:
    """Where `ant auth login` keeps its OAuth sign-in (same rule as the Anthropic SDK):
    ANTHROPIC_CONFIG_DIR, else %APPDATA%\\Anthropic on Windows, else ~/.config/anthropic."""
    env = os.environ.get("ANTHROPIC_CONFIG_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        return (Path(appdata) if appdata else Path.home() / "AppData" / "Roaming") / "Anthropic"
    return Path.home() / ".config" / "anthropic"


def has_ant_signin() -> bool:
    cfg = ant_config_dir()
    return (cfg / "credentials").is_dir() and any((cfg / "credentials").iterdir())


def claude_code_exe() -> str | None:
    """The Claude Code CLI (`claude`), used to run Claude on the user's own Claude plan
    (counts against its 5-hour and weekly limits, no API billing). On Windows the npm
    shim is a .cmd file; return the real claude.exe so no cmd.exe quoting is involved."""
    env = os.environ.get("CLAUDE_CODE_CLI")
    if env and Path(env).is_file():
        return env
    found = shutil.which("claude")
    if not found:
        native = Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
        return str(native) if native.is_file() else None
    if os.name == "nt" and not found.lower().endswith(".exe"):
        exe = Path(found).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        return str(exe) if exe.is_file() else None
    return found


def claude_code_env() -> dict:
    """Environment for a standalone `claude` run: without variables of a Claude session
    this was started from and without any API key (which would switch it to API billing)."""
    return {k: v for k, v in os.environ.items()
            if not k.upper().startswith(("CLAUDE", "ANTHROPIC"))}


def claude_code_auth(exe: str) -> str:
    """How the `claude` CLI is logged in: "claude.ai" means a Claude subscription
    (Pro/Max/Team/Enterprise plan limits). Anything else (a Console/API login) is billed
    per token, so autoclip refuses it. Returns "" when unknown."""
    import json as _json
    try:
        r = subprocess.run([exe, "auth", "status"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=claude_code_env(), timeout=60)
        d = _json.loads(r.stdout)
    except Exception:
        return ""
    return str(d.get("authMethod") or "") if d.get("loggedIn") else ""
