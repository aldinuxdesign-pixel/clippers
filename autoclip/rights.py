"""Rights check and creator credit: what are we allowed to do with this video,
and how do we credit the creator?

This tool deliberately does NOT try to hide clips from YouTube Content ID or
other copyright systems (mirroring, pitch-shifting, noise overlays, etc.).
Instead it checks the licence, keeps a list of creators who allow clipping
(creators.json, e.g. their clipping-program rules), credits the creator with
name, @handle and a link to the original stream on every clip, and applies the
house rules below to every creator.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

CREATORS_FILE = "creators.json"
PERMISSIONS_FILE = "permissions.json"          # older format, still read

# Rules every clip must follow, for every creator (shown in the report and portal).
HOUSE_RULES = [
    ("credit", "Kredit kreator jelas di setiap klip: nama, @handle, dan link ke stream asli"),
    ("transform", "Ada editing, caption, dan komentar sendiri, bukan repost mentah"),
    ("music", "Tidak memakai konten yang berisi musik atau footage pihak ketiga"),
    ("takedown", "Klip langsung diturunkan kalau tim kreator meminta"),
]


# ------------------------------------------------------------------ creators

def load_creators(path: Path) -> list[dict]:
    """creators.json: {"creators": [{"name", "handle", "match": [...], "permission",
    "rules_url", "stream_url"}]}. Also reads the old permissions.json
    ({"channels": {"<id or name>": "note"}}) next to it."""
    out: list[dict] = []
    if path.exists():
        try:
            out += json.loads(path.read_text(encoding="utf-8")).get("creators", [])
        except (json.JSONDecodeError, AttributeError):
            pass
    old = path.with_name(PERMISSIONS_FILE)
    if old.exists():
        try:
            for k, note in json.loads(old.read_text(encoding="utf-8")).get("channels", {}).items():
                out.append({"name": k, "match": [k], "permission": note})
        except (json.JSONDecodeError, AttributeError):
            pass
    return out


def _norm(s: str) -> str:
    return re.sub(r"[\s@_.-]", "", (s or "").lower())


def find_creator(creators: list[dict], *keys: str) -> dict | None:
    want = {_norm(k) for k in keys if k}
    for c in creators:
        names = [c.get("name", ""), c.get("handle", "")] + list(c.get("match", []))
        if want & {_norm(n) for n in names if n}:
            return c
    return None


def youtube_id(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([\w-]{11})", url or "")
    return m.group(1) if m else None


def timestamp_url(url: str, seconds: float) -> str:
    """Link that opens the stream at the clip's moment (YouTube and Twitch)."""
    if not url:
        return ""
    s = max(0, int(seconds))
    u = urlparse(url)
    host = u.netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        q = [(k, v) for k, v in parse_qsl(u.query) if k != "t"] + [("t", f"{s}s")]
        return urlunparse(u._replace(query=urlencode(q)))
    if "twitch.tv" in host and "/videos/" in u.path:
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        q = [(k, v) for k, v in parse_qsl(u.query) if k != "t"] + [("t", f"{h}h{m}m{sec}s")]
        return urlunparse(u._replace(query=urlencode(q)))
    return url


def resolve_creator(source, args, creators: list[dict]) -> dict:
    """Who made this content, and where is the original stream?
    Priority: what the user typed > creators.json > the video's own metadata."""
    entry = find_creator(creators, getattr(args, "creator", "") or "",
                         getattr(args, "handle", "") or "",
                         source.channel_id, source.handle, source.channel)
    name = (getattr(args, "creator", "") or (entry or {}).get("name") or source.channel
            or "").strip()
    handle = (getattr(args, "handle", "") or (entry or {}).get("handle") or source.handle
              or "").strip()
    if handle and not handle.startswith("@"):
        handle = "@" + handle
    stream = (getattr(args, "stream_url", "") or (entry or {}).get("stream_url") or "").strip()
    notes = []
    from_source = not stream
    if from_source:
        stream = source.url
    # we only know the clip's moment if the stream link is the same video we cut from
    same_video = bool(stream) and (stream == source.url or bool(
        youtube_id(stream) and youtube_id(stream) == source.video_id))
    uploader_is_creator = not source.channel or bool(find_creator(
        [{"name": name, "handle": handle, "match": (entry or {}).get("match", [])}],
        source.channel_id, source.handle, source.channel))
    if not source.is_local and not uploader_is_creator:
        notes.append(f"Video ini diunggah oleh {source.channel or 'channel lain'}"
                     f"{' (' + source.handle + ')' if source.handle else ''}, bukan oleh "
                     f"{name or 'kreatornya'}. Pastikan ini bukan kompilasi yang menambah "
                     "editing/musik pihak lain, dan isi link stream asli.")
    if from_source and not uploader_is_creator:
        notes.append("Link stream asli belum diisi: sementara memakai link video sumber.")
    return {"name": name, "handle": handle, "stream_url": stream, "same_video": same_video,
            "stream_from_source": from_source, "uploader_is_creator": uploader_is_creator,
            "entry": entry, "notes": notes}


def credit_line(creator: dict) -> str:
    """On-screen credit, e.g. 'Credit: IShowSpeed (@IShowSpeed)'."""
    name, handle = creator.get("name", ""), creator.get("handle", "")
    if not name and not handle:
        return ""
    if name and handle:                      # both, even when they look alike
        return f"Credit: {name} ({handle})"
    return f"Credit: {handle or name}"


def credit_block(creator: dict, clip_start: float) -> str:
    """Credit lines for post captions: name, @handle and the original stream link."""
    lines = []
    who = " ".join(x for x in [creator.get("name"), f"({creator['handle']})"
                               if creator.get("handle") else ""] if x).strip()
    if who:
        lines.append(f"🎥 Credit: {who}")
    url = creator.get("stream_url", "")
    if url:
        if creator.get("same_video"):
            url = timestamp_url(url, clip_start)
        lines.append(f"📺 Full stream: {url}")
    return "\n".join(lines)


# ------------------------------------------------------------------ licence

def assess(source, creator: dict) -> dict:
    lic = (source.license or "").lower()
    entry = creator.get("entry") or {}
    note = entry.get("permission")

    if source.is_local and not note:
        status, label = "local", "Your own file"
        detail = "Local file: make sure you own it or have permission to use it."
    elif note:
        status, label = "permitted", "Permission on record"
        detail = f"{creator.get('name')}: {note}"
        if entry.get("rules_url"):
            detail += f" (rules: {entry['rules_url']})"
    elif "creative commons" in lic:
        status, label = "cc-by", "Creative Commons (CC BY)"
        detail = ("The uploader allows reuse with credit. Credit is added to every clip "
                  "and description.")
    else:
        status, label = "unverified", "Permission NOT verified"
        detail = ("Standard YouTube licence: the creator keeps all rights. Posting these clips "
                  "can lead to Content ID claims, demonetisation or copyright strikes unless "
                  "you have the creator's permission (e.g. their clipping program), or your "
                  "use is a genuine review/commentary that cites the source. Add the creator "
                  f"to {CREATORS_FILE} once you have permission.")

    attribution = ""
    if not source.is_local:
        attribution = f'Source: "{source.title}" by {source.channel or "unknown"} - {source.url}'
        if status == "cc-by":
            attribution += " (CC BY)"
    return {"status": status, "label": label, "detail": detail,
            "credit": credit_line(creator), "attribution": attribution,
            "creator": {k: v for k, v in creator.items() if k != "entry"},
            "rules_url": entry.get("rules_url", ""), "rules": [r for _, r in HOUSE_RULES]}
