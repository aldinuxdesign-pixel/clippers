"""Rights check: what are we allowed to do with this video?

This tool deliberately does NOT try to hide clips from YouTube Content ID or
other copyright systems (mirroring, pitch-shifting, noise overlays, etc.).
Instead it tells you what the source licence allows, keeps a list of channels
you have permission to clip, and credits the source on every clip.
"""
from __future__ import annotations

import json
from pathlib import Path

PERMISSIONS_FILE = "permissions.json"


def load_permissions(path: Path) -> dict:
    """permissions.json: {"channels": {"<channel id or name>": "note on the permission"}}"""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"channels": {}}


def assess(source, perm_path: Path) -> dict:
    perms = load_permissions(perm_path).get("channels", {})
    lic = (source.license or "").lower()
    keys = {k.lower() for k in perms}
    allowed_note = perms.get(source.channel_id) or perms.get(source.channel) or next(
        (v for k, v in perms.items() if k.lower() in (source.channel.lower(), source.channel_id.lower())),
        None)

    if source.is_local:
        status, label = "local", "Your own file"
        detail = "Local file: make sure you own it or have permission to use it."
    elif allowed_note is not None or source.channel.lower() in keys:
        status, label = "permitted", "Permission on record"
        detail = f"Listed in {PERMISSIONS_FILE}: {allowed_note or 'permitted'}"
    elif "creative commons" in lic:
        status, label = "cc-by", "Creative Commons (CC BY)"
        detail = ("The uploader allows reuse with credit. Credit is added to every clip "
                  "and description.")
    else:
        status, label = "unverified", "Permission NOT verified"
        detail = ("Standard YouTube licence: the creator keeps all rights. Posting these clips "
                  "can lead to Content ID claims, demonetisation or copyright strikes unless "
                  "you have the creator's permission (e.g. their clipping program), or your "
                  "use is a genuine review/commentary that cites the source. Add the channel "
                  f"to {PERMISSIONS_FILE} once you have permission.")

    credit = ""
    if not source.is_local:
        credit = f"Source: {source.channel}" if source.channel else "Source: YouTube"
    attribution = ""
    if not source.is_local:
        attribution = f'Source: "{source.title}" by {source.channel or "unknown"} - {source.url}'
        if status == "cc-by":
            attribution += " (CC BY)"
    return {"status": status, "label": label, "detail": detail,
            "credit": credit, "attribution": attribution}
