"""Write clips.json, per-clip caption text, and a report.html preview page."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .common import fmt_time


def write_outputs(outdir: Path, source, clips, rights: dict, extra: list[dict]) -> Path:
    data = {
        "source": {"title": source.title, "channel": source.channel, "url": source.url,
                   "duration": source.duration, "license": source.license},
        "rights": rights,
        "clips": [],
    }
    for c, ex in zip(clips, extra):
        caption = c.description or c.title
        post = "\n\n".join(x for x in [caption, " ".join(c.hashtags), rights.get("attribution")] if x)
        Path(c.file).with_suffix(".txt").write_text(f"{c.title}\n\n{post}\n", encoding="utf-8")
        data["clips"].append({
            "file": Path(c.file).name, "title": c.title, "hook": c.hook, "score": c.score,
            "start": round(c.start, 2), "end": round(c.end, 2),
            "duration": round(c.duration, 1), "reason": c.reason,
            "description": c.description, "hashtags": c.hashtags, "post_text": post, **ex})
    (outdir / "clips.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    e = html.escape
    warn_cls = {"unverified": "bad", "cc-by": "ok", "permitted": "ok", "local": "info"}.get(
        rights["status"], "info")
    cards = []
    for c in data["clips"]:
        tags = " ".join(e(h) for h in c["hashtags"])
        cards.append(f"""
<article>
  <video src="{e(c['file'])}#t=1" controls preload="metadata" playsinline></video>
  <div class="meta">
    <div class="row"><span class="score">{c['score']}</span>
      <span class="time">{fmt_time(c['start'])}-{fmt_time(c['end'])} · {c['duration']:.0f}s · {e(c['layout'])}</span></div>
    <h2>{e(c['title'])}</h2>
    <p class="reason">{e(c['reason'])}</p>
    <p class="tags">{tags}</p>
    <textarea readonly rows="4">{e(c['post_text'])}</textarea>
    <a href="{e(c['file'])}" download>Download MP4</a>
  </div>
</article>""")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clips: {e(source.title)}</title>
<style>
:root {{ color-scheme: dark; --bg:#0f1115; --card:#181b22; --mute:#9aa3b2; --acc:#ffd60a; }}
* {{ box-sizing:border-box }}
body {{ margin:0; font:15px/1.5 system-ui,sans-serif; background:var(--bg); color:#e9edf3; }}
header {{ padding:24px 28px 8px }}
h1 {{ font-size:22px; margin:0 0 4px }}
.src {{ color:var(--mute) }}
.banner {{ margin:16px 28px; padding:12px 16px; border-radius:10px; }}
.banner.bad {{ background:#3a1d1d; border:1px solid #a33 }}
.banner.ok {{ background:#173323; border:1px solid #2f8a55 }}
.banner.info {{ background:#1c2533; border:1px solid #3b5f8f }}
main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:20px; padding:8px 28px 40px }}
article {{ background:var(--card); border-radius:14px; overflow:hidden; display:flex; flex-direction:column }}
video {{ width:100%; aspect-ratio:9/16; background:#000; display:block }}
.meta {{ padding:12px 14px 16px; display:flex; flex-direction:column; gap:6px }}
.row {{ display:flex; align-items:center; gap:10px }}
.score {{ background:var(--acc); color:#000; font-weight:800; border-radius:6px; padding:0 8px }}
.time, .reason {{ color:var(--mute); font-size:13px; margin:0 }}
h2 {{ font-size:16px; margin:2px 0 }}
.tags {{ color:#7cc4ff; margin:0; font-size:13px }}
textarea {{ width:100%; background:#0f1115; color:#cfd6e2; border:1px solid #2a2f3a; border-radius:8px; padding:8px; font:12px/1.4 system-ui; resize:vertical }}
a {{ color:var(--acc); font-weight:600 }}
</style></head><body>
<header><h1>{len(clips)} clips from “{e(source.title)}”</h1>
<div class="src">{' · '.join(x for x in [e(source.channel), fmt_time(source.duration), ('<a href="' + e(source.url) + '">source</a>') if source.url else ''] if x)}</div></header>
<div class="banner {warn_cls}"><b>Rights: {e(rights['label'])}.</b> {e(rights['detail'])}</div>
<main>{''.join(cards)}</main>
</body></html>"""
    path = outdir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
