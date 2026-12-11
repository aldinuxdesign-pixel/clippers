"""Write clips.json, per-clip post captions (YouTube, TikTok, Instagram), SRTs,
and a report.html preview page with the house-rules checklist."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from .common import fmt_time
from .rights import credit_block

YT_TITLE_MAX = 100


def _tag(s: str) -> str:
    t = re.sub(r"[^\w]", "", s.lower().replace("@", ""))
    return "#" + t if t and not t.isdigit() else ""


def hashtags(clip, creator: dict, source, limit: int = 5) -> list[str]:
    """The clip's own tags (from Claude) or: creator + the video's own top tags."""
    out: list[str] = []
    for t in [_tag(creator.get("handle") or creator.get("name") or "")] + list(clip.hashtags):
        t = _tag(t)
        if t and t not in out:
            out.append(t)
    for t in (source.tags or []):
        if len(out) >= limit:
            break
        t = _tag(t)
        if t and t not in out and 3 <= len(t) <= 25:
            out.append(t)
    return out[:limit]


def build_post(clip, rights: dict, source) -> dict:
    """Parts of the post caption, plus ready-to-paste text per platform."""
    creator = rights.get("creator", {})
    credit = credit_block(creator, clip.start)
    tags = hashtags(clip, creator, source)
    title = clip.title.strip()
    name = creator.get("name", "")
    yt_title = title if not name or name.lower() in title.lower() else f"{title} | {name}"
    if len(yt_title) > YT_TITLE_MAX:
        yt_title = title[:YT_TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
    parts = {"title": title, "yt_title": yt_title, "description": clip.description.strip(),
             "commentary": clip.commentary.strip(), "credit": credit, "hashtags": tags}
    return {"parts": parts, **compose(parts)}


def compose(p: dict) -> dict:
    """Same logic as the portal (portal/static/index.html composePosts)."""
    body = [x for x in [p.get("commentary"), p.get("description")] if x]
    tags = " ".join(p.get("hashtags", []))

    def join(*xs):
        return "\n\n".join(x for x in xs if x)
    return {
        "youtube_title": p["yt_title"],
        "youtube_description": join(*body, p["credit"], (tags + " #shorts").strip()),
        "tiktok": join(p["title"], *body, p["credit"], (tags + " #fyp").strip()),
        "instagram": join(p["title"], *body, p["credit"], (tags + " #reels").strip()),
    }


def compliance(clips, rights: dict, args, extra: list[dict]) -> list[dict]:
    """The house rules, checked: ok / warn / todo, with a short note each."""
    cr = rights.get("creator", {})
    n = len(clips)
    teasers = sum(1 for e in extra if e.get("hook_first"))
    with_comment = sum(1 for c in clips if c.commentary)
    narrated = sum(1 for e in extra if e.get("voiceover"))
    split = sum(1 for e in extra if e.get("layout") == "split")
    fx_n = sum(1 for e in extra if e.get("beats"))
    faces = sum(1 for e in extra if e.get("face_cuts"))
    music_checked = all(c.music.get("checked") for c in clips) if clips else False
    music_hits = [i + 1 for i, c in enumerate(clips) if c.music.get("seconds", 0) > 0]
    out = []
    credit_ok = bool(cr.get("handle")) and (args.no_credit or bool(rights.get("credit")))
    out.append({"rule": "credit", "status": "ok" if credit_ok else "warn",
                "note": ("Kredit (nama, @handle, link) ada di deskripsi; tidak tampil di video "
                         "(default). Kalau program clipper mewajibkan kredit di layar, nyalakan "
                         "--credit / centang Kredit kreator di video. "
                         if args.no_credit else
                         f"Di video: “{rights.get('credit')}”. " if rights.get("credit") else
                         "Kredit di video mati. ") +
                        ("" if cr.get("handle") else "@handle belum ada. ") +
                        ("Link stream asli ada di caption." if not cr.get("stream_from_source")
                         else "Caption memakai link video sumber (link stream asli belum diisi).")})
    if cr.get("stream_from_source") and not cr.get("uploader_is_creator"):
        out[-1]["status"] = "warn"
    out.append({"rule": "transform",
                "status": "ok" if (teasers and (with_comment == n or narrated == n)) else "todo",
                "note": f"Editing sendiri: narasi komentar (Kokoro) di atas cuplikan hook di "
                        f"{narrated}/{n} klip, caption per kata"
                        f"{'' if args.no_zoom else ', zoom'}"
                        + (f", split facecam di {split}/{n} klip" if split else "")
                        + (f", efek reaksi di {fx_n}/{n} klip" if fx_n else "")
                        + (f", full-face saat overreact di {faces}/{n} klip" if faces else "")
                        + f". Komentar: {with_comment}/{n} klip"
                        + ("" if with_comment == n else " (tulis komentarmu sendiri di portal)") + "."})
    score_ok = any(c.music.get("score_allowed") for c in clips)
    out.append({"rule": "music",
                "status": "ok" if music_checked and not music_hits else "warn",
                "note": ("Detektor musik: tidak ada musik di klip terpilih."
                         if music_checked and not music_hits else
                         f"⚠️ Potensi copyright: musik instrumental (score game) di klip "
                         f"{music_hits}. Lagu bervokal sudah dibuang, tapi score game tetap bisa "
                         "kena Content ID publisher. Cek di langkah 'Pemeriksaan' YouTube Studio "
                         "sebelum publish, atau pakai --no-score."
                         if music_hits and score_ok else
                         f"Musik terdeteksi sebentar di klip {music_hits}; dengarkan dulu."
                         if music_hits else
                         "Detektor musik tidak terpasang: dengarkan setiap klip.")
                        + " Footage pihak ketiga (TV, film, video kreator lain) tetap cek manual."})
    beeps = sum(e.get("bleeps", 0) for e in extra)
    safe_on = not getattr(args, "no_safety", False)
    out.append({"rule": "safety", "status": "ok" if safe_on and not args.no_bleep else "warn",
                "note": ("Momen dengan nudity atau narkoba (di layar atau di omongan) dibuang. "
                         if safe_on else "Filter nudity & narkoba MATI. ") +
                        (f"Kata kasar di-beep ({beeps}x) dan disensor di caption (f***)."
                         if not args.no_bleep else "Beep kata kasar MATI.")})
    out.append({"rule": "takedown", "status": "todo",
                "note": "Catat link tiap posting di portal supaya bisa langsung diturunkan "
                        "kalau tim kreator meminta."})
    return out


def music_flag(c: dict) -> str:
    m = c.get("music") or {}
    if not m.get("seconds"):
        return ""
    return (f'<p class="flag">⚠️ Musik {m["seconds"]} dtk di klip ini: potensi klaim '
            "copyright (Content ID). Cek sebelum publish.</p>")


def write_outputs(outdir: Path, source, clips, rights: dict, extra: list[dict], args,
                  lang: str = "") -> Path:
    checks = compliance(clips, rights, args, extra)
    data = {
        "source": {"title": source.title, "channel": source.channel, "url": source.url,
                   "duration": source.duration, "license": source.license,
                   "handle": source.handle},
        "rights": rights,
        "lang": lang,
        "compliance": checks,
        "clips": [],
    }
    for c, ex in zip(clips, extra):
        post = build_post(c, rights, source)
        txt = (f"=== YouTube Shorts ===\nTitle: {post['youtube_title']}\n\n"
               f"{post['youtube_description']}\n\n=== TikTok ===\n{post['tiktok']}\n\n"
               f"=== Instagram Reels ===\n{post['instagram']}\n")
        Path(c.file).with_suffix(".txt").write_text(txt, encoding="utf-8")
        data["clips"].append({
            "file": Path(c.file).name, "title": c.title, "hook": c.hook, "score": c.score,
            "start": round(c.start, 2), "end": round(c.end, 2),
            "duration": round(c.duration, 1), "reason": c.reason,
            "description": c.description, "commentary": c.commentary,
            "emphasis": c.emphasis, "voiceover_script": c.voiceover,
            "mood": c.mood, "mood_strength": round(c.mood_strength, 2),
            "replay": round(c.replay, 2),
            "hashtags": post["parts"]["hashtags"], "music": c.music,
            "post": post, "post_text": post["tiktok"], **ex})
    (outdir / "clips.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    e = html.escape
    warn_cls = {"unverified": "bad", "cc-by": "ok", "permitted": "ok", "local": "info"}.get(
        rights["status"], "info")
    icon = {"ok": "✅", "warn": "⚠️", "todo": "📝"}
    rules = dict(zip(["credit", "transform", "music", "takedown"], rights.get("rules", [])))
    rules["safety"] = "Aman: tanpa nudity & narkoba, kata kasar di-beep"
    checklist = "".join(f"<li>{icon[x['status']]} <b>{e(rules.get(x['rule'], x['rule']))}</b>"
                        f"<br><span>{e(x['note'])}</span></li>" for x in checks)
    cards = []
    for c in data["clips"]:
        p = c["post"]
        teaser = (f" · hook {fmt_time(c['hook_first']['start'])}–{fmt_time(c['hook_first']['end'])} di awal"
                  if c.get("hook_first") else "")
        cards.append(f"""
<article>
  <video src="{e(c['file'])}#t=1" controls preload="metadata" playsinline></video>
  <div class="meta">
    <div class="row"><span class="score">{c['score']}</span>
      <span class="time">{fmt_time(c['start'])}-{fmt_time(c['end'])} · {c['duration_out']:.0f}s{teaser}</span></div>
    <h2>{e(c['title'])}</h2>
    <p class="reason">{e(c['reason'])}</p>{music_flag(c)}
    <label>YouTube Shorts</label><textarea readonly rows="2">{e(p['youtube_title'])}</textarea>
    <textarea readonly rows="5">{e(p['youtube_description'])}</textarea>
    <label>TikTok</label><textarea readonly rows="5">{e(p['tiktok'])}</textarea>
    <label>Instagram Reels</label><textarea readonly rows="5">{e(p['instagram'])}</textarea>
    <a href="{e(c['file'])}" download>Download MP4</a>
  </div>
</article>""")
    page = f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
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
.rules {{ margin:0 28px; padding:12px 16px 12px 36px; background:var(--card); border-radius:10px }}
.rules li {{ margin:6px 0 }} .rules span {{ color:var(--mute); font-size:13px }}
main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:20px; padding:20px 28px 40px }}
article {{ background:var(--card); border-radius:14px; overflow:hidden; display:flex; flex-direction:column }}
video {{ width:100%; aspect-ratio:9/16; background:#000; display:block }}
.meta {{ padding:12px 14px 16px; display:flex; flex-direction:column; gap:6px }}
.row {{ display:flex; align-items:center; gap:10px }}
.score {{ background:var(--acc); color:#000; font-weight:800; border-radius:6px; padding:0 8px }}
.time, .reason {{ color:var(--mute); font-size:13px; margin:0 }}
.flag {{ color:#ffb020; font-size:13px; margin:6px 0 0; font-weight:600 }}
label {{ color:var(--mute); font-size:12px; margin-top:6px }}
h2 {{ font-size:16px; margin:2px 0 }}
textarea {{ width:100%; background:#0f1115; color:#cfd6e2; border:1px solid #2a2f3a; border-radius:8px; padding:8px; font:12px/1.4 system-ui; resize:vertical }}
a {{ color:var(--acc); font-weight:600 }}
</style></head><body>
<header><h1>{len(clips)} clips from “{e(source.title)}”</h1>
<div class="src">{' · '.join(x for x in [e(source.channel), fmt_time(source.duration), ('<a href="' + e(source.url) + '">source</a>') if source.url else ''] if x)}</div></header>
<div class="banner {warn_cls}"><b>Rights: {e(rights['label'])}.</b> {e(rights['detail'])}</div>
<ul class="rules">{checklist}</ul>
<main>{''.join(cards)}</main>
</body></html>"""
    path = outdir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
