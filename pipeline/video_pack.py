"""Video to go with the reports.

  spell_clip      - a clip of one peak spell (whole spell, or its most intense 30 s)
  highlight_reel  - one MP4: a title card + the most intense 30 s of each peak spell
  video_pack_zip  - report.html with the clips playing inside it, the clips and the reel, in one ZIP

Every segment is encoded with identical settings (1280x720, 25 fps, H.264, no audio), so the reel
is joined without re-encoding.
"""
from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .frames import ffmpeg_exe

W, H, FPS = 1280, 720, 25
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]
LOGO = Path(__file__).resolve().parent.parent / "assets" / "ssm-logo.png"
BG, GOLD, WHITE, GREY = (10, 10, 10), (201, 162, 74), (255, 255, 255), (163, 163, 163)


def _run(cmd: list[str], out: Path) -> Path | None:
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    r = subprocess.run(cmd[:-1] + [str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return None
    tmp.replace(out)
    return out


def cut_segment(video, start: float, end: float, out: Path) -> Path | None:
    """Video from start to end (seconds into the file), letterboxed to 1280x720. Cached on disk."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
          f"setsar=1,fps={FPS}")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{max(0, start):.2f}", "-i", str(video),
           "-t", f"{end - start:.2f}", "-vf", vf, *ENC, "-movflags", "+faststart", str(out)]
    return _run(cmd, out)


def _font(size: int, bold: bool = True):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def title_card(lines: list[tuple[str, str]], out: Path, seconds: float = 2.5) -> Path | None:
    """A still card turned into a short clip. lines = [(text, 'title'|'gold'|'body'|'small'), ...]."""
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if LOGO.exists():
        logo = Image.open(LOGO).convert("RGBA")
        logo.thumbnail((170, 170))
        im.paste(logo, (W - logo.width - 70, 60), logo)
    d.rectangle([90, 120, 190, 126], fill=GOLD)
    style = {"title": (_font(56), WHITE, 76), "gold": (_font(40), GOLD, 60),
             "body": (_font(32, False), WHITE, 48), "small": (_font(24, False), GREY, 38)}
    y = 170
    for text, kind in lines:
        f, colour, step = style[kind]
        d.text((90, y), text, font=f, fill=colour)
        y += step
    png = out.with_suffix(".png")
    im.save(png)
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(png),
           "-vf", f"loop=-1:1,trim=duration={seconds},format=yuv420p", *ENC, str(out)]
    res = _run(cmd, out)
    png.unlink(missing_ok=True)
    return res


def most_intense(an, peak: dict, length: int = 30) -> tuple[float, float]:
    """The most intense `length` seconds inside a peak spell (seconds into the half), for the team."""
    s = an.samples
    gk = set()
    if an.lineup is not None:
        gk = set(an.lineup.loc[an.lineup["position"].str.upper() == "GK", "player"].astype(str))
    w = s[(s["half"] == peak["half"]) & (s["sec"] >= peak["start_sec"]) & (s["sec"] < peak["end_sec"])
          & ~s["player"].isin(gk)]
    span = int(peak["end_sec"] - peak["start_sec"])
    if w.empty or span <= length:
        return float(peak["start_sec"]), float(peak["end_sec"])
    sec = (w["sec"] - peak["start_sec"]).astype(int).clip(0, span - 1)
    per_sec = np.bincount(sec, weights=w["dist"], minlength=span)
    best = int(np.argmax(np.convolve(per_sec, np.ones(length), "valid")))
    return float(peak["start_sec"] + best), float(peak["start_sec"] + best + length)


def spell_clip(an, video, peak: dict, out_dir: Path, length: int | None = None) -> Path | None:
    """Clip of a peak spell: the whole spell, or only its most intense `length` seconds."""
    s0, s1 = (peak["start_sec"], peak["end_sec"]) if not length else most_intense(an, peak, length)
    v0, v1 = an.times.video_time(peak["half"], s0), an.times.video_time(peak["half"], s1)
    if v0 is None:
        return None
    who = peak.get("player", "team").replace(" ", "_")
    tag = f"{Path(video).stem}_{who}_{peak['half']}H_{int(s0)}-{int(s1)}"
    return cut_segment(video, v0, v1, out_dir / f"{tag}.mp4")


def _spell_card(peak: dict, an, out_dir: Path, length: int | None) -> Path | None:
    s0, s1 = (peak["start_sec"], peak["end_sec"]) if not length else most_intense(an, peak, length)
    who = peak.get("player")
    lines = [(f"{peak['clock_start']} – {peak['clock_end']}", "title"),
             (f"{peak['team_mpm']} m/min · {peak['vs_match_avg_pct']:+.0f}% vs "
              + ("their" if who else "match") + " average", "gold")]
    if who:
        lines.insert(0, (who, "gold"))
    else:
        lines.append((f"Intensity rank #{peak['rank']} · team HSR {peak['team_hsr_m']} m · "
                      f"{peak['team_sprints']} sprint efforts", "body"))
    for e in peak.get("events", [])[:2]:
        lines.append((f"{e['clock']}  {e['label']}", "small"))
    if length:
        lines.append((f"Clip: the most intense {length} s, from "
                      f"{an.times.clock_label(peak['half'], s0)}", "small"))
    tag = f"card_{(who or 'team').replace(' ', '_')}_{peak['half']}H_{int(peak['start_sec'])}"
    return title_card(lines, out_dir / f"{tag}.mp4")


def highlight_reel(an, video, out: Path, peaks: list[dict] | None = None, length: int = 30,
                   title: str = "Peak spells", note: str = "") -> Path | None:
    """Title card, then a card + the most intense `length` seconds of each spell, then an end card."""
    work = out.parent / "reel_parts"
    if peaks is None:
        peaks = sorted(an.peaks, key=lambda p: (p["half"], p["start_sec"]))
    parts = [title_card([(title[:40], "title"), (f"{an.times.h1_kickoff:%d %B %Y}", "gold"),
                         (f"{len(peaks)} spells · the most intense {length} s of each", "body")]
                        + ([(note, "small")] if note else []), work / "intro.mp4", 3.0)]
    for p in peaks:
        parts += [_spell_card(p, an, work, length), spell_clip(an, video, p, work, length)]
    parts.append(title_card([("Soccer Science Mentor", "title"), ("GPS + footage match assistant", "gold")]
                            + ([(note, "small")] if note else []), work / "outro.mp4", 2.5))
    parts = [p for p in parts if p]
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-c", "copy", "-movflags", "+faststart", str(out)]
    return _run(cmd, out)


def video_pack_zip(an, video, frames_by_peak, ai_by_peak, summary_ai, work: Path,
                   length: int | None = None, note: str = "") -> bytes:
    """ZIP with report.html (clips playing next to each spell), clips/ and highlights.mp4."""
    from .report import build_html
    clips_dir = work / "pack_clips"
    clips = {p["rank"]: spell_clip(an, video, p, clips_dir, length) for p in an.peaks}
    reel = highlight_reel(an, video, work / "highlights.mp4", note=note)
    rel = {r: f"clips/{c.name}" for r, c in clips.items() if c}
    html = build_html(an, frames_by_peak, ai_by_peak, summary_ai, clips_by_peak=rel)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # video is already compressed
        z.writestr("report.html", html)
        for r, c in clips.items():
            if c:
                z.write(c, rel[r])
        if reel:
            z.write(reel, "highlights.mp4")
        z.writestr("README.txt", "Open report.html in a browser. Keep the clips folder next to it.\n"
                   "highlights.mp4 has the most intense 30 s of each peak spell.\n")
    return buf.getvalue()
