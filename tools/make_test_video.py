"""Generate a synthetic top-down 'match video' for testing sync and frame extraction.

Each frame shows a pitch with moving dots plus a big on-screen match clock, so you
can see at a glance whether frames pulled for a GPS moment land at the right time.

Video timeline (matches tools/make_sample_gps.py):
    00:00        recording starts (pre-match)
    03:48        1st-half kick-off
    51:00        1st half ends (47:12 played), then a short half-time segment
    55:40        2nd-half kick-off (the video skips most of half-time)
    1:44:20      2nd half ends; video ends at 1:45:20

Usage:
    python tools/make_test_video.py --out sample_data/test_match.mp4
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"

W, H, FPS = 960, 540, 2
V_H1 = 3 * 60 + 48
H1_LEN = 47 * 60 + 12
V_H2 = 55 * 60 + 40
H2_LEN = 48 * 60 + 40
DURATION = V_H2 + H2_LEN + 60


def font(size: int):
    for f in ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "Arial Bold.ttf", "arialbd.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1 ships a scalable default font
    except TypeError:
        return ImageFont.load_default()


def label_for(t: float) -> str:
    if t < V_H1:
        return "PRE-MATCH"
    if t < V_H1 + H1_LEN:
        s = int(t - V_H1)
        return f"1H  {s // 60:02d}:{s % 60:02d}"
    if t < V_H2:
        return "HALF-TIME"
    if t < V_H2 + H2_LEN:
        s = int(t - V_H2) + 45 * 60
        return f"2H  {s // 60:02d}:{s % 60:02d}"
    return "FULL-TIME"


def pitch_base() -> Image.Image:
    im = Image.new("RGB", (W, H), (34, 92, 46))
    d = ImageDraw.Draw(im)
    for i in range(0, W, 80):
        d.rectangle([i, 0, i + 40, H], fill=(38, 100, 50))
    m = 30
    white = (235, 235, 235)
    d.rectangle([m, m, W - m, H - m], outline=white, width=3)
    d.line([W // 2, m, W // 2, H - m], fill=white, width=3)
    d.ellipse([W // 2 - 70, H // 2 - 70, W // 2 + 70, H // 2 + 70], outline=white, width=3)
    d.rectangle([m, H // 2 - 130, m + 130, H // 2 + 130], outline=white, width=3)
    d.rectangle([W - m - 130, H // 2 - 130, W - m, H // 2 + 130], outline=white, width=3)
    return im


def main(out: Path, light: bool = False) -> None:
    """light=True: 640x360 at 1 fps, about 3x faster to make (used by the hosted demo)."""
    global W, H, FPS
    if light:
        W, H, FPS = 640, 360, 1
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    base = pitch_base()
    f_big, f_small = font(int(46 * W / 960)), font(int(20 * W / 960))
    n = DURATION * FPS
    pos = np.column_stack([rng.uniform(80, W - 80, 22), rng.uniform(60, H - 60, 22)])
    vel = rng.normal(0, 3, (22, 2))
    tmp = out.with_suffix(".part.mp4")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        vel = 0.85 * vel + rng.normal(0, 2.5, vel.shape)
        pos = np.clip(pos + vel, [50, 50], [W - 50, H - 50])
        im = base.copy()
        d = ImageDraw.Draw(im)
        for j, (x, y) in enumerate(pos):
            c = (220, 30, 40) if j < 11 else (30, 70, 200)
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=c, outline=(255, 255, 255))
        lab = label_for(t)
        d.rectangle([W // 2 - 190, 8, W // 2 + 190, 72], fill=(10, 10, 10))
        d.text((W // 2, 40), lab, font=f_big, fill=(217, 165, 32), anchor="mm")
        vt = int(t)
        d.text((12, H - 12), f"video {vt // 3600}:{vt % 3600 // 60:02d}:{vt % 60:02d}  |  SYNTHETIC TEST CLIP",
               font=f_small, fill=(255, 255, 255), anchor="ls")
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit("ffmpeg failed")
    tmp.rename(out)
    print(f"Wrote {out}  (1H KO at video 03:48, 2H KO at video 55:40)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sample_data/test_match.mp4")
    ap.add_argument("--light", action="store_true", help="smaller, faster video (640x360, 1 fps)")
    a = ap.parse_args()
    main(Path(a.out), a.light)
