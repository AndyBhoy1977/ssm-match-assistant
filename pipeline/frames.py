"""Pull still frames from the match video with ffmpeg (bundled via imageio-ffmpeg)."""
from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from .sync import MatchTimes


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def video_duration(video: str | Path) -> float | None:
    r = subprocess.run([ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", r.stderr)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


def extract_frame(video: str | Path, t: float, out: Path, width: int = 1280) -> Path | None:
    """One JPEG at video time t (seconds). -ss before -i = fast seek."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.jpg")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{max(0, t):.2f}", "-i", str(video),
           "-frames:v", "1", "-vf", f"scale='min({width},iw)':-2", "-q:v", "3", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return None
    tmp.replace(out)
    return out


def window_frames(video: str | Path, peak: dict, out_dir: Path, n: int = 4,
                  width: int = 1280) -> list[dict]:
    """n frames spread across a peak window. Returns [{path, video_time, clock}]."""
    if peak.get("video_start") is None:
        return []
    s0, s1, half = peak["start_sec"], peak["end_sec"], peak["half"]
    fracs = [0.1, 0.37, 0.63, 0.9] if n == 4 else [(i + 0.5) / n for i in range(n)]
    st_ = Path(video).stat()
    vid = hashlib.sha1(f"{Path(video).resolve()}|{st_.st_size}|{st_.st_mtime}".encode()).hexdigest()[:10]
    frames = []
    for i, f in enumerate(fracs):
        sec = s0 + f * (s1 - s0)
        vt = peak["video_start"] + f * (s1 - s0)
        name = f"{vid}_{half}H_{sec:.1f}s_{width}.jpg"  # same video + moment -> same frame, reused
        p = out_dir / name
        if not (p.exists() and p.stat().st_size > 0):
            p = extract_frame(video, vt, p, width)
        if p:
            frames.append({"path": p, "video_time": vt, "clock": MatchTimes.clock_label(half, sec)})
    return frames
