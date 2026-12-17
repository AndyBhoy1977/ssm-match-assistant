"""Load GPS exports into one tidy table: player | t (timestamp) | speed (m/s).

Handles the usual mess in provider exports:
  - metadata lines above the header row
  - one long file with a player column, or one file per player (name taken from filename)
  - speed in m/s or km/h
  - timestamps as datetimes, unix seconds/ms, Excel serial days, time of day, or seconds from start
  - Catapult OpenField exports: athlete name and date from the metadata lines, "Player Load" not mistaken for a name
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd

CANDIDATES = {
    "time": ["timestamp", "time", "datetime", "date time", "utc", "unix time", "time (s)", "elapsed time"],
    "player": ["player name", "player", "athlete", "athlete name", "name", "player_name", "player display name"],
    "speed": ["velocity (m/s)", "velocity", "speed (m/s)", "speed", "speed_ms", "speed (km/h)", "velocity (km/h)"],
}


def _read_text(src) -> str:
    if isinstance(src, (str, Path)):
        return Path(src).read_text(errors="replace")
    data = src.read()
    if hasattr(src, "seek"):
        src.seek(0)
    return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data


def find_header_row(text: str, max_lines: int = 40) -> int:
    """Index of the first line that looks like a header with a time or speed column."""
    keys = [k for v in CANDIDATES.values() for k in v]
    for i, line in enumerate(text.splitlines()[:max_lines]):
        cells = [c.strip().strip('"').lower() for c in line.split(",")]
        if len(cells) >= 2 and any(c in keys for c in cells):
            return i
    return 0


def meta_player(text: str, max_lines: int = 40) -> str | None:
    """Athlete name from the metadata lines above the header (Catapult OpenField and similar)."""
    import re
    for line in text.splitlines()[:max_lines]:
        m = re.search(r'(?:athlete|player)(?: name)?\s*[:=,]\s*"?([^",]+?)"?\s*(?:,|$)', line, re.I)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def meta_date(text: str, max_lines: int = 40) -> pd.Timestamp | None:
    """Session date from metadata lines, e.g. Catapult's '# OpenField Export : Reference time : 10/01/2026 19:20:00'."""
    import re
    for line in text.splitlines()[:max_lines]:
        if "," in line and not line.lstrip().startswith("#"):
            continue
        m = re.search(r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})", line)
        if m:
            d = pd.to_datetime(m.group(1), dayfirst="/" in m.group(1), errors="coerce")
            if pd.notna(d):
                return d.normalize()
    return None


def read_csv_any(src) -> pd.DataFrame:
    text = _read_text(src)
    skip = find_header_row(text)
    return pd.read_csv(io.StringIO(text), skiprows=skip)


def guess_columns(df: pd.DataFrame) -> dict[str, str | None]:
    low = {c.lower().strip(): c for c in df.columns}
    out: dict[str, str | None] = {}
    for role, names in CANDIDATES.items():
        out[role] = next((low[n] for n in names if n in low), None)
        if out[role] is None:  # fuzzy fallback
            ok = lambda lc, c: any(n in lc for n in names)
            if role == "player":  # "Player Load" (Catapult) and other numeric columns are not names
                ok = lambda lc, c: any(n in lc for n in names) and "load" not in lc and not pd.api.types.is_numeric_dtype(df[c])
            out[role] = next((c for lc, c in low.items() if ok(lc, c)), None)
    return out


def parse_time(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        x = s.astype(float)
        med = np.nanmedian(x)
        if 20000 < med < 80000 and np.nanmax(x) - np.nanmin(x) < 3:  # Excel serial days (Catapult "Excel Timestamp")
            return (pd.Timestamp("1899-12-30") + pd.to_timedelta(x, unit="D")).dt.round("10ms")
        if med > 1e11:
            return pd.to_datetime(x, unit="ms")
        if med > 1e9:
            return pd.to_datetime(x, unit="s")
        return pd.Timestamp("2000-01-01") + pd.to_timedelta(x, unit="s")
    if s.astype(str).str.match(r"^\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*$").mean() > 0.9:  # time of day, no date
        return pd.to_datetime("2000-01-01 " + s.astype(str).str.strip(), errors="coerce")
    # Fast path: ISO dates (2026-01-10 19:35:00.1). Then UK day-first (10/01/2026 19:35).
    t = pd.to_datetime(s, errors="coerce", format="ISO8601")
    if t.isna().mean() > 0.5:
        t = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    if t.isna().mean() > 0.5:  # maybe "HH:MM:SS.f" with no date
        t = pd.to_datetime("2000-01-01 " + s.astype(str), errors="coerce")
    return t


def load_gps(
    files: Iterable[tuple[str, object]],
    time_col: str,
    speed_col: str,
    player_col: str | None,
    speed_unit: str = "m/s",
) -> pd.DataFrame:
    """files: iterable of (display_name, path-or-filelike)."""
    parts = []
    for name, src in files:
        df = read_csv_any(src)
        if player_col and player_col in df:
            player = df[player_col].astype(str)
        else:  # one file per player: name from the export's metadata, else the filename
            player = meta_player(_read_text(src)) or Path(name).stem
        speed = pd.to_numeric(df[speed_col], errors="coerce")
        t = parse_time(df[time_col])
        if t.notna().any() and (t.dropna().dt.normalize() == pd.Timestamp("2000-01-01")).all():
            d = meta_date(_read_text(src))  # time of day only: take the date from the export header if it has one
            if d is not None:
                t = t - pd.Timestamp("2000-01-01") + d
        if speed_unit == "km/h":
            speed = speed / 3.6
        parts.append(pd.DataFrame({"player": player, "t": t, "speed": speed}))
    out = pd.concat(parts, ignore_index=True).dropna(subset=["t"])
    out = out.sort_values(["player", "t"]).drop_duplicates(["player", "t"]).reset_index(drop=True)
    out["player"] = out["player"].astype("category")
    return out


def load_lineup(src) -> pd.DataFrame | None:
    """Optional CSV: player, position, on_min, off_min (match minutes)."""
    if src is None:
        return None
    df = read_csv_any(src)
    df.columns = [c.lower().strip() for c in df.columns]
    if "position" not in df:
        df["position"] = ""
    if "role" not in df:
        df["role"] = ""
    df["role"] = df["role"].fillna("").astype(str)
    return df[["player", "position", "role", "on_min", "off_min"]]


def load_events(src) -> pd.DataFrame | None:
    """Optional analyst tags: half, clock (match clock MM:SS), label."""
    if src is None:
        return None
    df = read_csv_any(src)
    df.columns = [c.lower().strip() for c in df.columns]
    def to_s(c: str) -> float:
        parts = [float(p) for p in str(c).split(":")]
        return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]
    df["clock_s"] = df["clock"].map(to_s)
    df["sec"] = df["clock_s"] - (df["half"].astype(int) - 1) * 45 * 60  # seconds into half
    return df[["half", "clock", "sec", "label"]]
