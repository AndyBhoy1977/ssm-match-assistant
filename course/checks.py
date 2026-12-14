"""'Check your answer' helpers for the course notebooks.

Each check compares your result with a reference answer calculated from the same
sample data. A pass prints a gold tick; a miss tells you what was expected and a hint.
You never need to edit this file.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import loader as _loader  # noqa: E402
from pipeline.sync import MatchTimes  # noqa: E402

# ---------------------------------------------------------------- shared constants
DATA = ROOT / "sample_data"
GPS_FILE = DATA / "sample_gps_10hz.csv"
VIDEO_FILE = DATA / "test_match.mp4"
LINEUP_FILE = DATA / "sample_lineup.csv"
EVENTS_FILE = DATA / "sample_events.csv"
DATE = "2026-01-10"
H1_KO = pd.Timestamp(f"{DATE} 19:35:00")
H1_END = pd.Timestamp(f"{DATE} 20:22:12")
H2_KO = pd.Timestamp(f"{DATE} 20:37:30")
H2_END = pd.Timestamp(f"{DATE} 21:26:10")
V_H1 = 3 * 60 + 48     # 1st-half kick-off is at 03:48 in the video
V_H2 = 55 * 60 + 40    # 2nd-half kick-off is at 55:40 in the video
HSR = 5.5              # m/s
SPRINT = 7.0           # m/s
MAX_GAP = 1.0          # s
MAX_PLAUSIBLE = 10.5   # m/s


def _ok(msg: str) -> None:
    print(f"✅  {msg}")


def _no(msg: str, hint: str = "") -> None:
    print(f"❌  {msg}" + (f"\n    Hint: {hint}" if hint else ""))


def _close(a, b, rel=0.005, abs_=1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= max(abs_, rel * abs(float(b)))
    except (TypeError, ValueError):
        return False


def need_sample_data() -> None:
    if not GPS_FILE.exists():
        raise FileNotFoundError("Sample data missing. Run notebook 00, or: python tools/make_sample_data.py")


# ---------------------------------------------------------------- reference helpers (also usable by you)
@lru_cache(maxsize=1)
def _ref_df() -> pd.DataFrame:
    need_sample_data()
    return _loader.load_gps([(str(GPS_FILE), str(GPS_FILE))], "Timestamp", "Velocity (m/s)", "Player Name")


def ref_load() -> pd.DataFrame:
    """The reference loaded GPS table (player, t, speed). Use it to start a lesson fresh."""
    df = _ref_df().copy()
    df["player"] = df["player"].astype(str)
    return df


def ref_add_distance(d: pd.DataFrame, max_gap: float = MAX_GAP) -> pd.DataFrame:
    """Reference answer to lesson 02: adds dt (s) and dist (m), ignoring gaps > max_gap."""
    d = d.sort_values("t").copy()
    dt = d["t"].diff().dt.total_seconds()
    dt = dt.fillna(dt.median())
    d["dt"] = np.where(dt > max_gap, 0.0, dt)
    d["dist"] = d["speed"] * d["dt"]
    return d


def ref_half(df: pd.DataFrame, player: str, half: int) -> pd.DataFrame:
    ko, end = (H1_KO, H1_END) if half == 1 else (H2_KO, H2_END)
    return df[(df["player"] == player) & (df["t"] >= ko) & (df["t"] < end)].copy()


def _ref_efforts(d: pd.DataFrame, column: str, threshold: float, min_duration: float) -> int:
    above = d[column] >= threshold
    run_id = (above != above.shift()).cumsum()
    dur = d.loc[above].groupby(run_id[above])["dt"].sum()
    return int((dur >= min_duration).sum())


# ---------------------------------------------------------------- lesson 01
def check_header_row(n: int) -> None:
    need_sample_data()
    ref = _loader.find_header_row(GPS_FILE.read_text()[:5000])
    if n == ref:
        _ok(f"Header is on line index {ref} (the first {ref} lines are metadata).")
    else:
        _no(f"Expected {ref}, got {n}.", "Count from 0, and look for the first line containing 'Timestamp'.")


def check_loaded(df: pd.DataFrame) -> None:
    ref = _ref_df()
    if list(df.columns) != ["player", "t", "speed"]:
        return _no(f"Columns should be ['player', 't', 'speed'], got {list(df.columns)}.",
                   "Rename the three columns you need and drop the rest.")
    if not pd.api.types.is_datetime64_any_dtype(df["t"]):
        return _no("Column 't' should be datetimes.", "Use pd.to_datetime(...).")
    if len(df) != len(ref):
        return _no(f"Expected {len(ref):,} rows, got {len(df):,}.", "Did you skip the metadata lines?")
    if df["t"].min() != ref["t"].min() or df["t"].min().month != 1:
        return _no(f"First timestamp should be {ref['t'].min()}.",
                   "Check the date isn't being read day-first: 2026-01-10 is 10 January.")
    if not _close(df["speed"].mean(), ref["speed"].mean(), 1e-6):
        return _no("Speeds don't match the file.", "Use the 'Velocity (m/s)' column, unchanged.")
    _ok(f"Loaded {len(df):,} samples for {df['player'].nunique()} players, {df['t'].min():%H:%M} to {df['t'].max():%H:%M}.")


# ---------------------------------------------------------------- lesson 02
def check_distance(total_m: float, hsr_m: float, sprint_m: float) -> None:
    d = ref_add_distance(ref_half(ref_load(), "Player 02", 1))
    ref = (d["dist"].sum(), d.loc[d["speed"] >= HSR, "dist"].sum(), d.loc[d["speed"] >= SPRINT, "dist"].sum())
    good = True
    for name, got, exp in zip(("Total distance", "HSR distance", "Sprint distance"), (total_m, hsr_m, sprint_m), ref):
        if _close(got, exp, 0.002, 0.5):
            _ok(f"{name}: {got:,.0f} m")
        else:
            good = False
            _no(f"{name}: expected about {exp:,.0f} m, got {got:,.0f} m.",
                "distance = speed x dt for each sample. Use >= for the thresholds.")
    if good:
        print("    Player 02, 1st half. These are the numbers your GPS provider's software would show.")


# ---------------------------------------------------------------- lesson 03
def check_efforts(n_sprints: int, n_hsr: int) -> None:
    d = ref_add_distance(ref_half(ref_load(), "Player 02", 1))
    rs, rh = _ref_efforts(d, "speed", SPRINT, 1.0), _ref_efforts(d, "speed", HSR, 1.0)
    (_ok if n_sprints == rs else _no)(f"Sprint efforts: {n_sprints}" + ("" if n_sprints == rs else f" (expected {rs})"))
    (_ok if n_hsr == rh else _no)(f"HSR efforts: {n_hsr}" + ("" if n_hsr == rh else f" (expected {rh})"))


def ref_accel(d: pd.DataFrame, window: int = 5) -> pd.Series:
    sm = d["speed"].rolling(window, center=True, min_periods=1).mean()
    return (sm.diff() / d["dt"].replace(0, np.nan)).fillna(0)


def check_accels(n_accels: int, window: int = 5) -> None:
    d = ref_add_distance(ref_half(ref_load(), "Player 02", 1))
    d["acc"] = ref_accel(d, window)
    ref = _ref_efforts(d, "acc", 3.0, 0.5)
    if n_accels == ref:
        _ok(f"Accelerations (>= 3 m/s² for >= 0.5 s, {window}-sample smoothing): {n_accels}")
    else:
        _no(f"Expected {ref}, got {n_accels}.",
            "Smooth speed with .rolling(window, center=True, min_periods=1).mean(), then diff / dt.")


# ---------------------------------------------------------------- lesson 04
def ref_quality(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    expected = (H1_END - H1_KO).total_seconds() + (H2_END - H2_KO).total_seconds()
    for p, g in df.groupby("player"):
        covered, longest, glitches = 0.0, 0.0, 0
        for ko, end in ((H1_KO, H1_END), (H2_KO, H2_END)):
            h = g[(g["t"] >= ko) & (g["t"] < end)].sort_values("t")
            dt = h["t"].diff().dt.total_seconds().fillna(0.1)
            covered += dt[dt <= MAX_GAP].sum()
            longest = max(longest, float(dt.max()) if len(dt) else 0.0)
            glitches += int((h["speed"] > MAX_PLAUSIBLE).sum())
        rows.append({"player": p, "coverage_pct": round(100 * covered / expected, 1),
                     "longest_gap_s": round(longest, 1), "glitch_samples": glitches})
    q = pd.DataFrame(rows)
    q["flag"] = (q["coverage_pct"] < 95) | (q["longest_gap_s"] > 30) | (q["glitch_samples"] > 0)
    return q


def check_quality(q: pd.DataFrame) -> None:
    ref = ref_quality(ref_load()).set_index("player")
    need = {"player", "coverage_pct", "longest_gap_s", "glitch_samples", "flag"}
    if not need.issubset(q.columns):
        return _no(f"Your table needs the columns {sorted(need)}.")
    q = q.set_index("player")
    flagged = set(q.index[q["flag"].astype(bool)])
    exp = set(ref.index[ref["flag"]])
    bad = [p for p in ref.index if p in q.index and not (
        _close(q.loc[p, "coverage_pct"], ref.loc[p, "coverage_pct"], 0.002, 0.15)
        and _close(q.loc[p, "longest_gap_s"], ref.loc[p, "longest_gap_s"], 0.01, 0.2)
        and int(q.loc[p, "glitch_samples"]) == int(ref.loc[p, "glitch_samples"]))]
    if bad:
        _no(f"Numbers differ for: {', '.join(bad[:4])}.", "Work out each half separately, so half-time isn't counted as a gap.")
    else:
        _ok("Coverage, longest gap and glitch counts match for every player.")
    if flagged == exp:
        _ok(f"Flagged: {', '.join(sorted(flagged))}. These are the planted problems.")
    else:
        _no(f"Flagged {sorted(flagged)}, expected {sorted(exp)}.", "Flag coverage < 95%, a gap > 30 s, or any glitch.")


# ---------------------------------------------------------------- lesson 05
def ref_per_second(d: pd.DataFrame, ko: pd.Timestamp, half_len: float) -> np.ndarray:
    d = ref_add_distance(d)
    sec = (d["t"] - ko).dt.total_seconds().astype(int).clip(0, int(half_len))
    return np.bincount(sec, weights=d["dist"], minlength=int(half_len) + 1)


def check_per_second(arr) -> None:
    ref = ref_per_second(ref_half(ref_load(), "Player 02", 2), H2_KO, (H2_END - H2_KO).total_seconds())
    arr = np.asarray(arr, dtype=float)
    if arr.shape != ref.shape:
        return _no(f"Expected an array of length {len(ref)} (one value per second of the half), got {arr.shape}.")
    if np.allclose(arr, ref, atol=0.05):
        _ok(f"Per-second distance: {len(arr)} seconds, {arr.sum():,.0f} m in total.")
    else:
        _no("Values differ from the reference.", "Use the gap-aware 'dist' from lesson 02, then np.bincount on whole seconds.")


def check_peaks(rolling_peak: float, fixed_peak: float) -> None:
    ref = ref_per_second(ref_half(ref_load(), "Player 02", 2), H2_KO, (H2_END - H2_KO).total_seconds())
    rr = np.convolve(ref, np.ones(180), "valid").max() / 3
    blocks = len(ref) // 180
    rf = ref[: blocks * 180].reshape(blocks, 180).sum(axis=1).max() / 3
    (_ok if _close(rolling_peak, rr, 0.002) else _no)(f"Rolling 3-min peak: {rolling_peak:.1f} m/min" +
                                                      ("" if _close(rolling_peak, rr, 0.002) else f" (expected {rr:.1f})"))
    (_ok if _close(fixed_peak, rf, 0.002) else _no)(f"Fixed 3-min block peak: {fixed_peak:.1f} m/min" +
                                                    ("" if _close(fixed_peak, rf, 0.002) else f" (expected {rf:.1f})"))
    if _close(rolling_peak, rr, 0.002) and _close(fixed_peak, rf, 0.002):
        print(f"    Fixed blocks under-read the true peak by {100 * (1 - rf / rr):.1f}% here.")


def check_top_windows(fn) -> None:
    x = np.array([1, 2, 9, 8, 3, 1, 1, 7, 6, 1, 1, 1, 5, 1], dtype=float)
    try:
        got = list(fn(x, window=3, n=3))
    except Exception as e:  # noqa: BLE001
        return _no(f"Your function raised: {e!r}")
    exp = [2, 7, 12]
    if sorted(int(i) for i in got) == exp:
        _ok(f"Non-overlapping windows found at {sorted(got)}.")
    else:
        _no(f"Expected start indices {exp} (in any order), got {got}.",
            "Take the highest value, then skip anything within `window` of a start you already picked.")


# ---------------------------------------------------------------- lesson 06
def check_video_time(fn) -> None:
    cases = [((1, 0), V_H1), ((1, 766), V_H1 + 766), ((2, 0), V_H2), ((2, 943), V_H2 + 943)]
    bad = [(a, fn(*a), e) for a, e in cases if not _close(fn(*a), e, 0, 0.01)]
    if bad:
        a, g, e = bad[0]
        _no(f"video_time{a} gave {g}, expected {e}.", "Each half has its own kick-off time in the video.")
    else:
        _ok("video_time maps both halves correctly.")


def check_clock_label(fn) -> None:
    cases = [((1, 766), "1H 12:46"), ((2, 943), "2H 60:43"), ((2, 0), "2H 45:00"), ((1, 5.6), "1H 00:06")]
    bad = [(a, fn(*a), e) for a, e in cases if fn(*a) != e]
    if bad:
        a, g, e = bad[0]
        _no(f"clock_label{a} gave {g!r}, expected {e!r}.",
            "The 2nd half starts at 45:00 on the match clock. Round to whole seconds, pad with zeros: f'{m:02d}'.")
    else:
        _ok("clock_label matches the scoreboard format.")


def check_frame(path) -> None:
    p = Path(path)
    if p.exists() and p.stat().st_size > 1000 and p.read_bytes()[:2] == b"\xff\xd8":
        _ok(f"Frame saved: {p.name} ({p.stat().st_size // 1024} KB). Check the clock on it matches.")
    else:
        _no("No valid JPEG found at that path.", "Run ffmpeg with -ss before -i, -frames:v 1, and an output ending .jpg.")


# ---------------------------------------------------------------- lesson 07
def check_prompt(text: str, peak: dict, warnings: list[str], frame_clocks: list[str]) -> None:
    must = {
        "match clock range": peak["clock_start"] in text and peak["clock_end"] in text,
        "team m/min": str(peak["team_mpm"]) in text,
        "every data-quality warning": all(w[:40] in text for w in warnings),
        "every frame's clock": all(c in text for c in frame_clocks),
        "the thresholds": str(HSR) in text and str(SPRINT) in text,
    }
    for k, v in must.items():
        (_ok if v else _no)(f"Prompt includes {k}")


def check_parse_reply(fn) -> None:
    cases = [
        ('{"phase_of_play": "High press"}', {"phase_of_play": "High press"}),
        ('Sure, here it is:\n{"phase_of_play": "Transition", "confidence": "low"}\nHope that helps!',
         {"phase_of_play": "Transition", "confidence": "low"}),
        ("```json\n{\"a\": [1, 2]}\n```", {"a": [1, 2]}),
    ]
    bad = []
    for txt, exp in cases:
        try:
            got = fn(txt)
        except Exception as e:  # noqa: BLE001
            got = repr(e)
        if not isinstance(got, dict) or any(got.get(k) != v for k, v in exp.items()):
            bad.append((txt[:40], got))
    try:
        broken = fn("no json at all")
        ok_broken = isinstance(broken, dict)
    except Exception:  # noqa: BLE001
        ok_broken = False
    if not bad:
        _ok("Parses clean JSON, JSON with chat around it and fenced JSON.")
    else:
        _no(f"Failed on {bad[0][0]!r} -> {bad[0][1]!r}", "Find the text from the first '{' to the last '}', then json.loads.")
    (_ok if ok_broken else _no)("Doesn't crash when there's no JSON (returns a dict)" if ok_broken
                               else "Should return a dict (e.g. {'raw': text}) instead of crashing when there's no JSON.")
