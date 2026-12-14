"""Physical metrics, data-quality checks and peak-intensity windows.

All the numbers are computed here, in plain code. The AI never does arithmetic on
raw GPS data: it only receives the results.
"""
from __future__ import annotations

import warnings as warnings_mod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sync import MatchTimes


@dataclass
class Settings:
    hsr: float = 5.5          # m/s, high-speed running threshold (set your own bands)
    sprint: float = 7.0       # m/s, sprint threshold
    accel: float = 3.0        # m/s^2, acceleration / deceleration threshold
    max_plausible: float = 10.5  # m/s, faster than this is treated as a GPS glitch
    max_gap: float = 1.0      # s, a gap longer than this between samples counts as lost signal
    window_s: int = 180       # s, peak-intensity window (60 / 180 / 300 typical)
    n_peaks: int = 4          # how many team peak windows to analyse
    exclude_gk: bool = True   # leave goalkeepers out of team intensity
    min_coverage: float = 0.9  # share of a window that must have data to count


@dataclass
class MatchAnalysis:
    settings: Settings
    times: MatchTimes
    samples: pd.DataFrame
    efforts: dict[str, pd.DataFrame]
    summary: pd.DataFrame
    quality: pd.DataFrame
    team_series: pd.DataFrame
    peaks: list[dict]
    events: pd.DataFrame | None
    lineup: pd.DataFrame | None
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _runs(df: pd.DataFrame, mask: pd.Series, min_dur: float, value: str | None = None) -> pd.DataFrame:
    """Contiguous runs where mask is True (within player+half), lasting >= min_dur seconds."""
    grp = df["player"].astype(str) + "|" + df["half"].astype(str)
    change = (mask != mask.shift()) | (grp != grp.shift())
    rid = change.cumsum()
    sub = df.loc[mask].assign(_rid=rid[mask])
    if sub.empty:
        return pd.DataFrame(columns=["player", "half", "start", "duration", "peak"])
    agg = {"player": "first", "half": "first", "sec": "first", "dt_eff": "sum"}
    if value:
        agg[value] = "max"
    r = sub.groupby("_rid").agg(agg).rename(columns={"sec": "start", "dt_eff": "duration", value or "": "peak"})
    r = r[r["duration"] >= min_dur]
    if "peak" not in r:
        r["peak"] = np.nan
    return r.reset_index(drop=True)[["player", "half", "start", "duration", "peak"]]


def _on_pitch_minutes(player: str, lineup: pd.DataFrame | None, times: MatchTimes) -> tuple[float, float]:
    end = 45 + times.half_length(2) / 60
    if lineup is None:
        return 0.0, end
    row = lineup[lineup["player"].astype(str) == player]
    if row.empty:
        return 0.0, 0.0
    return float(row["on_min"].iloc[0]), float(row["off_min"].iloc[0])


def _match_minute(half: np.ndarray, sec: np.ndarray) -> np.ndarray:
    return sec / 60 + (half - 1) * 45


# ---------------------------------------------------------------- main entry
def analyse(gps: pd.DataFrame, times: MatchTimes, st: Settings,
            lineup: pd.DataFrame | None = None, events: pd.DataFrame | None = None) -> MatchAnalysis:
    warnings: list[str] = []
    if lineup is None:
        warnings.append("No lineup file: every player with data is treated as on the pitch for the "
                        "whole match. Bench players wearing units will distort team numbers.")

    # 1. Keep match time only, tag half and seconds into half
    parts = []
    for half in (1, 2):
        ko, length = times.kickoff(half), times.half_length(half)
        m = (gps["t"] >= ko) & (gps["t"] < ko + pd.Timedelta(seconds=length))
        p = gps.loc[m, ["player", "t", "speed"]].copy()
        p["half"] = half
        p["sec"] = (p["t"] - ko).dt.total_seconds()
        parts.append(p)
    s = pd.concat(parts, ignore_index=True)
    if s.empty:
        raise ValueError("No GPS samples fall inside the match times. Check the kick-off/end times and the date.")
    s["player"] = s["player"].astype(str)

    # 2. On-pitch from lineup
    if lineup is not None:
        lu = lineup.assign(player=lineup["player"].astype(str)).set_index("player")
        missing = sorted(set(s["player"]) - set(lu.index))
        if missing:
            warnings.append(f"Not in lineup, excluded: {', '.join(missing)}")
        mm = _match_minute(s["half"].to_numpy(), s["sec"].to_numpy())
        on = s["player"].map(lu["on_min"]).to_numpy(dtype=float)
        off = s["player"].map(lu["off_min"]).to_numpy(dtype=float)
        s = s[(mm >= on) & (mm < off)]
    s = s.sort_values(["player", "half", "sec"]).reset_index(drop=True)

    # 3. Glitches -> NaN -> short interpolation
    glitch = (s["speed"] > st.max_plausible) | s["speed"].isna() | (s["speed"] < 0)
    s["glitch"] = glitch
    s.loc[glitch, "speed"] = np.nan
    s["speed"] = s.groupby(["player", "half"])["speed"].transform(lambda x: x.interpolate(limit=10, limit_direction="both"))
    s = s.dropna(subset=["speed"])

    # 4. Time steps, gaps, distance
    dt = s.groupby(["player", "half"])["sec"].diff()
    med = float(np.nanmedian(dt)) if dt.notna().any() else 0.1
    dt = dt.fillna(med)
    s["gap"] = dt > st.max_gap
    s["dt_eff"] = np.where(s["gap"], 0.0, dt)
    s["dist"] = s["speed"] * s["dt_eff"]
    hz = 1 / med if med > 0 else 10

    # 5. Smoothed acceleration
    win = max(1, int(round(0.5 * hz)))
    sm = s.groupby(["player", "half"])["speed"].transform(lambda x: x.rolling(win, center=True, min_periods=1).mean())
    dv = sm.groupby([s["player"], s["half"]]).diff()
    s["acc"] = (dv / dt.replace(0, np.nan)).fillna(0)
    s.loc[s["gap"], "acc"] = 0

    min_evt = 0.5 if hz >= 2 else 1.0
    efforts = {
        "sprint": _runs(s, s["speed"] >= st.sprint, 1.0, "speed"),
        "hsr": _runs(s, s["speed"] >= st.hsr, 1.0, "speed"),
        "accel": _runs(s, s["acc"] >= st.accel, min_evt, "acc"),
        "decel": _runs(s, s["acc"] <= -st.accel, min_evt),
    }

    # 6. Per-second grid (dist + coverage) per player-half
    s["isec"] = s["sec"].astype(int)
    grid = s.groupby(["player", "half", "isec"]).agg(dist=("dist", "sum"), cov=("dt_eff", "sum")).reset_index()

    W = st.window_s
    players = sorted(s["player"].unique())
    pos = {}
    if lineup is not None:
        pos = dict(zip(lineup["player"].astype(str), lineup["position"].astype(str)))

    # 7. Per-player summary + quality
    rows, qrows = [], []
    for p in players:
        sp = s[s["player"] == p]
        on, off = _on_pitch_minutes(p, lineup, times)
        h1_len, h2_len = times.half_length(1) / 60, times.half_length(2) / 60
        expected = max(0, min(off, 45 + h2_len) - max(on, 45)) + max(0, min(off, h1_len) - on)
        if lineup is None:
            expected = sp.groupby("half")["sec"].agg(lambda x: x.max() - x.min()).sum() / 60
        covered = sp["dt_eff"].sum() / 60
        mips = {}
        for w in (60, 180, 300):
            best = 0.0
            for half in (1, 2):
                g = grid[(grid["player"] == p) & (grid["half"] == half)]
                if g.empty:
                    continue
                n = int(times.half_length(half)) + 1
                d = np.zeros(n); c = np.zeros(n)
                idx = g["isec"].clip(0, n - 1).to_numpy()
                d[idx] = g["dist"].to_numpy(); c[idx] = g["cov"].to_numpy()
                if n < w:
                    continue
                rs = np.convolve(d, np.ones(w), "valid")
                rc = np.convolve(c, np.ones(w), "valid")
                ok = rc >= st.min_coverage * w
                if ok.any():
                    best = max(best, float(rs[ok].max() / (w / 60)))
            mips[w] = best
        dist = sp["dist"].sum()
        rows.append({
            "player": p,
            "position": pos.get(p, ""),
            "minutes": round(expected, 1),
            "distance_m": round(dist),
            "m_per_min": round(dist / expected, 1) if expected else np.nan,
            "hsr_m": round(sp.loc[sp["speed"] >= st.hsr, "dist"].sum()),
            "sprint_m": round(sp.loc[sp["speed"] >= st.sprint, "dist"].sum()),
            "sprints": int((efforts["sprint"]["player"] == p).sum()),
            "accels": int((efforts["accel"]["player"] == p).sum()),
            "decels": int((efforts["decel"]["player"] == p).sum()),
            "max_speed_ms": round(float(sp["speed"].max()), 2),
            "mip_1min": round(mips[60], 1),
            "mip_3min": round(mips[180], 1),
            "mip_5min": round(mips[300], 1),
        })
        gaps = sp.loc[sp["gap"]]
        longest = float((sp["sec"].diff().where(sp["gap"])).max()) if len(gaps) else 0.0
        cov_pct = 100 * covered / expected if expected else np.nan
        qrows.append({
            "player": p,
            "coverage_pct": round(cov_pct, 1),
            "gaps": int(len(gaps)),
            "longest_gap_s": round(longest, 1),
            "glitch_samples": int(sp["glitch"].sum()),
            "flag": ("signal loss" if (cov_pct < 95 or longest > 30) else "")
                    + (" | speed glitches removed" if sp["glitch"].sum() else ""),
        })
    summary = pd.DataFrame(rows)
    quality = pd.DataFrame(qrows)
    for _, q in quality.iterrows():
        if "signal loss" in q["flag"]:
            warnings.append(f"{q['player']}: signal loss (coverage {q['coverage_pct']}%, longest gap "
                            f"{q['longest_gap_s']}s). Distance and high-speed numbers are likely under-reported.")
        if q["glitch_samples"]:
            warnings.append(f"{q['player']}: {q['glitch_samples']} implausible speed samples (> {st.max_plausible} m/s) "
                            "removed and interpolated. Check max speed before reporting it.")

    # 8. Team intensity per second -> rolling W
    team_parts = []
    outfield = [p for p in players if not (st.exclude_gk and pos.get(p, "").upper() in {"GK", "GOALKEEPER"})]
    for half in (1, 2):
        n = int(times.half_length(half)) + 1
        D = np.full((len(outfield), n), np.nan)
        for i, p in enumerate(outfield):
            g = grid[(grid["player"] == p) & (grid["half"] == half)]
            if g.empty:
                continue
            idx = g["isec"].clip(0, n - 1).to_numpy()
            row = np.full(n, np.nan)
            cov = np.zeros(n); cov[idx] = g["cov"].to_numpy()
            row[idx] = g["dist"].to_numpy()
            row[cov < 0.5] = np.nan  # this second had too little data for this player
            D[i] = row
        with np.errstate(all="ignore"), warnings_mod.catch_warnings():
            warnings_mod.simplefilter("ignore", category=RuntimeWarning)
            per_sec = np.nanmean(D, axis=0) if len(outfield) else np.zeros(n)
        valid = ~np.isnan(per_sec)
        filled = np.nan_to_num(per_sec)
        if n >= W:
            rs = np.convolve(filled, np.ones(W), "valid") / (W / 60)
            rv = np.convolve(valid.astype(float), np.ones(W), "valid")
            rs[rv < st.min_coverage * W] = np.nan
        else:
            rs = np.array([])
        team_parts.append(pd.DataFrame({"half": half, "start_sec": np.arange(len(rs)), "team_mpm": rs}))
    team = pd.concat(team_parts, ignore_index=True)
    match_avg = float(np.nanmean(summary.loc[summary["player"].isin(outfield), "m_per_min"])) if len(summary) else np.nan

    # 9. Greedy non-overlapping team peaks
    peaks: list[dict] = []
    cand = team.dropna(subset=["team_mpm"]).sort_values("team_mpm", ascending=False)
    taken: list[tuple[int, int]] = []
    for _, r in cand.iterrows():
        h, st0 = int(r["half"]), int(r["start_sec"])
        if any(h == th and abs(st0 - ts) < W for th, ts in taken):
            continue
        taken.append((h, st0))
        peaks.append(window_detail(s, efforts, times, st, h, st0, st0 + W, outfield, float(r["team_mpm"]),
                                   match_avg, events, rank=len(peaks) + 1))
        if len(peaks) >= st.n_peaks:
            break
    peaks.sort(key=lambda d: (d["half"], d["start_sec"]))

    return MatchAnalysis(st, times, s, efforts, summary, quality, team, peaks, events, lineup, warnings)


def window_detail(s, efforts, times: MatchTimes, st: Settings, half: int, s0: float, s1: float,
                  outfield: list[str], team_mpm: float, match_avg: float,
                  events: pd.DataFrame | None, rank: int) -> dict:
    w = s[(s["half"] == half) & (s["sec"] >= s0) & (s["sec"] < s1)]
    mins = (s1 - s0) / 60
    per = []
    for p, g in w.groupby("player"):
        def cnt(kind):
            e = efforts[kind]
            return int(((e["player"] == p) & (e["half"] == half) & (e["start"] >= s0) & (e["start"] < s1)).sum())
        per.append({
            "player": p,
            "m_per_min": round(g["dist"].sum() / mins, 1),
            "hsr_m": round(g.loc[g["speed"] >= st.hsr, "dist"].sum()),
            "sprint_m": round(g.loc[g["speed"] >= st.sprint, "dist"].sum()),
            "sprints": cnt("sprint"),
            "accels": cnt("accel"),
            "decels": cnt("decel"),
            "max_speed_ms": round(float(g["speed"].max()), 2),
            "data_coverage_pct": round(100 * g["dt_eff"].sum() / (s1 - s0), 0),
        })
    per_df = pd.DataFrame(per).sort_values("m_per_min", ascending=False) if per else pd.DataFrame()
    ev = []
    if events is not None:
        e = events[(events["half"] == half) & (events["sec"] >= s0 - 30) & (events["sec"] < s1 + 30)]
        ev = [{"clock": r["clock"], "label": r["label"]} for _, r in e.iterrows()]
    return {
        "rank": rank,
        "half": half,
        "start_sec": s0,
        "end_sec": s1,
        "clock_start": MatchTimes.clock_label(half, s0),
        "clock_end": MatchTimes.clock_label(half, s1),
        "gps_clock_start": times.gps_clock(half, s0),
        "video_start": times.video_time(half, s0),
        "video_end": times.video_time(half, s1),
        "team_mpm": round(team_mpm, 1),
        "match_avg_mpm": round(match_avg, 1) if not np.isnan(match_avg) else None,
        "vs_match_avg_pct": round(100 * (team_mpm / match_avg - 1), 0) if match_avg else None,
        "team_hsr_m": int(per_df["hsr_m"].sum()) if len(per_df) else 0,
        "team_sprints": int(per_df["sprints"].sum()) if len(per_df) else 0,
        "players": per_df,
        "events": ev,
    }
