"""One player in detail, and side-by-side comparisons.

All values come from the match analysis (pipeline/metrics.py). Comparisons use
per-90 numbers so starters and substitutes sit on the same scale, and flag short
minutes, where per-90 numbers swing a lot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import window_detail

SHORT_MINUTES = 30  # below this, per-90 numbers are flagged as unreliable

PER90 = [  # (column, label, unit)
    ("distance_p90", "Distance", "m/90"),
    ("m_per_min", "Intensity", "m/min"),
    ("hsr_p90", "HSR distance", "m/90"),
    ("sprint_p90", "Sprint distance", "m/90"),
    ("sprints_p90", "Sprint efforts", "/90"),
    ("accels_p90", "Accelerations", "/90"),
    ("decels_p90", "Decelerations", "/90"),
    ("max_speed_ms", "Max speed", "m/s"),
    ("mip_1min", "Peak 1-min", "m/min"),
    ("mip_3min", "Peak 3-min", "m/min"),
]


def per90_table(an) -> pd.DataFrame:
    """The player summary with counts and distances converted to per 90 minutes."""
    s = an.summary.copy()
    f = 90 / s["minutes"].replace(0, np.nan)
    s["distance_p90"] = (s["distance_m"] * f).round(0)
    s["hsr_p90"] = (s["hsr_m"] * f).round(0)
    s["sprint_p90"] = (s["sprint_m"] * f).round(0)
    s["sprints_p90"] = (s["sprints"] * f).round(1)
    s["accels_p90"] = (s["accels"] * f).round(1)
    s["decels_p90"] = (s["decels"] * f).round(1)
    s["short_minutes"] = s["minutes"] < SHORT_MINUTES
    roles = {}
    if an.lineup is not None and "role" in an.lineup:
        roles = dict(zip(an.lineup["player"].astype(str), an.lineup["role"].fillna("").astype(str)))
    s["role"] = s["player"].map(roles).fillna("")
    q = an.quality.set_index("player")["flag"]
    s["data_flag"] = s["player"].map(q).fillna("").str.strip(" |")
    return s


def comparison(an, players: list[str]) -> pd.DataFrame:
    """Rows = the chosen players, in the order given, with per-90 metrics and flags."""
    t = per90_table(an).set_index("player")
    cols = ["position", "role", "minutes"] + [c for c, _, _ in PER90] + ["short_minutes", "data_flag"]
    return t.loc[[p for p in players if p in t.index], cols].reset_index()


def position_average(an, position: str, exclude: str | None = None) -> pd.Series | None:
    """Mean per-90 metrics for the other players in the same position (players with short minutes left out)."""
    t = per90_table(an)
    g = t[(t["position"] == position) & (~t["short_minutes"])]
    if exclude:
        g = g[g["player"] != exclude]
    if g.empty:
        return None
    return g[[c for c, _, _ in PER90]].mean().round(1)


def peer_average(an, player: str) -> tuple[pd.Series | None, str]:
    """Average of the player's peers: same specialised role if there are any with enough minutes,
    otherwise same position. Returns (averages, label such as 'other Inverted full-backs')."""
    t = per90_table(an)
    me = t[t["player"] == player]
    if me.empty:
        return None, ""
    me = me.iloc[0]
    others = t[(t["player"] != player) & (~t["short_minutes"])]
    cols = [c for c, _, _ in PER90]
    if me["role"]:
        g = others[others["role"] == me["role"]]
        if len(g):
            return g[cols].mean().round(1), f"other {me['role']}s"
    g = others[others["position"] == me["position"]]
    if len(g):
        return g[cols].mean().round(1), f"other {me['position']}s"
    return None, ""


def _per_second(an, player: str, half: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(an.times.half_length(half)) + 1
    s = an.samples
    g = s[(s["player"] == player) & (s["half"] == half)]
    d, c = np.zeros(n), np.zeros(n)
    if len(g):
        sec = g["sec"].astype(int).clip(0, n - 1).to_numpy()
        d = np.bincount(sec, weights=g["dist"].to_numpy(), minlength=n)[:n]
        c = np.bincount(sec, weights=g["dt_eff"].to_numpy(), minlength=n)[:n]
    return d, c


def player_timeline(an, player: str, window_s: int | None = None) -> pd.DataFrame:
    """Rolling intensity (m/min) for one player across the match; gaps where there isn't enough data."""
    W = window_s or an.settings.window_s
    parts = []
    for half in (1, 2):
        d, c = _per_second(an, player, half)
        if len(d) < W:
            continue
        rs = np.convolve(d, np.ones(W), "valid") / (W / 60)
        rc = np.convolve(c, np.ones(W), "valid")
        rs[rc < an.settings.min_coverage * W] = np.nan
        start = np.arange(len(rs))
        parts.append(pd.DataFrame({"half": half, "start_sec": start,
                                   "minute": (start + W / 2) / 60 + (half - 1) * 45, "m_per_min": rs}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["half", "start_sec", "minute", "m_per_min"])


def team_timeline(an) -> pd.DataFrame:
    t = an.team_series.copy()
    t["minute"] = (t["start_sec"] + an.settings.window_s / 2) / 60 + (t["half"] - 1) * 45
    return t


def player_peaks(an, player: str, n: int = 3, window_s: int | None = None) -> list[dict]:
    """The player's own most intense, non-overlapping spells, in the same shape as the team peaks."""
    W = window_s or an.settings.window_s
    tl = player_timeline(an, player, W).dropna(subset=["m_per_min"])
    row = an.summary.set_index("player").loc[player] if player in set(an.summary["player"]) else None
    own_avg = float(row["m_per_min"]) if row is not None else np.nan
    s = an.samples[an.samples["player"] == player]
    picked: list[tuple[int, int]] = []
    out = []
    for _, r in tl.sort_values("m_per_min", ascending=False).iterrows():
        h, st0 = int(r["half"]), int(r["start_sec"])
        if any(h == ph and abs(st0 - ps) < W for ph, ps in picked):
            continue
        picked.append((h, st0))
        d = window_detail(s, an.efforts, an.times, an.settings, h, st0, st0 + W, [player],
                          float(r["m_per_min"]), own_avg, an.events, rank=len(out) + 1)
        d["player"] = player
        out.append(d)
        if len(out) >= n:
            break
    return sorted(out, key=lambda p: (p["half"], p["start_sec"]))
