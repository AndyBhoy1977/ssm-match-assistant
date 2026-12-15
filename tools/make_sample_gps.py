"""Generate a realistic *synthetic* 10Hz GPS export for testing the pipeline.

No real player data. Output looks like a typical provider export (one long CSV,
one row per player per sample) and deliberately includes the messy parts real
files have:
  - units recording from before kick-off until after full time (warm-up, half-time, bench)
  - substitutes wearing units on the bench, so a lineup file is needed for minutes
  - a signal dropout for one player and speed glitches for another
  - four high-intensity spells at known match times, so you can check that the
    pipeline finds them

Usage:
    python tools/make_sample_gps.py --out sample_data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HZ = 10
DATE = "2026-01-10"
UNIT_START = pd.Timestamp(f"{DATE} 19:20:00")
H1_KO = pd.Timestamp(f"{DATE} 19:35:00")
H1_LEN = 47 * 60 + 12
H2_KO = pd.Timestamp(f"{DATE} 20:37:30")
H2_LEN = 48 * 60 + 40
UNIT_END = pd.Timestamp(f"{DATE} 21:30:00")

# Known intense spells (half, start "MM:SS" match clock, end, multiplier)
SPELLS = [
    (1, "12:00", "15:00", 1.55),
    (1, "38:00", "40:30", 1.45),
    (2, "58:00", "61:00", 1.65),
    (2, "82:00", "84:00", 1.6),
]

# name, position, top-speed (m/s), work-rate multiplier
SQUAD = [
    ("Player 01", "GK", 6.5, 0.45),
    ("Player 02", "FB", 8.4, 1.05),
    ("Player 03", "CB", 7.8, 0.92),
    ("Player 04", "CB", 7.6, 0.90),
    ("Player 05", "FB", 8.5, 1.07),
    ("Player 06", "CM", 7.6, 1.12),
    ("Player 07", "CM", 7.9, 1.10),
    ("Player 08", "CM", 8.0, 1.08),
    ("Player 09", "W", 8.8, 1.02),
    ("Player 10", "ST", 8.7, 0.98),
    ("Player 11", "W", 8.9, 1.03),
    ("Player 12", "W", 8.7, 1.03),
    ("Player 13", "ST", 8.5, 1.00),
    ("Player 14", "CM", 7.8, 1.10),
]
# (on, off) in match minutes; subs: 12 for 09 at 60', 13 for 10 at 70', 14 for 08 at 80'
FULL = 45 + H2_LEN / 60  # end of match in match minutes
LINEUP = {
    "Player 01": (0, FULL), "Player 02": (0, FULL), "Player 03": (0, FULL),
    "Player 04": (0, FULL), "Player 05": (0, FULL), "Player 06": (0, FULL),
    "Player 07": (0, FULL), "Player 08": (0, 80), "Player 09": (0, 60),
    "Player 10": (0, 70), "Player 11": (0, FULL),
    "Player 12": (60, FULL), "Player 13": (70, FULL), "Player 14": (80, FULL),
}

# Specialised roles (optional lineup column): finer than position
ROLES = {
    "Player 01": "Goalkeeper", "Player 02": "Overlapping full-back", "Player 03": "Ball-playing centre-back",
    "Player 04": "Stopper centre-back", "Player 05": "Inverted full-back", "Player 06": "Holding midfielder",
    "Player 07": "Box-to-box midfielder", "Player 08": "Advanced playmaker", "Player 09": "Inside forward",
    "Player 10": "Target forward", "Player 11": "Touchline winger", "Player 12": "Inside forward",
    "Player 13": "Pressing forward", "Player 14": "Box-to-box midfielder",
}


def clock_to_s(c: str) -> int:
    m, s = c.split(":")
    return int(m) * 60 + int(s)


def match_minute(t_s: np.ndarray) -> np.ndarray:
    """Seconds since UNIT_START -> match minute (NaN outside play)."""
    h1 = (H1_KO - UNIT_START).total_seconds()
    h2 = (H2_KO - UNIT_START).total_seconds()
    mm = np.full(t_s.shape, np.nan)
    a = (t_s >= h1) & (t_s < h1 + H1_LEN)
    b = (t_s >= h2) & (t_s < h2 + H2_LEN)
    mm[a] = (t_s[a] - h1) / 60
    mm[b] = 45 + (t_s[b] - h2) / 60
    return mm


def team_intensity(mm: np.ndarray) -> np.ndarray:
    inten = np.ones_like(mm)
    inten[np.isnan(mm)] = np.nan
    late = mm > 70
    inten[late] *= 1 - (mm[late] - 70) * 0.006  # gentle late decline
    for half, a, b, mult in SPELLS:
        a_m, b_m = clock_to_s(a) / 60, clock_to_s(b) / 60
        ramp = np.clip(np.minimum(mm - a_m, b_m - mm) / 0.5, 0, 1)  # 30s ramps
        inten = inten * (1 + (mult - 1) * np.nan_to_num(ramp))
    return inten


def player_speed(rng, n1: int, mm: np.ndarray, pos: str, vmax: float, work: float,
                 on: float, off: float) -> np.ndarray:
    """1Hz speed trace for one player."""
    inten = team_intensity(mm)
    playing = ~np.isnan(mm) & (mm >= on) & (mm < off)
    v = np.zeros(n1)

    # Off-pitch: standing / walking (warm-up has some jogging)
    warm = (~playing) & (np.arange(n1) < (H1_KO - UNIT_START).total_seconds() - 120)
    v[:] = np.abs(rng.normal(0.5, 0.35, n1))
    v[warm] = np.abs(rng.normal(2.0, 0.9, warm.sum()))

    # On-pitch: Markov states with durations
    states = np.array([0.4, 1.3, 2.6, 3.9])  # stand, walk, jog, run (m/s)
    i = 0
    idx = np.where(playing)[0]
    if len(idx):
        seg = v.copy()
        t = idx[0]
        end = idx[-1]
        while t <= end:
            if not playing[t]:
                t += 1
                continue
            f = inten[t] * work
            p = np.array([0.18, 0.42, 0.28, 0.12]) * np.array([1 / f, 1 / f ** 0.5, f, f ** 1.6])
            p /= p.sum()
            s = rng.choice(4, p=p)
            dur = int(rng.integers(3, 14))
            seg[t:t + dur] = states[s] + rng.normal(0, 0.25, len(seg[t:t + dur]))
            t += dur
            # high-speed efforts, more likely in intense spells
            if pos != "GK" and rng.random() < 0.16 * f ** 2.4:
                d = int(rng.integers(2, 7))
                peak = rng.uniform(5.0, vmax) if rng.random() < 0.8 else rng.uniform(6.8, vmax)
                shape = np.sin(np.linspace(0.2, np.pi - 0.2, d)) * peak
                seg[t:t + d] = np.maximum(seg[t:t + d], shape[: len(seg[t:t + d])])
                t += d
        v[playing] = seg[playing]
    return np.clip(v, 0, None)


def main(out: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    total_s = int((UNIT_END - UNIT_START).total_seconds())
    t1 = np.arange(total_s, dtype=float)
    mm1 = match_minute(t1)
    t10 = np.arange(total_s * HZ) / HZ
    frames = []
    for name, pos, vmax, work in SQUAD:
        on, off = LINEUP[name]
        v1 = player_speed(rng, total_s, mm1, pos, vmax, work, on, off)
        # smooth & upsample to 10Hz with sensor noise
        k = np.array([0.15, 0.7, 0.15])
        v1 = np.convolve(v1, k, mode="same")
        v10 = np.interp(t10, t1, v1) + rng.normal(0, 0.06, len(t10))
        v10 = np.clip(v10, 0, None)
        keep = np.ones(len(t10), bool)
        if name == "Player 07":  # 2.5 min signal dropout in 1st half (25:00-27:30)
            h1 = (H1_KO - UNIT_START).total_seconds()
            keep &= ~((t10 >= h1 + 25 * 60) & (t10 < h1 + 27.5 * 60))
        if name == "Player 10":  # a handful of implausible spikes
            spikes = rng.choice(len(t10), 12, replace=False)
            v10[spikes] = rng.uniform(12, 15, 12)
        ts = UNIT_START + pd.to_timedelta(t10[keep], unit="s")
        frames.append(pd.DataFrame({
            "Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-5],
            "Player Name": name,
            "Velocity (m/s)": np.round(v10[keep], 2),
        }))
    df = pd.concat(frames, ignore_index=True)
    gps_path = out / "sample_gps_10hz.csv"
    with open(gps_path, "w") as f:
        # metadata lines like many provider exports
        f.write("# Synthetic GPS export - test data only, not real players\n")
        f.write(f"# Session: Sample Match,Date: {DATE}\n")
        df.to_csv(f, index=False)

    pos = {n: p for n, p, *_ in SQUAD}
    pd.DataFrame([
        {"player": n, "position": pos[n], "role": ROLES[n], "on_min": a, "off_min": round(b, 2)}
        for n, (a, b) in LINEUP.items()
    ]).to_csv(out / "sample_lineup.csv", index=False)

    pd.DataFrame([
        {"half": 1, "clock": "11:50", "label": "Opposition goal kick - we press high"},
        {"half": 1, "clock": "13:35", "label": "Turnover in midfield - counter attack"},
        {"half": 1, "clock": "39:10", "label": "Defensive transition after losing ball"},
        {"half": 2, "clock": "58:20", "label": "Change of shape - 4-4-2 high press"},
        {"half": 2, "clock": "60:05", "label": "Shot on target (us)"},
        {"half": 2, "clock": "82:40", "label": "Chasing equaliser - long balls"},
    ]).to_csv(out / "sample_events.csv", index=False)

    print(f"Wrote {gps_path} ({len(df):,} rows), sample_lineup.csv, sample_events.csv")
    print("GPS clock: 1H KO 19:35:00, 1H end 20:22:12, 2H KO 20:37:30, 2H end 21:26:10")
    print("Known intense spells:", ", ".join(f"{h}H {a}-{b}" for h, a, b, _ in SPELLS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sample_data")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(Path(a.out), a.seed)
