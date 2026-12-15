"""Synthetic match context for the sample match, in the formats practitioners actually get.

Writes, next to the sample GPS:
  sample_formations.csv   formation changes (ours and the opposition's)
  sample_goals.csv        goals, for the score / game state
  sample_sportscode.xml   an analyst's Sportscode / Hudl XML export: possession phases,
                          ball out of play, and technical actions labelled with the player
  sample_timeline.csv     the same instances as a simple timeline CSV (start, end, code, player)
  sample_event_data.csv   event data in a generic Wyscout/StatsBomb-like shape

Everything is invented and lines up with the planted spells in the sample GPS:
  1H 12:00-15:00 high press · 1H 38:00-40:30 defensive transition
  2H 58:00-61:00 high press after the switch to 4-4-2 · 2H 82:00-84:00 chasing the game

Usage:
    python tools/make_sample_context.py --out sample_data
"""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

import make_sample_gps as g  # same match times and lineup

V_H1, V_H2 = 3 * 60 + 48, 55 * 60 + 40   # kick-offs in the test video (seconds)
HALF_LEN = {1: g.H1_LEN, 2: g.H2_LEN}

IN_PHASES = ["Build-up", "Progression", "Final third", "Attacking transition"]
OUT_PHASES = ["Mid block", "Low block", "High press", "Defensive transition", "Counter-press"]
# Planted context (half, start s into half, end s, possession, phase)
PLANTED = [
    (1, 12 * 60, 15 * 60, "Out", "High press"),
    (1, 38 * 60, 40 * 60 + 30, "Out", "Defensive transition"),
    (2, 13 * 60, 16 * 60, "Out", "High press"),        # 58:00-61:00
    (2, 37 * 60, 39 * 60, "In", "Final third"),        # 82:00-84:00
]


def segments(rng) -> pd.DataFrame:
    """Alternating possession spells with phases and ball-out-of-play breaks, per half."""
    rows = []
    for half in (1, 2):
        t, n = 0.0, HALF_LEN[half]
        team = "In" if half == 1 else "Out"
        while t < n:
            hit = next((p for p in PLANTED if p[0] == half and p[1] <= t < p[2]), None)
            if hit:
                rows.append((half, t, float(hit[2]), hit[3], hit[4]))
                t = float(hit[2])
                team = "In" if hit[3] == "Out" else "Out"
                continue
            nxt = min([p[1] for p in PLANTED if p[0] == half and p[1] > t] + [n])
            if rng.random() < 0.22:   # ball out of play
                dur = min(rng.uniform(6, 28), nxt - t)
                rows.append((half, t, t + dur, "Dead", "Ball out of play"))
            else:
                dur = min(rng.uniform(8, 45), nxt - t)
                phase = rng.choice(IN_PHASES if team == "In" else OUT_PHASES,
                                   p=[.35, .3, .2, .15] if team == "In" else [.35, .25, .15, .15, .10])
                rows.append((half, t, t + dur, team, phase))
                team = "Out" if team == "In" else "In"
            t += dur
    return pd.DataFrame(rows, columns=["half", "start", "end", "possession", "phase"])


def efforts_from_gps(gps_csv: Path) -> pd.DataFrame:
    """High-intensity runs (>= 5.5 m/s for >= 1 s) from the sample GPS, in seconds into each half."""
    df = pd.read_csv(gps_csv, comment="#")
    df["t"] = pd.to_datetime(df["Timestamp"])
    out = []
    for half, ko in ((1, g.H1_KO), (2, g.H2_KO)):
        h = df[(df["t"] >= ko) & (df["t"] < ko + pd.Timedelta(seconds=HALF_LEN[half]))].copy()
        h["sec"] = (h["t"] - ko).dt.total_seconds()
        for p, d in h.groupby("Player Name"):
            above = d["Velocity (m/s)"].to_numpy() >= 5.5
            sec = d["sec"].to_numpy()
            edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                if sec[b - 1] - sec[a] >= 1.0:
                    out.append((p, half, sec[a], sec[b - 1]))
    return pd.DataFrame(out, columns=["player", "half", "start", "end"])


def on_pitch(player: str, half: int, sec: float) -> bool:
    on, off = g.LINEUP[player]
    m = sec / 60 + (half - 1) * 45
    return on <= m < off


def technical(rng, seg: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """On-ball actions at the end of some runs, so 'what did the run end in' has answers."""
    rows = []
    for _, r in runs.iterrows():
        if r["player"] == "Player 01" or not on_pitch(r["player"], r["half"], r["end"]):
            continue
        s = seg[(seg["half"] == r["half"]) & (seg["start"] <= r["end"]) & (seg["end"] > r["end"])]
        poss = s["possession"].iloc[0] if len(s) else "Dead"
        if poss == "In" and rng.random() < 0.42:
            action = rng.choice(["Pass", "Cross", "Shot", "Dribble"], p=[.55, .2, .1, .15])
        elif poss == "Out" and rng.random() < 0.33:
            action = rng.choice(["Duel", "Tackle", "Interception", "Regain"], p=[.4, .2, .2, .2])
        else:
            continue
        rows.append((r["half"], float(r["end"] + rng.uniform(0.0, 1.2)), r["player"], action))
    return pd.DataFrame(rows, columns=["half", "sec", "player", "action"])


def vt(half: int, sec: float) -> float:
    return (V_H1 if half == 1 else V_H2) + sec


def write_sportscode_xml(path: Path, seg: pd.DataFrame, tech: pd.DataFrame) -> None:
    code = {"In": "In possession", "Out": "Out of possession", "Dead": "Ball out of play"}
    lines = ["<?xml version=\"1.0\" encoding=\"utf-8\"?>", "<file>", "<SESSION_INFO><start_time>2026-01-10 19:31:12</start_time>"
             "</SESSION_INFO>", "<ALL_INSTANCES>"]
    i = 0
    for _, r in seg.iterrows():
        i += 1
        label = (f"<label><group>Phase</group><text>{escape(r['phase'])}</text></label>"
                 if r["possession"] != "Dead" else "")
        lines.append(f"<instance><ID>{i}</ID><start>{vt(r['half'], r['start']):.2f}</start>"
                     f"<end>{vt(r['half'], r['end']):.2f}</end><code>{code[r['possession']]}</code>{label}</instance>")
    for _, r in tech.iterrows():
        i += 1
        lines.append(f"<instance><ID>{i}</ID><start>{vt(r['half'], r['sec']) - 1:.2f}</start>"
                     f"<end>{vt(r['half'], r['sec']) + 2:.2f}</end><code>{r['action']}</code>"
                     f"<label><group>Player</group><text>{escape(r['player'])}</text></label></instance>")
    lines += ["</ALL_INSTANCES>", "</file>"]
    path.write_text("\n".join(lines))


def write_timeline_csv(path: Path, seg: pd.DataFrame, tech: pd.DataFrame) -> None:
    def hms(s):
        s = int(round(s))
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    rows = [{"Start": hms(vt(r["half"], r["start"])), "End": hms(vt(r["half"], r["end"])),
             "Code": r["phase"] if r["possession"] != "Dead" else "Ball out of play", "Player": ""}
            for _, r in seg.iterrows()]
    rows += [{"Start": hms(vt(r["half"], r["sec"]) - 1), "End": hms(vt(r["half"], r["sec"]) + 2),
              "Code": r["action"], "Player": r["player"]} for _, r in tech.iterrows()]
    pd.DataFrame(rows).to_csv(path, index=False)


def write_event_data(path: Path, rng, seg: pd.DataFrame, tech: pd.DataFrame) -> None:
    """Generic event data: one row per event, with the team in possession."""
    ours = [p for p in g.LINEUP if p != "Player 01"]
    rows = []
    for _, r in seg.iterrows():
        if r["possession"] == "Dead":
            rows.append((r["half"], r["start"], "Sample FC" if rng.random() < .5 else "Sample Opposition",
                         "Ball out", "", ""))
            continue
        team = "Sample FC" if r["possession"] == "In" else "Sample Opposition"
        t = r["start"]
        while t < r["end"]:
            if team == "Sample FC":
                pool = [p for p in ours if on_pitch(p, r["half"], t)]
                player = rng.choice(pool) if pool else ""
            else:
                player = f"Opponent {rng.integers(2, 12)}"
            rows.append((r["half"], t, team, "Pass", player, team))
            t += rng.uniform(2.5, 6.0)
    for _, r in tech.iterrows():
        s = seg[(seg["half"] == r["half"]) & (seg["start"] <= r["sec"]) & (seg["end"] > r["sec"])]
        poss = ("Sample FC" if s["possession"].iloc[0] == "In" else "Sample Opposition") if len(s) else ""
        rows.append((r["half"], r["sec"], "Sample FC", r["action"], r["player"], poss))
    ev = pd.DataFrame(rows, columns=["period", "sec", "team", "type", "player", "possession_team"])
    total = ev["sec"] + (ev["period"] - 1) * 45 * 60
    ev["minute"] = (total // 60).astype(int)
    ev["second"] = (total % 60).round(1)
    ev = ev.sort_values(["period", "sec"])
    ev[["period", "minute", "second", "team", "type", "player", "possession_team"]].to_csv(path, index=False)


def main(out: Path, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    seg = segments(rng)
    runs = efforts_from_gps(out / "sample_gps_10hz.csv")
    tech = technical(rng, seg, runs)
    pd.DataFrame([
        {"half": 1, "clock": "00:00", "our_formation": "4-3-3", "opp_formation": "4-2-3-1"},
        {"half": 2, "clock": "58:20", "our_formation": "4-4-2", "opp_formation": "4-2-3-1"},
        {"half": 2, "clock": "75:00", "our_formation": "4-4-2", "opp_formation": "5-4-1"},
    ]).to_csv(out / "sample_formations.csv", index=False)
    pd.DataFrame([
        {"half": 1, "clock": "23:10", "team": "them"},
        {"half": 2, "clock": "61:30", "team": "us"},
        {"half": 2, "clock": "70:05", "team": "them"},
        {"half": 2, "clock": "88:40", "team": "us"},
    ]).to_csv(out / "sample_goals.csv", index=False)
    write_sportscode_xml(out / "sample_sportscode.xml", seg, tech)
    write_timeline_csv(out / "sample_timeline.csv", seg, tech)
    write_event_data(out / "sample_event_data.csv", rng, seg, tech)
    print(f"Wrote context: {len(seg)} phase instances, {len(tech)} technical actions "
          f"(Sportscode XML, timeline CSV, event data), formations and goals")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sample_data")
    main(Path(ap.parse_args().out))
