"""Match context: formation, possession, phase of play, game state, ball in play and on-ball actions.

Works with whatever a practitioner has:
  - a Sportscode / Hudl XML export from an analyst        -> parse_sportscode_xml
  - a simple timeline CSV (start, end, code[, player])     -> parse_timeline_csv
  - event data (Wyscout / StatsBomb / Opta style)          -> events_to_context
  - nothing: formations and goals typed in by hand still work, and every layer that needs
    more says so instead of guessing.

Everything is turned into one per-second timeline per half, so any GPS number can be split by it.
Inspired by Bradley & Ade (2018), Ju et al. (2022, 2023) and Bradley's FIFA World Cup 2022 analysis.
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sync import MatchTimes, parse_hms

IN, OUT, DEAD, UNKNOWN = "In possession", "Out of possession", "Ball out of play", "Unknown"
USES = ["Phase of play", "Ball out of play", "On-ball action", "Ignore"]

# keyword rules, checked in order: (keywords, use, possession)
_RULES = [
    (("out of play", "ball out", "stoppage", "dead ball", "goal kick", "throw-in", "throw in"), "Ball out of play", DEAD),
    (("defensive transition", "negative transition", "transition to defend", "counter-press", "counter press",
      "counterpress", "gegenpress", "high press", "pressing", "press", "mid block", "low block", "block",
      "out of possession", "defending", "defence", "defense", "recovery"), "Phase of play", OUT),
    (("attacking transition", "positive transition", "transition to attack", "counter attack", "counter-attack",
      "build-up", "build up", "buildup", "progression", "final third", "attack", "in possession",
      "possession", "set piece for"), "Phase of play", IN),
    (("pass", "cross", "shot", "dribble", "duel", "tackle", "interception", "regain", "header", "clearance",
      "carry", "save", "foul", "block shot", "take on", "take-on"), "On-ball action", ""),
]
_GENERIC = {"in possession", "out of possession", "possession", "ball out of play"}


def classify_code(code: str) -> tuple[str, str]:
    """Best guess at what an analyst's code means: (use, possession)."""
    c = str(code).lower().strip()
    for words, use, poss in _RULES:
        if any(w in c for w in words):
            return use, poss
    return "Ignore", ""


def default_mapping(codes) -> pd.DataFrame:
    rows = []
    for c in sorted(set(map(str, codes))):
        use, poss = classify_code(c)
        rows.append({"code": c, "use_as": use, "possession": poss})
    return pd.DataFrame(rows, columns=["code", "use_as", "possession"])


# ------------------------------------------------------------------ reading analyst exports
def _read(src) -> str:
    if hasattr(src, "read"):
        data = src.read()
        if hasattr(src, "seek"):
            src.seek(0)
        return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return open(src, encoding="utf-8", errors="replace").read()


def parse_sportscode_xml(src) -> pd.DataFrame:
    """Sportscode / Hudl XML export -> instances: start, end (video s), code, phase_label, player."""
    root = ET.fromstring(_read(src))
    rows = []
    for inst in root.iter("instance"):
        try:
            start = float(inst.findtext("start", "nan"))
            end = float(inst.findtext("end", "nan"))
        except ValueError:
            continue
        code = (inst.findtext("code") or "").strip()
        phase = player = ""
        for lab in inst.findall("label"):
            grp = (lab.findtext("group") or "").strip().lower()
            txt = (lab.findtext("text") or "").strip()
            if grp in ("phase", "phases", "phase of play", "moment", "game moment"):
                phase = txt
            elif grp in ("player", "players", "name") and not player:
                player = txt
        rows.append({"start": start, "end": end, "code": code, "phase_label": phase, "player": player})
    return pd.DataFrame(rows, columns=["start", "end", "code", "phase_label", "player"])


def parse_timeline_csv(df: pd.DataFrame, start_col: str, end_col: str, code_col: str,
                       player_col: str | None = None, phase_col: str | None = None) -> pd.DataFrame:
    """A timeline CSV (Hudl, Sportscode, Nacsport, LongoMatch...) with video times in s or h:mm:ss."""
    to_s = lambda v: float(v) if re.fullmatch(r"\s*[\d.]+\s*", str(v)) else parse_hms(str(v))
    out = pd.DataFrame({
        "start": df[start_col].map(to_s), "end": df[end_col].map(to_s),
        "code": df[code_col].fillna("").astype(str).str.strip(),
        "phase_label": df[phase_col].fillna("").astype(str) if phase_col else "",
        "player": df[player_col].fillna("").astype(str).str.strip() if player_col else "",
    })
    return out.dropna(subset=["start", "end"])


def video_to_match(times: MatchTimes, t: float) -> tuple[int, float] | None:
    """Video time -> (half, seconds into half); None outside play or without video kick-offs."""
    if times.v_h1_kickoff is None or times.v_h2_kickoff is None:
        return None
    if t >= times.v_h2_kickoff:
        sec = t - times.v_h2_kickoff
        return (2, sec) if sec <= times.half_length(2) else None
    if t >= times.v_h1_kickoff:
        sec = t - times.v_h1_kickoff
        return (1, sec) if sec <= times.half_length(1) else None
    return None


def instances_to_context(inst: pd.DataFrame, times: MatchTimes, mapping: pd.DataFrame,
                         players: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyst instances + code mapping -> (segments, on-ball actions), in match time."""
    if times.v_h1_kickoff is None or times.v_h2_kickoff is None:
        raise ValueError("Analyst exports use video time: enter both video kick-off times on the main page first.")
    m = mapping.set_index("code")
    segs, acts = [], []
    for _, r in inst.iterrows():
        if r["code"] not in m.index:
            continue
        use, poss = m.loc[r["code"], "use_as"], m.loc[r["code"], "possession"]
        a, b = video_to_match(times, r["start"]), video_to_match(times, r["end"])
        if use == "On-ball action":
            mid = video_to_match(times, (r["start"] + r["end"]) / 2)
            if mid and r["player"] and (players is None or r["player"] in players):
                acts.append({"half": mid[0], "sec": mid[1], "player": r["player"], "action": r["code"]})
            continue
        if use not in ("Phase of play", "Ball out of play") or not (a or b):
            continue
        half = (a or b)[0]
        s0 = a[1] if a and a[0] == half else 0.0
        s1 = b[1] if b and b[0] == half else times.half_length(half)
        if use == "Ball out of play":
            poss, phase = DEAD, ""
        else:
            phase = r["phase_label"] or ("" if r["code"].lower() in _GENERIC else r["code"])
        segs.append({"half": half, "start": s0, "end": s1, "possession": poss or UNKNOWN, "phase": phase})
    return (pd.DataFrame(segs, columns=["half", "start", "end", "possession", "phase"]),
            pd.DataFrame(acts, columns=["half", "sec", "player", "action"]))


def events_to_context(ev: pd.DataFrame, cols: dict, our_team: str, dead_types: list[str],
                      action_types: list[str], minutes_reset_each_half: bool = False,
                      max_gap: float = 20.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Event data -> (possession segments, on-ball actions). cols maps period/minute/second/team/type/
    player/possession_team to the file's column names (possession_team and player optional)."""
    e = pd.DataFrame({
        "period": pd.to_numeric(ev[cols["period"]], errors="coerce"),
        "minute": pd.to_numeric(ev[cols["minute"]], errors="coerce"),
        "second": pd.to_numeric(ev[cols["second"]], errors="coerce"),
        "team": ev[cols["team"]].astype(str),
        "type": ev[cols["type"]].astype(str),
        "player": ev[cols["player"]].fillna("").astype(str) if cols.get("player") else "",
        "poss": ev[cols["possession_team"]].fillna("").astype(str) if cols.get("possession_team") else "",
    }).dropna(subset=["period", "minute", "second"])
    e = e[e["period"].isin([1, 2])]
    e["half"] = e["period"].astype(int)
    total = e["minute"] * 60 + e["second"]
    e["sec"] = total if minutes_reset_each_half else total - (e["half"] - 1) * 45 * 60
    e = e.sort_values(["half", "sec"]).reset_index(drop=True)
    owner = np.where(e["poss"] != "", e["poss"], e["team"])
    e["state"] = np.where(e["type"].isin(dead_types), DEAD, np.where(owner == our_team, IN, OUT))
    segs = []
    for half, g in e.groupby("half"):
        t, st = g["sec"].to_numpy(), g["state"].to_numpy()
        for i in range(len(g)):
            end = t[i + 1] if i + 1 < len(g) else t[i] + 5
            if end - t[i] > max_gap:  # a long silence: don't guess
                end = t[i] + 5
            segs.append({"half": half, "start": float(t[i]), "end": float(end), "possession": st[i], "phase": ""})
    acts = e[(e["team"] == our_team) & e["type"].isin(action_types) & (e["player"] != "")]
    return (pd.DataFrame(segs, columns=["half", "start", "end", "possession", "phase"]),
            acts.rename(columns={"type": "action"})[["half", "sec", "player", "action"]].reset_index(drop=True))


# ------------------------------------------------------------------ the per-second timeline
@dataclass
class MatchContext:
    timeline: pd.DataFrame                    # half, sec, possession, phase, our/opp formation, score, game_state
    actions: pd.DataFrame                     # half, sec, player, action
    info: dict = field(default_factory=dict)  # opponent, venue, opposition level
    sources: list[str] = field(default_factory=list)

    @property
    def has_possession(self) -> bool:
        return bool((self.timeline["possession"] != UNKNOWN).mean() > 0.5)

    @property
    def has_phases(self) -> bool:
        return bool((self.timeline["phase"] != "").mean() > 0.3)

    @property
    def has_formations(self) -> bool:
        return bool((self.timeline["our_formation"] != "").any())

    @property
    def has_score(self) -> bool:
        return bool((self.timeline["game_state"] != UNKNOWN).any())


def _clock_to_half_sec(half: int, clock: str) -> float:
    return parse_hms(clock) - (int(half) - 1) * 45 * 60


def build_context(times: MatchTimes, formations: pd.DataFrame | None = None, goals: pd.DataFrame | None = None,
                  segments: pd.DataFrame | None = None, actions: pd.DataFrame | None = None,
                  info: dict | None = None, sources: list[str] | None = None) -> MatchContext:
    parts = []
    for half in (1, 2):
        n = int(times.half_length(half)) + 1
        parts.append(pd.DataFrame({"half": half, "sec": np.arange(n), "possession": UNKNOWN, "phase": "",
                                   "our_formation": "", "opp_formation": "", "score_us": 0, "score_them": 0}))
    tl = pd.concat(parts, ignore_index=True)
    key = tl["half"] * 100000 + tl["sec"]

    if segments is not None and len(segments):
        for _, s in segments.sort_values(["half", "start"]).iterrows():
            m = (tl["half"] == s["half"]) & (tl["sec"] >= np.floor(s["start"])) & (tl["sec"] < np.ceil(s["end"]))
            tl.loc[m, "possession"] = s["possession"]
            if s["phase"]:
                tl.loc[m, "phase"] = s["phase"]
    if formations is not None and len(formations):
        f = formations.copy()
        f["k"] = f["half"].astype(int) * 100000 + [_clock_to_half_sec(h, c) for h, c in zip(f["half"], f["clock"])]
        for _, r in f.sort_values("k").iterrows():
            m = key >= r["k"]
            tl.loc[m, "our_formation"] = str(r.get("our_formation", "") or "")
            tl.loc[m, "opp_formation"] = str(r.get("opp_formation", "") or "")
    if goals is not None:
        for _, r in goals.iterrows():
            k = int(r["half"]) * 100000 + _clock_to_half_sec(r["half"], r["clock"])
            col = "score_us" if str(r["team"]).lower() in ("us", "our", "ours", "for") else "score_them"
            tl.loc[key >= k, col] += 1
        d = tl["score_us"] - tl["score_them"]
        tl["game_state"] = np.where(d > 0, "Winning", np.where(d < 0, "Losing", "Drawing"))
    else:
        tl["game_state"] = UNKNOWN
    acts = actions if actions is not None else pd.DataFrame(columns=["half", "sec", "player", "action"])
    return MatchContext(tl, acts.reset_index(drop=True), info or {}, sources or [])


# ------------------------------------------------------------------ splitting the numbers
def _attach(an, ctx: MatchContext, cols=("possession", "phase", "our_formation", "opp_formation", "game_state")):
    """GPS samples (on-pitch, match time) with the context of the second they fall in."""
    s = an.samples[["player", "half", "sec", "dist", "dt_eff", "speed"]].copy()
    tl = ctx.timeline.set_index(["half", "sec"])
    idx = pd.MultiIndex.from_arrays([s["half"].to_numpy(), s["sec"].astype(int).to_numpy()])
    for c in cols:
        s[c] = tl[c].reindex(idx).to_numpy()
    return s


def _group_of(an, players: pd.Series, level: str) -> pd.Series:
    if level == "player":
        return players
    if an.lineup is None:
        return pd.Series("All", index=players.index)
    col = "role" if level == "role" and "role" in an.lineup else "position"
    m = dict(zip(an.lineup["player"].astype(str), an.lineup[col].fillna("").astype(str)))
    return players.map(m).replace("", "Unassigned")


def context_split(an, ctx: MatchContext, by: str, level: str = "team") -> pd.DataFrame:
    """Rates per minute *spent in each context*, so a phase you were rarely in isn't under-counted.
    by: possession | phase | our_formation | opp_formation | game_state.
    level: team (outfield) | position | role | player."""
    st = an.settings
    s = _attach(an, ctx)
    gk = set()
    if an.lineup is not None:
        gk = set(an.lineup.loc[an.lineup["position"].str.upper() == "GK", "player"].astype(str))
    s = s[~s["player"].isin(gk)]
    s = s[s[by].notna() & (s[by] != "") & (s[by] != UNKNOWN)]
    if s.empty:
        return pd.DataFrame()
    s["group"] = "Team (outfield)" if level == "team" else _group_of(an, s["player"], level)
    s["hsr"] = np.where(s["speed"] >= st.hsr, s["dist"], 0.0)
    s["spr"] = np.where(s["speed"] >= st.sprint, s["dist"], 0.0)
    g = s.groupby(["group", by]).agg(minutes=("dt_eff", lambda x: x.sum() / 60), dist=("dist", "sum"),
                                     hsr=("hsr", "sum"), spr=("spr", "sum")).reset_index()
    # accels / decels counted where they start
    for kind in ("accel", "decel"):
        e = an.efforts[kind]
        e = e[~e["player"].isin(gk)].copy()
        if len(e):
            tl = ctx.timeline.set_index(["half", "sec"])[by]
            e[by] = tl.reindex(pd.MultiIndex.from_arrays([e["half"].to_numpy(), e["start"].astype(int).to_numpy()])).to_numpy()
            e["group"] = "Team (outfield)" if level == "team" else _group_of(an, e["player"].astype(str), level)
            n = e.groupby(["group", by]).size().rename(kind + "s")
            g = g.merge(n, left_on=["group", by], right_index=True, how="left")
        else:
            g[kind + "s"] = 0
    g = g.fillna({"accels": 0, "decels": 0})
    mins = g["minutes"].replace(0, np.nan)
    tot = g.groupby("group")["minutes"].transform("sum")
    out = pd.DataFrame({
        "group": g["group"], by: g[by],
        "share_of_time_pct": (100 * g["minutes"] / tot).round(1),
        "player_minutes": g["minutes"].round(1),
        "m_per_min": (g["dist"] / mins).round(1),
        "hsr_m_per_min": (g["hsr"] / mins).round(2),
        "sprint_m_per_min": (g["spr"] / mins).round(2),
        "accels_per_10min": (10 * g["accels"] / mins).round(2),
        "decels_per_10min": (10 * g["decels"] / mins).round(2),
    })
    return out.sort_values(["group", "share_of_time_pct"], ascending=[True, False]).reset_index(drop=True)


def ball_in_play(an, ctx: MatchContext) -> dict | None:
    """Ball-in-play minutes and intensity per ball-in-play minute. None without possession data."""
    if not ctx.has_possession:
        return None
    tl = ctx.timeline
    halves = {}
    for h in (1, 2):
        t = tl[tl["half"] == h]
        known = t["possession"] != UNKNOWN
        bip = float((t["possession"].isin([IN, OUT])).sum() / 60)
        halves[h] = {"minutes": round(len(t) / 60, 1), "ball_in_play_min": round(bip, 1),
                     "ball_in_play_pct": round(100 * bip / max(float(known.sum()) / 60, 1e-9), 1)}
    s = _attach(an, ctx, cols=("possession",))
    s["bip"] = s["possession"].isin([IN, OUT])
    st = an.settings
    rows = []
    for p, g in s.groupby("player"):
        b = g[g["bip"]]
        mins_all, mins_bip = g["dt_eff"].sum() / 60, b["dt_eff"].sum() / 60
        if mins_bip <= 0:
            continue
        rows.append({"player": p, "m_per_min": round(g["dist"].sum() / mins_all, 1),
                     "m_per_bip_min": round(b["dist"].sum() / mins_bip, 1),
                     "hsr_per_bip_min": round(b.loc[b["speed"] >= st.hsr, "dist"].sum() / mins_bip, 2),
                     "bip_minutes": round(mins_bip, 1)})
    return {"halves": halves, "players": pd.DataFrame(rows)}


def team_rate(an, half: int, s0: float, s1: float) -> float | None:
    """Mean outfield m/min between s0 and s1 seconds into a half."""
    gk = set()
    if an.lineup is not None:
        gk = set(an.lineup.loc[an.lineup["position"].str.upper() == "GK", "player"].astype(str))
    s = an.samples
    w = s[(s["half"] == half) & (s["sec"] >= s0) & (s["sec"] < s1) & ~s["player"].isin(gk)]
    t = w["dt_eff"].sum()
    return float(w["dist"].sum() / t * 60) if t > 0 else None


def peak_aftermath(an, next_s: int = 300, efforts: pd.DataFrame | None = None,
                   labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """What follows each peak spell: team intensity over the next `next_s` seconds against the spell
    and the match average (Ju et al., 2022: transient decrements after intense passages)."""
    rows = []
    for p in an.peaks:
        s0 = p["end_sec"]
        s1 = min(s0 + next_s, an.times.half_length(p["half"]))
        nxt = team_rate(an, p["half"], s0, s1) if s1 - s0 >= 60 else None
        row = {"spell": f"{p['clock_start']}-{p['clock_end']}", "rank": p["rank"], "spell_m_per_min": p["team_mpm"],
               "next_window": f"{MatchTimes.clock_label(p['half'], s0)}-{MatchTimes.clock_label(p['half'], s1)}",
               "next_m_per_min": None if nxt is None else round(nxt, 1),
               "vs_spell_pct": None if nxt is None else round(100 * (nxt / p["team_mpm"] - 1), 0),
               "vs_match_avg_pct": None if nxt is None or not p["match_avg_mpm"] else round(100 * (nxt / p["match_avg_mpm"] - 1), 0)}
        if efforts is not None and labels is not None and len(labels) and nxt is not None:
            e = efforts.merge(labels[["effort_id", "category"]], on="effort_id")
            w = e[(e["half"] == p["half"]) & (e["start"] >= s0) & (e["start"] < s1) & (e["category"] != "Not visible")]
            top = w["category"].value_counts().head(3)
            row["coded_actions_after"] = ", ".join(f"{c} ({n})" for c, n in top.items())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["rank"]).reset_index(drop=True) if rows else pd.DataFrame()


def effort_context(efforts: pd.DataFrame, ctx: MatchContext, before: float = 1.0, after: float = 2.5) -> pd.DataFrame:
    """Each effort with the context where it started and the on-ball action it ended in, if any."""
    e = efforts.copy()
    tl = ctx.timeline.set_index(["half", "sec"])
    idx = pd.MultiIndex.from_arrays([e["half"].to_numpy(), e["start"].astype(int).to_numpy()])
    for c in ("possession", "phase", "our_formation", "game_state"):
        e[c] = tl[c].reindex(idx).to_numpy()
    e["ends_in"] = ""
    a = ctx.actions
    if len(a):
        for (p, h), g in e.groupby(["player", "half"]):
            acts = a[(a["player"] == p) & (a["half"] == h)]
            if acts.empty:
                continue
            for i, r in g.iterrows():
                m = acts[(acts["sec"] >= r["end"] - before) & (acts["sec"] <= r["end"] + after)]
                if len(m):
                    e.at[i, "ends_in"] = m.iloc[0]["action"]
    return e


def spell_context(ctx: MatchContext, half: int, s0: float, s1: float) -> dict:
    """Share of a spell by possession and phase, the formations and the score: for prompts and reports."""
    t = ctx.timeline[(ctx.timeline["half"] == half) & (ctx.timeline["sec"] >= s0) & (ctx.timeline["sec"] < s1)]
    out = {}
    if ctx.has_possession:
        out["possession"] = {k: round(100 * v) for k, v in t["possession"].value_counts(normalize=True).items() if k != UNKNOWN}
    if ctx.has_phases:
        ph = t.loc[t["phase"] != "", "phase"].value_counts(normalize=True)
        out["phases"] = {k: round(100 * v) for k, v in ph.head(4).items()}
    if ctx.has_formations:
        out["formation"] = " / ".join(sorted(set(t["our_formation"]) - {""}))
        out["opp_formation"] = " / ".join(sorted(set(t["opp_formation"]) - {""}))
    if ctx.has_score and len(t):
        first = t.iloc[0]
        out["score_at_start"] = f"{int(first['score_us'])}-{int(first['score_them'])} ({first['game_state'].lower()})"
    return out


def describe_spell_context(c: dict) -> str:
    bits = []
    if c.get("possession"):
        bits.append("possession: " + ", ".join(f"{k.lower()} {v}%" for k, v in c["possession"].items()))
    if c.get("phases"):
        bits.append("phases: " + ", ".join(f"{k} {v}%" for k, v in c["phases"].items()))
    if c.get("formation"):
        bits.append(f"our shape {c['formation']} vs {c.get('opp_formation') or '?'}")
    if c.get("score_at_start"):
        bits.append(f"score at start {c['score_at_start']}")
    return "; ".join(bits)
