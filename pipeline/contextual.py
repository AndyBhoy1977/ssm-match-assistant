"""Contextualised running: label every high-intensity effort by its tactical purpose.

Steps (see the build guide):
  1. effort_table   - one row per high-intensity effort, with its video time
  2. load_taxonomy  - the categories (pipeline/taxonomy.json, CC BY-SA 4.0)
  3. cut_clip       - a short clip around each effort
  4-5. open_db / save_label / load_labels - every label saved as you go (SQLite)
  6. suggest_label  - optional AI suggestion (Claude API or a free local model via Ollama)
  7-8. profile / peak_context - contextualised profiles, and what happened in the peak spells
  9. agreement      - reliability between two coders (or one coder twice)
"""
from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .frames import extract_frame, ffmpeg_exe
from .sync import MatchTimes

HERE = Path(__file__).parent
TAXONOMY_FILE = HERE / "taxonomy.json"


# ------------------------------------------------------------------ step 1
def effort_table(an, threshold: float | None = None, min_duration: float | None = None) -> pd.DataFrame:
    """One row per high-intensity effort: speed >= threshold for >= min_duration seconds."""
    tax = load_taxonomy()
    thr = threshold if threshold is not None else tax["high_intensity_ms"]
    mind = min_duration if min_duration is not None else tax["min_duration_s"]
    s = an.samples
    above = s["speed"] >= thr
    grp = s["player"].astype(str) + "|" + s["half"].astype(str)
    run_id = ((above != above.shift()) | (grp != grp.shift()) | s["gap"]).cumsum()
    hi = s[above].assign(run=run_id[above])
    hi = hi.assign(sprint_dist=np.where(hi["speed"] >= an.settings.sprint, hi["dist"], 0.0))
    e = hi.groupby("run").agg(
        player=("player", "first"), half=("half", "first"),
        start=("sec", "first"), end=("sec", "last"),
        duration=("dt_eff", "sum"), distance=("dist", "sum"), sprint_m=("sprint_dist", "sum"),
        peak_speed=("speed", "max"),
    ).reset_index(drop=True)
    e = e[e["duration"] >= mind].copy()
    e["distance"] = e["distance"].round(1)
    e["sprint_m"] = e["sprint_m"].round(1)
    e["peak_speed"] = e["peak_speed"].round(2)
    e["clock"] = [MatchTimes.clock_label(h, t) for h, t in zip(e["half"], e["start"])]
    e["video_start"] = [an.times.video_time(h, t) for h, t in zip(e["half"], e["start"])]
    e["video_end"] = [an.times.video_time(h, t) for h, t in zip(e["half"], e["end"])]
    pos = {}
    if an.lineup is not None:
        pos = dict(zip(an.lineup["player"].astype(str), an.lineup["position"].astype(str)))
    e["position"] = e["player"].map(pos).fillna("")
    e["effort_id"] = [f"{p}|{h}H|{t:.1f}" for p, h, t in zip(e["player"], e["half"], e["start"])]
    e["kind"] = "hsr"
    cols = ["effort_id", "kind", "player", "position", "half", "clock", "start", "end", "duration",
            "distance", "sprint_m", "peak_speed", "video_start", "video_end"]
    return e.sort_values(["half", "start"])[cols].reset_index(drop=True)


def event_table(an, kind: str, efforts: pd.DataFrame | None = None,
                min_duration: float = 0.5, lead: float = 1.0, lag: float = 1.5) -> pd.DataFrame:
    """Accelerations (kind='accel') or decelerations (kind='decel') above the analysis threshold,
    each linked to the high-intensity run it starts (accel) or ends (decel), when there is one."""
    s = an.samples
    thr = an.settings.accel
    mask = s["acc"] >= thr if kind == "accel" else s["acc"] <= -thr
    grp = s["player"].astype(str) + "|" + s["half"].astype(str)
    run_id = ((mask != mask.shift()) | (grp != grp.shift()) | s["gap"]).cumsum()
    ev = s[mask].assign(run=run_id[mask], absacc=s.loc[mask, "acc"].abs())
    e = ev.groupby("run").agg(
        player=("player", "first"), half=("half", "first"), start=("sec", "first"), end=("sec", "last"),
        duration=("dt_eff", "sum"), distance=("dist", "sum"), peak_acc=("absacc", "max"),
        peak_speed=("speed", "max"),
    ).reset_index(drop=True)
    e = e[e["duration"] >= min_duration].copy()
    e["distance"] = e["distance"].round(1)
    e["peak_acc"] = e["peak_acc"].round(2)
    e["peak_speed"] = e["peak_speed"].round(2)
    e["clock"] = [MatchTimes.clock_label(h, t) for h, t in zip(e["half"], e["start"])]
    e["video_start"] = [an.times.video_time(h, t) for h, t in zip(e["half"], e["start"])]
    e["video_end"] = [an.times.video_time(h, t) for h, t in zip(e["half"], e["end"])]
    pos = {}
    if an.lineup is not None:
        pos = dict(zip(an.lineup["player"].astype(str), an.lineup["position"].astype(str)))
    e["position"] = e["player"].map(pos).fillna("")
    tag = "acc" if kind == "accel" else "dec"
    e["effort_id"] = [f"{tag}|{p}|{h}H|{t:.1f}" for p, h, t in zip(e["player"], e["half"], e["start"])]
    e["kind"] = kind
    e["linked_effort"] = ""
    if efforts is not None and len(efforts):
        for (p, h), g in e.groupby(["player", "half"]):
            runs = efforts[(efforts["player"] == p) & (efforts["half"] == h)]
            if runs.empty:
                continue
            for i, r in g.iterrows():
                if kind == "accel":   # accelerating into, or during, a run
                    m = runs[(r["start"] >= runs["start"] - lead) & (r["start"] <= runs["end"])]
                else:                 # braking during, or just after, a run
                    m = runs[(r["start"] >= runs["start"]) & (r["start"] <= runs["end"] + lag)]
                if len(m):
                    e.at[i, "linked_effort"] = m.iloc[0]["effort_id"]
    cols = ["effort_id", "kind", "player", "position", "half", "clock", "start", "end", "duration",
            "distance", "peak_acc", "peak_speed", "video_start", "video_end", "linked_effort"]
    return e.sort_values(["half", "start"])[cols].reset_index(drop=True)


# ------------------------------------------------------------------ step 2
def load_taxonomy(path: Path = TAXONOMY_FILE) -> dict:
    return json.loads(Path(path).read_text())


def category_names(tax: dict) -> list[str]:
    return [c["name"] for c in tax["categories"]]


def category(tax: dict, name: str) -> dict:
    return next(c for c in tax["categories"] if c["name"] == name)


# ------------------------------------------------------------------ step 3
def cut_clip(video: str | Path, effort: pd.Series, out_dir: Path,
             before: float = 3.0, after: float = 2.0, width: int = 960) -> Path | None:
    """A short MP4 from `before` s ahead of the effort to `after` s past its end. Cached on disk."""
    if effort["video_start"] is None or pd.isna(effort["video_start"]):
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", effort["effort_id"])
    out = out_dir / f"{safe}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out
    t0 = max(0.0, float(effort["video_start"]) - before)
    length = float(effort["video_end"]) - float(effort["video_start"]) + before + after
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t0:.2f}", "-i", str(video),
           "-t", f"{length:.2f}", "-an", "-vf", f"scale='min({width},iw)':-2",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return None
    tmp.replace(out)
    return out


# ------------------------------------------------------------------ steps 4-5
SCHEMA = """CREATE TABLE IF NOT EXISTS labels (
    match_id TEXT NOT NULL, effort_id TEXT NOT NULL, coder TEXT NOT NULL,
    player TEXT, half INTEGER, clock TEXT,
    category TEXT, option TEXT, secondary TEXT, notes TEXT,
    ai_suggestion TEXT, ai_confidence TEXT, coded_at TEXT,
    PRIMARY KEY (match_id, effort_id, coder))"""


def open_db(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False)
    con.execute(SCHEMA)
    con.commit()
    return con


def save_label(con: sqlite3.Connection, match_id: str, coder: str, effort: pd.Series, category: str,
               option: str = "", secondary: str = "", notes: str = "",
               ai_suggestion: str = "", ai_confidence: str = "") -> None:
    con.execute(
        """INSERT INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(match_id, effort_id, coder) DO UPDATE SET
           category=excluded.category, option=excluded.option, secondary=excluded.secondary,
           notes=excluded.notes, ai_suggestion=excluded.ai_suggestion,
           ai_confidence=excluded.ai_confidence, coded_at=excluded.coded_at""",
        (match_id, effort["effort_id"], coder, effort["player"], int(effort["half"]), effort["clock"],
         category, option, secondary, notes, ai_suggestion, ai_confidence,
         datetime.now(timezone.utc).isoformat(timespec="seconds")))
    con.commit()


def import_labels(con: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Load labels from a CSV exported earlier (e.g. after a hosted app restarted). Returns rows loaded."""
    cols = ["match_id", "effort_id", "coder", "player", "half", "clock", "category", "option",
            "secondary", "notes", "ai_suggestion", "ai_confidence", "coded_at"]
    df = df.reindex(columns=cols).fillna("")
    con.executemany("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    df.astype(str).values.tolist())
    con.commit()
    return len(df)


def load_labels(con: sqlite3.Connection, match_id: str, coder: str | None = None) -> pd.DataFrame:
    q, args = "SELECT * FROM labels WHERE match_id = ?", [match_id]
    if coder:
        q += " AND coder = ?"
        args.append(coder)
    return pd.read_sql_query(q, con, params=args)


# ------------------------------------------------------------------ step 6 (optional)
def _effort_frames(video, effort: pd.Series, out_dir: Path, n: int = 3) -> list[Path]:
    paths = []
    span = float(effort["video_end"]) - float(effort["video_start"])
    for i, f in enumerate(np.linspace(0, 1, n)):
        t = float(effort["video_start"]) + f * span
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", effort["effort_id"])
        p = extract_frame(video, t, out_dir / f"{safe}_{i}.jpg", width=960)
        if p:
            paths.append(p)
    return paths


def _suggest_prompt(effort: pd.Series, tax: dict) -> str:
    cats = "\n".join(f"- {c['name']} ({c['phase']}): {c['definition']}" for c in tax["categories"])
    return f"""You help a football sport scientist code high-intensity running efforts by tactical purpose.
The frames show one effort by {effort['player']} ({effort['position'] or 'position unknown'}),
from match clock {effort['clock']}, lasting {effort['duration']:.1f} s at up to {effort['peak_speed']} m/s.
You do not know which player on screen is {effort['player']}: if you can't tell, say so.

Categories:
{cats}

Reply with JSON only: {{"category": "<one category name exactly as listed>",
"confidence": "low|medium|high", "reason": "<one sentence on what is visible>"}}.
If the runner or the situation isn't clear, choose "Not visible" with low confidence."""


def suggest_label(video, effort: pd.Series, out_dir: Path, backend: str = "none",
                  model: str = "", api_key: str | None = None) -> dict:
    """backend: 'none' (no AI), 'claude' (Anthropic API, paid) or 'ollama' (free, runs locally)."""
    if backend == "none":
        return {}
    tax = load_taxonomy()
    frames = _effort_frames(video, effort, out_dir)
    prompt = _suggest_prompt(effort, tax)
    imgs = [base64.b64encode(Path(p).read_bytes()).decode() for p in frames]
    if backend == "claude":
        from .ai import DEFAULT_MODEL, _client
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
                   for b in imgs] + [{"type": "text", "text": prompt}]
        msg = _client(api_key).messages.create(model=model or DEFAULT_MODEL, max_tokens=300,
                                               messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    elif backend == "ollama":
        import urllib.request
        body = json.dumps({"model": model or "llava", "stream": False,
                           "messages": [{"role": "user", "content": prompt, "images": imgs}]}).encode()
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            text = json.loads(r.read())["message"]["content"]
    else:
        raise ValueError(f"unknown backend {backend!r}")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    if out.get("category") not in category_names(tax):
        out = {"category": "", "confidence": "low", "reason": f"Unusable reply: {text[:120]}"}
    return out


# ------------------------------------------------------------------ steps 7-8
def coded_efforts(efforts: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Efforts joined to their labels, with each category's phase. 'Not visible' is left out."""
    tax = load_taxonomy()
    phase = {c["name"]: c["phase"] for c in tax["categories"]}
    df = efforts.merge(labels[["effort_id", "category", "option", "secondary"]], on="effort_id")
    df["phase"] = df["category"].map(phase)
    return df[df["category"] != "Not visible"]


def profile(efforts: pd.DataFrame, labels: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Per player and category: efforts, high-intensity distance, and both per 90 minutes."""
    df = coded_efforts(efforts, labels)
    mins = summary.set_index("player")["minutes"]
    p = (df.groupby(["player", "position", "phase", "category"])
           .agg(efforts=("effort_id", "size"), distance_m=("distance", "sum")).reset_index())
    p["minutes"] = p["player"].map(mins)
    p["efforts_p90"] = (p["efforts"] / p["minutes"] * 90).round(1)
    p["distance_p90"] = (p["distance_m"] / p["minutes"] * 90).round(0)
    p["distance_m"] = p["distance_m"].round(0)
    return p.sort_values(["player", "distance_m"], ascending=[True, False]).reset_index(drop=True)


def peak_context(efforts: pd.DataFrame, labels: pd.DataFrame, peaks: list[dict]) -> pd.DataFrame:
    """For each peak spell: how many coded efforts of each category fell inside it."""
    df = coded_efforts(efforts, labels)
    rows = []
    for p in peaks:
        w = df[(df["half"] == p["half"]) & (df["start"] >= p["start_sec"]) & (df["start"] < p["end_sec"])]
        for cat, g in w.groupby("category"):
            rows.append({"spell": f"{p['clock_start']}-{p['clock_end']}", "rank": p["rank"],
                         "category": cat, "efforts": len(g), "distance_m": round(g["distance"].sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ step 9
def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Percent agreement and Cohen's kappa on the efforts both coders labelled."""
    m = a[["effort_id", "category"]].merge(b[["effort_id", "category"]], on="effort_id", suffixes=("_a", "_b"))
    n = len(m)
    if n == 0:
        return {"n": 0, "agreement_pct": None, "kappa": None}
    po = float((m["category_a"] == m["category_b"]).mean())
    cats = set(m["category_a"]) | set(m["category_b"])
    pe = sum((m["category_a"] == c).mean() * (m["category_b"] == c).mean() for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "agreement_pct": round(100 * po, 1), "kappa": round(float(kappa), 2)}


def recode_sample(efforts: pd.DataFrame, share: float = 0.1, seed: int = 1) -> pd.DataFrame:
    """A fixed random sample of efforts to code a second time for reliability."""
    return efforts.sample(frac=share, random_state=seed).sort_values(["half", "start"])


# ------------------------------------------------------------------ sprints, accels and decels in context
MEASURES = {
    "hsr_distance": "High-intensity distance (m)",
    "sprint_distance": "Sprint distance (m)",
    "hsr_efforts": "High-intensity efforts",
    "accels": "Accelerations",
    "decels": "Decelerations",
}


def labelled_events(events: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Accels/decels with a category: their own label if coded, otherwise the label of the run they're
    linked to ('inherited'). Events with neither are left out."""
    own = labels.set_index("effort_id")["category"].to_dict()
    df = events.copy()
    df["category"] = df["effort_id"].map(own)
    df["source"] = np.where(df["category"].notna(), "coded", "")
    inh = df["category"].isna() & (df["linked_effort"] != "")
    df.loc[inh, "category"] = df.loc[inh, "linked_effort"].map(own)
    df.loc[inh & df["category"].notna(), "source"] = "inherited"
    phase = {c["name"]: c["phase"] for c in load_taxonomy()["categories"]}
    df["phase"] = df["category"].map(phase)
    return df[df["category"].notna() & (df["category"] != "Not visible")]


def measure_profile(measure: str, efforts: pd.DataFrame, labels: pd.DataFrame, summary: pd.DataFrame,
                    accels: pd.DataFrame | None = None, decels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per player and category: the chosen measure in total and per 90.
    hsr_distance / sprint_distance / hsr_efforts come from the coded runs;
    accels / decels from their own labels or the run they're linked to."""
    if measure in ("hsr_distance", "sprint_distance", "hsr_efforts"):
        df = coded_efforts(efforts, labels)
        col = {"hsr_distance": "distance", "sprint_distance": "sprint_m"}.get(measure)
        df = df.assign(value=df[col] if col else 1.0, inherited=0)
    else:
        ev = accels if measure == "accels" else decels
        if ev is None or ev.empty:
            return pd.DataFrame(columns=["player", "position", "phase", "category", "value", "value_p90", "inherited"])
        df = labelled_events(ev, labels)
        df = df.assign(value=1.0, inherited=(df["source"] == "inherited").astype(int))
    mins = summary.set_index("player")["minutes"]
    p = (df.groupby(["player", "position", "phase", "category"])
           .agg(value=("value", "sum"), inherited=("inherited", "sum")).reset_index())
    p = p[p["value"] > 0]
    p["value_p90"] = (p["value"] / p["player"].map(mins) * 90).round(1)
    p["value"] = p["value"].round(1)
    return p.sort_values(["player", "value"], ascending=[True, False]).reset_index(drop=True)
