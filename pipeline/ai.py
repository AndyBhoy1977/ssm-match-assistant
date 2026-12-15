"""Send each peak window (numbers + frames) to a vision model for context and suggestions.

Uses the Anthropic API. Set ANTHROPIC_API_KEY in your environment (or paste it in the
app). Without a key, dry_run=True builds exactly the same prompts and returns a
placeholder, so the rest of the pipeline can be tested for free.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import pandas as pd

DEFAULT_MODEL = "claude-sonnet-5-5"


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=value lines from a .env file into the environment (no extra package needed)."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

SYSTEM_PROMPT = """You are a match-analysis assistant for football performance practitioners \
(sport scientists, S&C coaches, performance staff). You receive GPS-derived physical numbers \
for one high-intensity window of a match plus a few still frames from the match video taken \
across that window. Your job is to add context to the numbers, not to replace the practitioner.

Rules:
- Describe only what is actually visible in the frames. Stills are snapshots: say when they \
cannot show what happened between them, or when the camera angle does not show the players \
whose numbers stand out.
- Keep observation, interpretation and suggestion separate. Interpretations are hypotheses.
- Never judge a player's fitness, fatigue or effort from distance, speed or intensity numbers \
alone. Positional role, tactical instructions and game state usually explain differences.
- Treat any data-quality warning as real: if a player's numbers may be under-reported, say so \
before interpreting them.
- Suggestions are things for the practitioner to check or consider (training design, further \
video review, questions for coaches), never prescriptions.
- Stay within physical and tactical performance. Do not comment on psychology, mental \
toughness, medical issues or injury risk; suggest referral to the right specialist if relevant.
- Be concise and specific. Do not invent events, scores or player identities.

Reply with JSON only, using exactly these keys:
{"phase_of_play": "short label, or 'unclear from frames'",
 "what_the_frames_show": "2-4 sentences, observation only",
 "link_to_numbers": "2-4 sentences connecting what is visible to the physical numbers, as hypotheses",
 "confidence": "low | medium | high",
 "caveats": ["..."],
 "questions_for_review": ["specific things to check on the full video"],
 "training_considerations": ["things the practitioner might consider, framed as options"]}"""

SUMMARY_PROMPT = """You are a match-analysis assistant for football performance practitioners. \
Below are the match physical summary, data-quality warnings and the per-window analyses \
already produced. Write a short match overview for the performance staff. Follow the same \
rules: no fitness judgements from numbers alone, flag data-quality limits, hypotheses not \
conclusions, suggestions as options, stay within physical/tactical scope.

Reply with JSON only:
{"headline": "one sentence",
 "key_patterns": ["2-4 bullet points across the match"],
 "data_quality_notes": ["..."],
 "next_steps": ["2-4 options for the practitioner"]}"""


def _b64(path: Path) -> str:
    return base64.standard_b64encode(Path(path).read_bytes()).decode()


def _players_table(df: pd.DataFrame, positions: dict[str, str], top: int = 8) -> str:
    if df is None or df.empty:
        return "(no player data in window)"
    lines = ["player | pos | m/min | HSR m | sprint m | sprints | accels | decels | max m/s | data %"]
    for _, r in df.head(top).iterrows():
        lines.append(f"{r['player']} | {positions.get(r['player'], '?')} | {r['m_per_min']} | {r['hsr_m']} | "
                     f"{r['sprint_m']} | {r['sprints']} | {r['accels']} | {r['decels']} | "
                     f"{r['max_speed_ms']} | {r['data_coverage_pct']:.0f}")
    return "\n".join(lines)


def window_text(analysis, peak: dict, frames: list[dict]) -> str:
    st = analysis.settings
    pos = {}
    if analysis.lineup is not None:
        pos = dict(zip(analysis.lineup["player"].astype(str), analysis.lineup["position"].astype(str)))
    ev = "\n".join(f"- {e['clock']}: {e['label']}" for e in peak["events"]) or "- none in or near this window"
    ctx = getattr(analysis, "context", None)
    ctx_line = "- not provided"
    if ctx is not None:
        from .context import describe_spell_context, spell_context
        ctx_line = "- " + (describe_spell_context(spell_context(ctx, peak["half"], peak["start_sec"], peak["end_sec"]))
                           or "not provided")
    dq = "\n".join(f"- {w}" for w in analysis.warnings) or "- none"
    fr = "\n".join(f"- Frame {i + 1}: match clock {f['clock']}" for i, f in enumerate(frames)) or "- no frames available"
    return f"""High-intensity window #{peak['rank']} (team peak {st.window_s // 60}-min window)
Match clock: {peak['clock_start']} to {peak['clock_end']}

Team (outfield) intensity in window: {peak['team_mpm']} m/min \
(match average {peak['match_avg_mpm']} m/min, {peak['vs_match_avg_pct']:+.0f}%)
Team HSR in window: {peak['team_hsr_m']} m | sprint efforts: {peak['team_sprints']}
Thresholds: HSR >= {st.hsr} m/s, sprint >= {st.sprint} m/s, accel/decel >= {st.accel} m/s^2

Players in window (highest m/min first):
{_players_table(peak['players'], pos)}

Analyst tags in or near window:
{ev}

Match context during the window (from the analyst export / event data, not inferred):
{ctx_line}

Data-quality warnings for this match:
{dq}

Frames attached, in order:
{fr}"""


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"raw": text}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"raw": text}


def _client(api_key: str | None):
    import anthropic
    return anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))


def analyse_window(analysis, peak: dict, frames: list[dict], model: str = DEFAULT_MODEL,
                   api_key: str | None = None, dry_run: bool = False) -> dict:
    text = window_text(analysis, peak, frames)
    if dry_run:
        return {
            "phase_of_play": "(dry run - no API call made)",
            "what_the_frames_show": "Add an Anthropic API key and turn off dry run to get the AI's reading of the frames.",
            "link_to_numbers": "",
            "confidence": "-",
            "caveats": [], "questions_for_review": [], "training_considerations": [],
            "_prompt": text,
        }
    content: list[dict] = []
    for i, f in enumerate(frames):
        content.append({"type": "text", "text": f"Frame {i + 1} - match clock {f['clock']}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": _b64(f["path"])}})
    content.append({"type": "text", "text": text})
    msg = _client(api_key).messages.create(
        model=model, max_tokens=1500, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    out = _parse_json("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
    out["_prompt"] = text
    return out


def match_summary(analysis, window_results: list[dict], model: str = DEFAULT_MODEL,
                  api_key: str | None = None, dry_run: bool = False) -> dict:
    summ = analysis.summary.drop(columns=["mip_1min", "mip_5min"], errors="ignore").to_string(index=False)
    wins = []
    for p, r in zip(analysis.peaks, window_results):
        wins.append(f"Window {p['clock_start']}-{p['clock_end']} ({p['team_mpm']} m/min): "
                    + json.dumps({k: v for k, v in r.items() if not k.startswith("_")}))
    text = (f"Match physical summary (on-pitch time only):\n{summ}\n\nData-quality warnings:\n"
            + ("\n".join(analysis.warnings) or "none") + "\n\nWindow analyses:\n" + "\n".join(wins))
    if dry_run:
        return {"headline": "(dry run - no API call made)", "key_patterns": [], "data_quality_notes": analysis.warnings,
                "next_steps": [], "_prompt": text}
    msg = _client(api_key).messages.create(
        model=model, max_tokens=1200, system=SUMMARY_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    out = _parse_json("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
    out["_prompt"] = text
    return out
