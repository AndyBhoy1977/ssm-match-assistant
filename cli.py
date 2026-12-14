"""Run the whole pipeline from the command line (no UI). Handy for batch use and testing.

Example (sample data, no API key needed):
    python cli.py --gps sample_data/sample_gps_10hz.csv --lineup sample_data/sample_lineup.csv \
        --events sample_data/sample_events.csv --video sample_data/test_match.mp4 \
        --date 2026-01-10 --h1-ko 19:35:00 --h1-end 20:22:12 --h2-ko 20:37:30 --h2-end 21:26:10 \
        --v-h1 03:48 --v-h2 55:40 --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline import ai
from pipeline.frames import window_frames
from pipeline.loader import guess_columns, load_events, load_gps, load_lineup, read_csv_any
from pipeline.metrics import Settings, analyse
from pipeline.report import build_html
from pipeline.sync import MatchTimes


def main() -> None:
    ap = argparse.ArgumentParser(description="GPS + footage match assistant")
    ap.add_argument("--gps", nargs="+", required=True, help="GPS CSV file(s)")
    ap.add_argument("--time-col"); ap.add_argument("--speed-col"); ap.add_argument("--player-col")
    ap.add_argument("--speed-unit", default="m/s", choices=["m/s", "km/h"])
    ap.add_argument("--lineup"); ap.add_argument("--events"); ap.add_argument("--video")
    ap.add_argument("--date", required=True, help="match date as in the GPS file, YYYY-MM-DD")
    ap.add_argument("--h1-ko", required=True); ap.add_argument("--h1-end", required=True)
    ap.add_argument("--h2-ko", required=True); ap.add_argument("--h2-end", required=True)
    ap.add_argument("--v-h1", help="video time of 1st-half kick-off, e.g. 03:48")
    ap.add_argument("--v-h2", help="video time of 2nd-half kick-off, e.g. 55:40")
    ap.add_argument("--hsr", type=float, default=5.5); ap.add_argument("--sprint", type=float, default=7.0)
    ap.add_argument("--accel", type=float, default=3.0)
    ap.add_argument("--window", type=int, default=180, help="peak window in seconds")
    ap.add_argument("--peaks", type=int, default=4)
    ap.add_argument("--include-gk", action="store_true")
    ap.add_argument("--model", default=ai.DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true", help="build prompts but don't call the API")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    ai.load_env(Path(__file__).parent / ".env")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = guess_columns(read_csv_any(a.gps[0]))
    tcol, scol, pcol = a.time_col or cols["time"], a.speed_col or cols["speed"], a.player_col or cols["player"]
    print(f"Columns: time={tcol!r} speed={scol!r} player={pcol!r}")
    gps = load_gps([(f, f) for f in a.gps], tcol, scol, pcol, a.speed_unit)
    print(f"Loaded {len(gps):,} samples, {gps['player'].nunique()} players")

    times = MatchTimes.from_strings(a.date, a.h1_ko, a.h1_end, a.h2_ko, a.h2_end, a.v_h1, a.v_h2)
    st = Settings(hsr=a.hsr, sprint=a.sprint, accel=a.accel, window_s=a.window,
                  n_peaks=a.peaks, exclude_gk=not a.include_gk)
    an = analyse(gps, times, st, load_lineup(a.lineup), load_events(a.events))
    for w in an.warnings:
        print("WARNING:", w)
    an.summary.to_csv(out / "player_summary.csv", index=False)
    an.quality.to_csv(out / "data_quality.csv", index=False)

    frames, results = {}, {}
    for p in an.peaks:
        print(f"Peak #{p['rank']}: {p['clock_start']}-{p['clock_end']}  {p['team_mpm']} m/min "
              f"({p['vs_match_avg_pct']:+.0f}% vs match avg)")
        frames[p["rank"]] = window_frames(a.video, p, out / "frames") if a.video else []
        results[p["rank"]] = ai.analyse_window(an, p, frames[p["rank"]], a.model, dry_run=a.dry_run)
    summary = ai.match_summary(an, [results[p["rank"]] for p in an.peaks], a.model, dry_run=a.dry_run)

    (out / "ai_results.json").write_text(json.dumps(
        {"summary": summary, "windows": {str(k): v for k, v in results.items()}}, indent=2, default=str))
    (out / "report.html").write_text(build_html(an, frames, results, summary))
    print(f"Done: {out / 'report.html'}")


if __name__ == "__main__":
    main()
