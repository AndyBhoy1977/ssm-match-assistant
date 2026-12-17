"""Unit tests on small hand-built data, so every number can be worked out on paper.

Run:  pytest -q
"""
import io

import numpy as np
import pandas as pd
import pytest

from pipeline.ai import _parse_json
from pipeline.loader import find_header_row, guess_columns, load_gps, parse_time
from pipeline.metrics import Settings, analyse
from pipeline.sync import MatchTimes, parse_hms

DATE = "2026-01-10"


def make_gps(speed_fn, players=("A", "B"), hz=10, start="19:30:00", end="20:40:00", drop=None):
    t0 = pd.Timestamp(f"{DATE} {start}")
    n = int((pd.Timestamp(f"{DATE} {end}") - t0).total_seconds() * hz)
    secs = np.arange(n) / hz
    rows = []
    for p in players:
        sp = speed_fn(p, secs)
        keep = np.ones(n, bool) if drop is None else ~drop(p, secs)
        rows.append(pd.DataFrame({"player": p, "t": t0 + pd.to_timedelta(secs[keep], unit="s"), "speed": sp[keep]}))
    return pd.concat(rows, ignore_index=True)


# 30-min halves: 19:35-20:05 and 20:10-20:40 (GPS clock 19:30 start = 5 min before KO)
TIMES = MatchTimes.from_strings(DATE, "19:35:00", "20:05:00", "20:10:00", "20:40:00", "01:00", "40:00")


# ------------------------------------------------------------------ loader
def test_header_row_skips_metadata():
    text = "# export\n# Session: x,Date: y\nTimestamp,Player Name,Velocity (m/s)\n2026-01-10 19:00:00,A,1\n"
    assert find_header_row(text) == 2


def test_guess_columns():
    df = pd.DataFrame(columns=["Timestamp", "Player Name", "Velocity (m/s)", "Heart Rate"])
    assert guess_columns(df) == {"time": "Timestamp", "player": "Player Name", "speed": "Velocity (m/s)"}


def test_parse_time_iso_not_dayfirst():
    t = parse_time(pd.Series(["2026-01-10 19:35:00.1"]))
    assert t.iloc[0].month == 1 and t.iloc[0].day == 10


def test_parse_time_uk_dayfirst():
    t = parse_time(pd.Series(["10/01/2026 19:35:00"]))
    assert t.iloc[0].month == 1 and t.iloc[0].day == 10


def test_kmh_converted():
    csv = io.StringIO("time,speed (km/h)\n0,36\n0.1,36\n")
    df = load_gps([("P1.csv", csv)], "time", "speed (km/h)", None, "km/h")
    assert df["speed"].iloc[0] == pytest.approx(10.0)
    assert df["player"].iloc[0] == "P1"


def test_parse_hms():
    assert parse_hms("03:48") == 228
    assert parse_hms("1:02:03") == 3723


# ------------------------------------------------------------------ metrics
def test_constant_speed_distance():
    gps = make_gps(lambda p, s: np.full(len(s), 2.0))
    an = analyse(gps, TIMES, Settings(window_s=60))
    row = an.summary.set_index("player").loc["A"]
    assert row["minutes"] == pytest.approx(60, abs=0.1)
    assert row["distance_m"] == pytest.approx(2.0 * 3600, rel=0.002)  # 2 m/s for 60 min
    assert row["hsr_m"] == 0 and row["sprints"] == 0


def test_gap_not_counted_and_flagged():
    drop = lambda p, s: (p == "A") & (s >= 600) & (s < 720)  # 2 min dropout in 1st half
    gps = make_gps(lambda p, s: np.full(len(s), 2.0), drop=drop)
    an = analyse(gps, TIMES, Settings(window_s=60))
    a = an.summary.set_index("player").loc["A"]
    assert a["distance_m"] == pytest.approx(2.0 * (3600 - 120), rel=0.002)
    q = an.quality.set_index("player").loc["A"]
    assert "signal loss" in q["flag"] and q["longest_gap_s"] == pytest.approx(120, abs=0.2)


def test_glitch_removed():
    def sp(p, s):
        v = np.full(len(s), 2.0)
        v[(s > 900) & (s < 900.25)] = 14.0
        return v
    an = analyse(make_gps(sp), TIMES, Settings(window_s=60))
    assert an.summary.set_index("player").loc["A", "max_speed_ms"] < 10.5
    assert an.quality.set_index("player").loc["A", "glitch_samples"] > 0


def test_sprint_efforts_need_one_second():
    def sp(p, s):
        v = np.full(len(s), 2.0)
        sec_into_match = s - 300
        v[(sec_into_match >= 100) & (sec_into_match < 103)] = 8.0    # 3 s sprint -> counts
        v[(sec_into_match >= 200) & (sec_into_match < 200.5)] = 8.0  # 0.5 s -> doesn't
        return v
    an = analyse(make_gps(sp), TIMES, Settings(window_s=60))
    assert an.summary.set_index("player").loc["A", "sprints"] == 1


def test_peak_window_found():
    def sp(p, s):
        v = np.full(len(s), 1.5)
        h2 = s - 2400  # seconds into 2nd half
        v[(h2 >= 600) & (h2 < 780)] = 4.0  # 3-min spell at 2H 10:00-13:00
        return v
    an = analyse(make_gps(sp), TIMES, Settings(window_s=180, n_peaks=1))
    p = an.peaks[0]
    assert p["half"] == 2 and p["start_sec"] == pytest.approx(600, abs=2)
    assert p["team_mpm"] == pytest.approx(240, rel=0.01)  # 4 m/s = 240 m/min
    assert p["video_start"] == pytest.approx(40 * 60 + 600, abs=2)


def test_lineup_limits_minutes():
    gps = make_gps(lambda p, s: np.full(len(s), 2.0))
    lineup = pd.DataFrame({"player": ["A", "B"], "position": ["CM", "CM"], "on_min": [0, 45], "off_min": [45, 75]})
    an = analyse(gps, TIMES, Settings(window_s=60), lineup=lineup)
    m = an.summary.set_index("player")["minutes"]
    # Match minutes follow the scoreboard: the 2nd half always starts at 45:00.
    # Halves are 30 min here, so A (0-45) plays the whole 1st half = 30 min,
    # and B (45-75) plays the whole 2nd half = 30 min.
    assert m["A"] == pytest.approx(30, abs=0.1) and m["B"] == pytest.approx(30, abs=0.1)


# ------------------------------------------------------------------ sync + AI parsing
def test_clock_label():
    assert MatchTimes.clock_label(2, 754) == "2H 57:34"


def test_parse_json_with_chatter():
    assert _parse_json('Sure!\n{"a": 1}\nThanks')["a"] == 1
    assert "raw" in _parse_json("no json here")


def test_catapult_openfield_export(tmp_path):
    """One file per athlete, metadata above the header, time of day only, a 'Player Load' column."""
    from pipeline.loader import guess_columns, load_gps, read_csv_any
    files = []
    for name in ["Player A", "Player B"]:
        rows = "\n".join(f"19:20:{s // 10:02d}.{s % 10},{s / 10},{3.0 + (s % 7) / 10},0.0,{s * 0.4},55.85,-4.2,0,0.1"
                         for s in range(300))
        f = tmp_path / f"{name.replace(' ', '_')}.csv"
        f.write_text(f'# OpenField Export : Reference time : 10/01/2026 19:20:00\n# Athlete: "{name}"\n'
                     "Timestamp,Seconds,Velocity,Acceleration,Odometer,Latitude,Longitude,Heart Rate,Player Load\n" + rows)
        files.append((f.name, f))
    cols = guess_columns(read_csv_any(files[0][1]))
    assert cols == {"time": "Timestamp", "player": None, "speed": "Velocity"}
    df = load_gps(files, cols["time"], cols["speed"], cols["player"])
    assert sorted(df.player.unique()) == ["Player A", "Player B"]
    assert str(df.t.min()) == "2026-01-10 19:20:00"
    assert len(df) == 600


def test_excel_serial_timestamps():
    import pandas as pd
    from pipeline.loader import parse_time
    t = parse_time(pd.Series([46032.80555556, 46032.80555671]))
    assert str(t.iloc[0])[:19] == "2026-01-10 19:20:00"
