"""Line up the GPS clock with the video and the match clock.

The user marks four GPS-clock times (each half's kick-off and end) and two video
times (each half's kick-off). Half-time in the video can be any length: each half
is mapped separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def parse_hms(s: str) -> float:
    """'MM:SS', 'H:MM:SS' or plain seconds -> seconds."""
    s = str(s).strip()
    if not s:
        raise ValueError("empty time")
    parts = [float(p) for p in s.split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def fmt_clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


@dataclass
class MatchTimes:
    h1_kickoff: pd.Timestamp
    h1_end: pd.Timestamp
    h2_kickoff: pd.Timestamp
    h2_end: pd.Timestamp
    v_h1_kickoff: float | None = None  # seconds into video
    v_h2_kickoff: float | None = None

    @classmethod
    def from_strings(cls, date: str, h1_ko: str, h1_end: str, h2_ko: str, h2_end: str,
                     v_h1: str | None = None, v_h2: str | None = None) -> "MatchTimes":
        ts = lambda x: pd.Timestamp(f"{date} {x}")
        return cls(ts(h1_ko), ts(h1_end), ts(h2_ko), ts(h2_end),
                   parse_hms(v_h1) if v_h1 else None, parse_hms(v_h2) if v_h2 else None)

    def half_length(self, half: int) -> float:
        return ((self.h1_end - self.h1_kickoff) if half == 1 else (self.h2_end - self.h2_kickoff)).total_seconds()

    def kickoff(self, half: int) -> pd.Timestamp:
        return self.h1_kickoff if half == 1 else self.h2_kickoff

    def video_time(self, half: int, sec_into_half: float) -> float | None:
        base = self.v_h1_kickoff if half == 1 else self.v_h2_kickoff
        return None if base is None else base + sec_into_half

    @staticmethod
    def clock_label(half: int, sec_into_half: float) -> str:
        """Match clock as shown on a scoreboard, e.g. 1H 12:34 or 2H 57:20."""
        return f"{half}H {fmt_clock(sec_into_half + (half - 1) * 45 * 60)}"

    def gps_clock(self, half: int, sec_into_half: float) -> str:
        return (self.kickoff(half) + pd.Timedelta(seconds=sec_into_half)).strftime("%H:%M:%S")
