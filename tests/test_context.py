"""Tests for match context (pipeline/context.py) on small hand-built data."""
import io

import numpy as np
import pandas as pd
import pytest

from pipeline import context as cx
from pipeline.metrics import Settings, analyse
from tests.test_pipeline import TIMES, make_gps

XML = """<?xml version="1.0"?><file><ALL_INSTANCES>
<instance><ID>1</ID><start>60</start><end>660</end><code>In possession</code>
  <label><group>Phase</group><text>Build-up</text></label></instance>
<instance><ID>2</ID><start>660</start><end>1260</end><code>High press</code></instance>
<instance><ID>3</ID><start>1260</start><end>1860</end><code>Ball out of play</code></instance>
<instance><ID>4</ID><start>700</start><end>703</end><code>Tackle</code>
  <label><group>Player</group><text>A</text></label></instance>
</ALL_INSTANCES></file>"""


def test_classify_codes():
    assert cx.classify_code("Defensive transition") == ("Phase of play", cx.OUT)
    assert cx.classify_code("Attacking Transition") == ("Phase of play", cx.IN)
    assert cx.classify_code("Ball out of play") == ("Ball out of play", cx.DEAD)
    assert cx.classify_code("Pass")[0] == "On-ball action"
    assert cx.classify_code("Corner kick wide")[0] == "Ignore"


def test_xml_to_timeline_and_splits():
    # video 1H kick-off at 60 s (TIMES): 0-10 min build-up (in), 10-20 high press (out), 20-30 dead
    inst = cx.parse_sportscode_xml(io.StringIO(XML))
    seg, acts = cx.instances_to_context(inst, TIMES, cx.default_mapping(inst["code"]), {"A", "B"})
    assert list(seg["possession"]) == [cx.IN, cx.OUT, cx.DEAD]
    assert seg.iloc[0]["phase"] == "Build-up" and seg.iloc[1]["phase"] == "High press"
    assert len(acts) == 1 and acts.iloc[0]["player"] == "A"

    def sp(p, s):   # 2 m/s while in possession, 4 m/s while pressing (1H, seconds after 19:35)
        m = s - 300
        return np.where((m >= 600) & (m < 1200), 4.0, 2.0)
    an = analyse(make_gps(sp), TIMES, Settings(window_s=60))
    ctx = cx.build_context(TIMES, segments=seg, actions=acts)
    t = cx.context_split(an, ctx, "possession").set_index("possession")
    assert t.loc[cx.IN, "m_per_min"] == pytest.approx(120, rel=0.01)
    assert t.loc[cx.OUT, "m_per_min"] == pytest.approx(240, rel=0.01)
    b = cx.ball_in_play(an, ctx)
    assert b is None  # only 30 of 60 minutes known -> not enough possession data to normalise


def test_formations_goals_game_state():
    f = pd.DataFrame({"half": [1, 2], "clock": ["00:00", "50:00"], "our_formation": ["4-3-3", "4-4-2"],
                      "opp_formation": ["4-2-3-1", "4-2-3-1"]})
    g = pd.DataFrame({"half": [1, 2], "clock": ["10:00", "55:00"], "team": ["them", "us"]})
    ctx = cx.build_context(TIMES, formations=f, goals=g)
    tl = ctx.timeline.set_index(["half", "sec"])
    assert tl.loc[(1, 300), "game_state"] == "Drawing" and tl.loc[(1, 900), "game_state"] == "Losing"
    assert tl.loc[(2, 11 * 60), "game_state"] == "Drawing"            # 56:00 -> 1-1
    assert tl.loc[(2, 4 * 60), "our_formation"] == "4-3-3"            # 49:00
    assert tl.loc[(2, 6 * 60), "our_formation"] == "4-4-2"            # 51:00


def test_event_data_possession():
    ev = pd.DataFrame({"period": [1, 1, 1, 1], "minute": [1, 1, 2, 3], "second": [0, 30, 0, 0],
                       "team": ["Us", "Us", "Them", "Them"], "type": ["Pass", "Pass", "Pass", "Ball out"],
                       "player": ["A", "B", "X", "X"], "possession_team": ["Us", "Us", "Them", ""]})
    cols = dict(period="period", minute="minute", second="second", team="team", type="type",
                player="player", possession_team="possession_team")
    seg, acts = cx.events_to_context(ev, cols, "Us", ["Ball out"], ["Pass"])
    assert list(seg["possession"]) == [cx.IN, cx.IN, cx.OUT, cx.DEAD]
    assert len(acts) == 2


def test_peak_aftermath_drop():
    def sp(p, s):
        h2 = s - 2400
        return np.where((h2 >= 600) & (h2 < 780), 4.0, 2.0)
    an = analyse(make_gps(sp), TIMES, Settings(window_s=180, n_peaks=1))
    a = cx.peak_aftermath(an, next_s=300)
    assert a.iloc[0]["next_m_per_min"] == pytest.approx(120, rel=0.01)
    assert a.iloc[0]["vs_spell_pct"] == pytest.approx(-50, abs=1)
