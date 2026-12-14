"""Tests for the contextualised-running add-on (pipeline/contextual.py)."""
import numpy as np
import pandas as pd
import pytest

from pipeline import contextual as cx
from pipeline.metrics import Settings, analyse
from tests.test_pipeline import TIMES, make_gps


def two_efforts(p, s):
    v = np.full(len(s), 2.0)
    m = s - 300                      # seconds since 1st-half kick-off
    v[(m >= 100) & (m < 103)] = 7.0  # 3 s effort -> counts
    v[(m >= 200) & (m < 200.5)] = 7.0  # 0.5 s -> too short
    v[(m >= 400) & (m < 402)] = 6.0  # 2 s effort -> counts
    return v


@pytest.fixture(scope="module")
def efforts():
    an = analyse(make_gps(two_efforts, players=("A",)), TIMES, Settings(window_s=60))
    return cx.effort_table(an)


def test_effort_table_counts_and_times(efforts):
    assert len(efforts) == 2
    first = efforts.iloc[0]
    assert first["clock"] == "1H 01:40"
    assert first["duration"] == pytest.approx(3.0, abs=0.15)
    assert first["distance"] == pytest.approx(21.0, rel=0.05)  # 7 m/s for 3 s
    assert first["video_start"] == pytest.approx(60 + 100, abs=0.2)  # 1H kick-off at video 01:00


def test_labels_save_overwrite_and_profile(tmp_path, efforts):
    con = cx.open_db(tmp_path / "l.db")
    cx.save_label(con, "m", "a", efforts.iloc[0], "Covering")
    cx.save_label(con, "m", "a", efforts.iloc[0], "Recovery run")   # overwrite, same coder
    cx.save_label(con, "m", "b", efforts.iloc[0], "Covering")       # second coder kept separately
    cx.save_label(con, "m", "a", efforts.iloc[1], "Not visible")
    a = cx.load_labels(con, "m", "a")
    assert len(a) == 2 and a.set_index("effort_id").loc[efforts.iloc[0]["effort_id"], "category"] == "Recovery run"
    summary = pd.DataFrame({"player": ["A"], "minutes": [60.0]})
    p = cx.profile(efforts, a, summary)
    assert list(p["category"]) == ["Recovery run"]                  # Not visible left out
    assert p["efforts_p90"].iloc[0] == pytest.approx(1.5)


def test_agreement_known_values():
    a = pd.DataFrame({"effort_id": list("abcd"), "category": ["X", "X", "Y", "Y"]})
    b = pd.DataFrame({"effort_id": list("abcd"), "category": ["X", "Y", "Y", "Y"]})
    r = cx.agreement(a, b)
    # po = 0.75; pe = 0.5*0.25 + 0.5*0.75 = 0.5; kappa = 0.5
    assert r == {"n": 4, "agreement_pct": 75.0, "kappa": 0.5}


def test_taxonomy_complete():
    tax = cx.load_taxonomy()
    names = cx.category_names(tax)
    assert len(names) == 13 and "Not visible" in names
    assert "CC BY-SA 4.0" in tax["_licence"]
