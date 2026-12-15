"""Match context: formation, possession, phase of play, game state, ball in play, peak aftermath."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import context as cx  # noqa: E402
from pipeline import contextual as cc  # noqa: E402
from pipeline.loader import read_csv_any  # noqa: E402
from pipeline.report import timeline_figure  # noqa: E402

st.set_page_config(page_title="Context", page_icon="⚽", layout="wide")
ss = st.session_state
DB_PATH = Path(os.environ.get("SSM_LABELS_DB", ROOT / "labels" / "labels.db"))
DATA = ROOT / "sample_data"
if not (DATA / "sample_sportscode.xml").exists():  # read-only deploy: the main page wrote samples to temp
    import tempfile
    DATA = Path(tempfile.gettempdir()) / "ssm_match_assistant" / "sample_data"
DARK = dict(paper_bgcolor="#0A0A0A", plot_bgcolor="#0A0A0A", font_color="#FFFFFF")
COL = {cx.IN: "#C9A24A", cx.OUT: "#5B8DEF", cx.DEAD: "#3A3A3A", cx.UNKNOWN: "#1E1E1E",
       "Winning": "#81B29A", "Drawing": "#A3A3A3", "Losing": "#E07A5F"}

st.markdown("<h1>CONTEXT <span style='color:#C9A24A'>/</span> WHEN AND WHY THE RUNNING HAPPENED</h1>",
            unsafe_allow_html=True)
st.markdown("<p style='color:#A3A3A3'>Add as much context as you have. Formations and goals take a minute to type in. "
            "Possession, phases of play and on-ball actions come from an analyst's Sportscode or Hudl export, a "
            "timeline CSV, or event data. Every layer works on its own.</p>", unsafe_allow_html=True)
if "analysis" not in ss:
    st.info("Load a match and click **Run analysis** on the main page first.")
    st.stop()

an = ss.analysis
sample = bool(ss.get("load_key")) and "sample_gps_10hz.csv" in str(ss.load_key[0])
players = set(an.summary["player"])

# ------------------------------------------------------------------ 1. match details
st.header("1 · Match details")
c1, c2, c3 = st.columns(3)
opponent = c1.text_input("Opposition", "Sample Opposition" if sample else "")
venue = c2.radio("Venue", ["Home", "Away", "Neutral"], horizontal=True)
level = c3.selectbox("Opposition standard", ["Unknown", "Top third", "Middle third", "Bottom third"],
                     index=1 if sample else 0, help="League position, or tier, of the opponent.")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Formations** · match clock when each shape started (2nd half starts at 45:00)")
    f0 = pd.read_csv(DATA / "sample_formations.csv") if sample and (DATA / "sample_formations.csv").exists() else \
        pd.DataFrame({"half": [1], "clock": ["00:00"], "our_formation": [""], "opp_formation": [""]})
    formations = st.data_editor(f0, num_rows="dynamic", width="stretch", key="formations",
                                column_config={"half": st.column_config.SelectboxColumn(options=[1, 2])})
with c2:
    st.markdown("**Goals** · match clock and who scored")
    g0 = pd.read_csv(DATA / "sample_goals.csv") if sample and (DATA / "sample_goals.csv").exists() else \
        pd.DataFrame({"half": pd.Series(dtype=int), "clock": pd.Series(dtype=str), "team": pd.Series(dtype=str)})
    goals = st.data_editor(g0, num_rows="dynamic", width="stretch", key="goals",
                           column_config={"half": st.column_config.SelectboxColumn(options=[1, 2]),
                                          "team": st.column_config.SelectboxColumn(options=["us", "them"])})
    no_goals = st.checkbox("No goals in this match (0-0)", False)

# ------------------------------------------------------------------ 2. possession / phases / actions
st.header("2 · Possession, phases of play and on-ball actions")
SOURCES = ["None", "Sportscode / Hudl XML", "Timeline CSV (Hudl, Sportscode, Nacsport...)", "Event data CSV"]
source = st.radio("What do you have?", SOURCES, index=1 if sample else 0, horizontal=True,
                  help="Most practitioners can get an XML or CSV export from their analyst.")
segments = actions = None
src_note = ""


def mapping_editor(codes, key):
    st.markdown("**Check what each code means.** The app has guessed from the names; change anything it got wrong.")
    m = cx.default_mapping(codes)
    return st.data_editor(m, width="stretch", hide_index=True, key=key, column_config={
        "code": st.column_config.TextColumn(disabled=True),
        "use_as": st.column_config.SelectboxColumn(options=cx.USES),
        "possession": st.column_config.SelectboxColumn(options=[cx.IN, cx.OUT, cx.DEAD, ""])})


try:
    if source == SOURCES[1]:
        up = st.file_uploader("Sportscode / Hudl XML export", type=["xml"])
        src = up or (DATA / "sample_sportscode.xml" if sample else None)
        if src:
            if not up:
                st.caption("Using the sample analyst export.")
            inst = cx.parse_sportscode_xml(src)
            st.caption(f"{len(inst)} instances, {inst['code'].nunique()} codes")
            mapping = mapping_editor(inst["code"], "map_xml")
            segments, actions = cx.instances_to_context(inst, an.times, mapping, players)
            src_note = "Sportscode/Hudl XML"
    elif source == SOURCES[2]:
        up = st.file_uploader("Timeline CSV", type=["csv"])
        src = up or (DATA / "sample_timeline.csv" if sample else None)
        if src:
            if not up:
                st.caption("Using the sample timeline CSV.")
            df = read_csv_any(src)
            cols = list(df.columns)
            pick = lambda names, d=0: next((cols.index(c) for c in cols if c.lower() in names), d)
            a, b, c, d = st.columns(4)
            sc = a.selectbox("Start (video time)", cols, index=pick({"start", "start time", "in"}))
            ec = b.selectbox("End (video time)", cols, index=pick({"end", "end time", "out"}, min(1, len(cols) - 1)))
            cc_ = c.selectbox("Code", cols, index=pick({"code", "name", "event", "label"}, min(2, len(cols) - 1)))
            opts = ["(none)"] + cols
            pc = d.selectbox("Player (optional)", opts,
                             index=next((opts.index(x) for x in opts if x.lower() in {"player", "players"}), 0))
            inst = cx.parse_timeline_csv(df, sc, ec, cc_, None if pc == "(none)" else pc)
            mapping = mapping_editor(inst["code"], "map_csv")
            segments, actions = cx.instances_to_context(inst, an.times, mapping, players)
            src_note = "timeline CSV"
    elif source == SOURCES[3]:
        up = st.file_uploader("Event data CSV", type=["csv"])
        src = up or (DATA / "sample_event_data.csv" if sample else None)
        if src:
            if not up:
                st.caption("Using the sample event data.")
            df = read_csv_any(src)
            cols = list(df.columns)
            opts = ["(none)"] + cols
            pick = lambda names, o=cols: next((o.index(c) for c in o if c.lower() in names), 0)
            r1 = st.columns(4)
            per = r1[0].selectbox("Period / half", cols, index=pick({"period", "half", "period_id"}))
            mi = r1[1].selectbox("Minute", cols, index=pick({"minute", "min"}))
            se = r1[2].selectbox("Second", cols, index=pick({"second", "sec"}))
            tm = r1[3].selectbox("Team", cols, index=pick({"team", "team_name", "team.name"}))
            r2 = st.columns(4)
            ty = r2[0].selectbox("Event type", cols, index=pick({"type", "event", "type_name", "type.name"}))
            pl_ = r2[1].selectbox("Player", opts, index=pick({"player", "player_name", "player.name"}, opts))
            pt = r2[2].selectbox("Team in possession (optional)", opts,
                                 index=pick({"possession_team", "possession_team.name", "team_in_possession"}, opts))
            reset = r2[3].checkbox("Minutes restart each half", False)
            teams = sorted(df[tm].dropna().astype(str).unique())
            ours = st.selectbox("Your team", teams, index=teams.index("Sample FC") if "Sample FC" in teams else 0)
            types = sorted(df[ty].dropna().astype(str).unique())
            dead = st.multiselect("Event types that mean the ball is out of play", types,
                                  default=[t for t in types if cx.classify_code(t)[0] == "Ball out of play"])
            act = st.multiselect("Event types to count as on-ball actions", types,
                                 default=[t for t in types if cx.classify_code(t)[0] == "On-ball action"])
            segments, actions = cx.events_to_context(
                df, dict(period=per, minute=mi, second=se, team=tm, type=ty,
                         player=None if pl_ == "(none)" else pl_, possession_team=None if pt == "(none)" else pt),
                ours, dead, act, reset)
            actions = actions[actions["player"].isin(players)]
            src_note = "event data"
except ValueError as e:
    st.error(str(e))
except Exception as e:  # noqa: BLE001
    st.error(f"Couldn't read that file: {e}")

goals_df = None
if no_goals:
    goals_df = goals.iloc[0:0]
elif len(goals.dropna(subset=["half", "clock", "team"])):
    goals_df = goals.dropna(subset=["half", "clock", "team"])
form_df = formations.dropna(subset=["half", "clock"])
form_df = form_df[(form_df["our_formation"].fillna("") != "") | (form_df["opp_formation"].fillna("") != "")]

if st.button("Build context", type="primary") or "context" not in ss:
    try:
        ss.context = cx.build_context(an.times, form_df if len(form_df) else None, goals_df, segments, actions,
                                      info={"opponent": opponent, "venue": venue, "level": level},
                                      sources=[s for s in ["formations" if len(form_df) else "",
                                                           "goals" if goals_df is not None else "", src_note] if s])
        an.context = ss.context  # read by the AI prompt and the PDF
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't build the context: {e}")
        st.stop()
ctx = ss.context
an.context = ctx

have = [("Formations", ctx.has_formations), ("Score / game state", ctx.has_score),
        ("Possession", ctx.has_possession), ("Phases of play", ctx.has_phases), ("On-ball actions", len(ctx.actions) > 0)]
st.markdown(" · ".join(f"{'✅' if ok else '◻️'} {n}" for n, ok in have))
if sample:
    st.caption("Sample match: the made-up GPS doesn't slow down when the ball is out of play, so those rows look "
               "busier than real data will.")

# ------------------------------------------------------------------ 3. results
st.header("3 · The match in context")
tabs = st.tabs(["Timeline", "Splits", "Ball in play", "After the peaks", "Runs in context"])


def runs(series: pd.Series, half: int):
    v = series.to_numpy()
    out, start = [], 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[start]:
            out.append((start, i, v[start]))
            start = i
    return out


with tabs[0]:
    fig = go.Figure()
    rows = [("Game state", "game_state", ctx.has_score), ("Formation", "our_formation", ctx.has_formations),
            ("Phase", "phase", ctx.has_phases), ("Possession", "possession", ctx.has_possession)]
    seen = set()
    for label, col, ok in rows:
        if not ok:
            continue
        for half in (1, 2):
            t = ctx.timeline[ctx.timeline["half"] == half].reset_index(drop=True)
            for a, b, v in runs(t[col], half):
                if v in ("", cx.UNKNOWN):
                    continue
                x0 = a / 60 + (half - 1) * 45
                colour = COL.get(v, px.colors.qualitative.Set2[hash(v) % 8])
                fig.add_trace(go.Bar(y=[label], x=[(b - a) / 60], base=[x0], orientation="h", marker_color=colour,
                                     name=str(v), legendgroup=str(v), showlegend=v not in seen,
                                     hovertemplate=f"{v}<br>%{{base:.1f}}'–%{{customdata:.1f}}'<extra></extra>",
                                     customdata=[x0 + (b - a) / 60]))
                seen.add(v)
    if seen:
        fig.update_layout(**DARK, barmode="stack", height=320, margin=dict(l=10, r=10, t=10, b=40),
                          xaxis_title="Match minute", legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Add formations, goals or a possession source above to see the match timeline.")
    st.plotly_chart(timeline_figure(an), width="stretch")

with tabs[1]:
    options = [("possession", "Possession", ctx.has_possession), ("phase", "Phase of play", ctx.has_phases),
               ("our_formation", "Our formation", ctx.has_formations),
               ("opp_formation", "Opposition formation", ctx.has_formations),
               ("game_state", "Game state", ctx.has_score)]
    avail = [(k, n) for k, n, ok in options if ok]
    if not avail:
        st.info("Nothing to split by yet: add formations, goals or a possession source.")
    else:
        c1, c2, c3 = st.columns(3)
        by = c1.selectbox("Split by", [k for k, _ in avail], format_func=dict(avail).get)
        roles_ok = an.lineup is not None and (an.lineup["role"] != "").any()
        lv = c2.selectbox("For", ["team", "position"] + (["role"] if roles_ok else []) + ["player"],
                          format_func={"team": "Team (outfield)", "position": "Each position",
                                       "role": "Each specialised role", "player": "Each player"}.get)
        metric = c3.selectbox("Metric", ["m_per_min", "hsr_m_per_min", "sprint_m_per_min", "accels_per_10min",
                                          "decels_per_10min"],
                              format_func={"m_per_min": "Distance (m/min)", "hsr_m_per_min": "HSR (m/min)",
                                           "sprint_m_per_min": "Sprint (m/min)", "accels_per_10min": "Accels per 10 min",
                                           "decels_per_10min": "Decels per 10 min"}.get)
        sp = cx.context_split(an, ctx, by, lv)
        if sp.empty:
            st.caption("No data for this split.")
        else:
            fig = px.bar(sp, x="group", y=metric, color=by, barmode="group", hover_data=["share_of_time_pct"],
                         color_discrete_map=COL, color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(**DARK, height=420, xaxis_title="", legend_title_text="")
            st.plotly_chart(fig, width="stretch")
            st.caption("Rates are per minute spent in each context, so a phase the team was rarely in isn't "
                       "under-counted. Check the share of time before reading much into a small slice.")
            st.dataframe(sp, width="stretch", hide_index=True)

with tabs[2]:
    b = cx.ball_in_play(an, ctx)
    if b is None:
        st.info("Ball-in-play needs possession data (an analyst export or event data with ball-out-of-play events).")
    else:
        m = st.columns(4)
        for i, h in enumerate((1, 2)):
            m[i * 2].metric(f"{h}H ball in play", f"{b['halves'][h]['ball_in_play_min']} min",
                            f"{b['halves'][h]['ball_in_play_pct']}% of the half", delta_color="off")
            m[i * 2 + 1].metric(f"{h}H length", f"{b['halves'][h]['minutes']} min")
        st.dataframe(b["players"], width="stretch", hide_index=True)
        st.caption("m per ball-in-play minute lets halves and matches with different stoppage time compare fairly.")

with tabs[3]:
    labels = None
    if "efforts" in ss and DB_PATH.exists():
        labels = cc.load_labels(cc.open_db(DB_PATH), ss.get("match_id", "match-1"), ss.get("coder", "coder-1"))
    aft = cx.peak_aftermath(an, 300, ss.get("efforts"), labels)
    st.markdown("Team intensity in the 5 minutes after each peak spell, against the spell and the match average.")
    st.dataframe(aft, width="stretch", hide_index=True)
    st.caption("After intense passages, high-intensity running typically drops for a while (Ju et al., 2022). "
               "Whether that's fatigue, game state or the ball going dead is what the footage and context tell you.")

with tabs[4]:
    if "efforts" not in ss:
        ss.efforts = cc.effort_table(an)
    ec = cx.effort_context(ss.efforts, ctx)
    labels = None
    if DB_PATH.exists():
        labels = cc.load_labels(cc.open_db(DB_PATH), ss.get("match_id", "match-1"), ss.get("coder", "coder-1"))
    if labels is not None and len(labels):
        ec = ec.merge(labels[["effort_id", "category"]], on="effort_id", how="left")
    c1, c2 = st.columns(2)
    if len(ctx.actions):
        ended = ec[ec["ends_in"] != ""]
        c1.metric("Runs ending in an on-ball action", f"{len(ended)} of {len(ec)}",
                  f"{100 * len(ended) / max(len(ec), 1):.0f}%", delta_color="off")
        by_col = "category" if "category" in ec and ec["category"].notna().any() else "possession"
        tab = pd.crosstab(ended[by_col].fillna("Not coded"), ended["ends_in"])
        st.markdown(f"**What runs ended in, by {'tactical purpose' if by_col == 'category' else 'possession'}**")
        st.dataframe(tab, width="stretch")
    else:
        st.info("On-ball actions need an analyst export with player-labelled actions, or event data.")
    if ctx.has_phases:
        st.markdown("**High-intensity runs by phase of play**")
        st.dataframe(ec.groupby("phase").agg(runs=("effort_id", "size"), distance_m=("distance", "sum"),
                                              sprint_m=("sprint_m", "sum")).round(0).sort_values("runs", ascending=False),
                     width="stretch")
