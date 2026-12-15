"""One player in detail, or 2-4 players side by side."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import contextual as cx  # noqa: E402
from pipeline import pdf_report  # noqa: E402
from pipeline import players as pl  # noqa: E402
from pipeline.frames import window_frames  # noqa: E402

st.set_page_config(page_title="Players", page_icon="⚽", layout="wide")
ss = st.session_state
WORK = Path(tempfile.gettempdir()) / "ssm_match_assistant"
DB_PATH = Path(os.environ.get("SSM_LABELS_DB", ROOT / "labels" / "labels.db"))
COLOURS = ["#C9A24A", "#5B8DEF", "#E07A5F", "#81B29A", "#B388EB", "#F2CC8F"]
CAT_COLOURS = ["#C9A24A", "#D9A520", "#8C7A4B", "#E8D9A8", "#6E5A2A", "#B08D3C", "#F2E6C2",
               "#A3A3A3", "#6B6B6B", "#D4D4D4", "#4A4A4A", "#8A8A8A"]
CAT_ORDER = [c["name"] for c in cx.load_taxonomy()["categories"] if c["phase"] != "Not coded"]
DARK = dict(paper_bgcolor="#0A0A0A", plot_bgcolor="#0A0A0A", font_color="#FFFFFF")

st.markdown("<h1>PLAYERS <span style='color:#C9A24A'>/</span> ONE PLAYER OR SIDE BY SIDE</h1>", unsafe_allow_html=True)
if "analysis" not in ss:
    st.info("Load a match and click **Run analysis** on the main page first.")
    st.stop()

an = ss.analysis
table = pl.per90_table(an)
outfield = table[table["position"].str.upper() != "GK"]["player"].tolist() or table["player"].tolist()
mode = st.radio("View", ["One player", "Compare players"], horizontal=True)
st.caption("Differences between players reflect role, tactical instructions, game state and minutes as much as "
           f"physical capacity. Under {pl.SHORT_MINUTES} minutes, per-90 numbers swing a lot and are flagged.")


def timeline_fig(players: list[str]) -> go.Figure:
    fig = go.Figure()
    team = pl.team_timeline(an)
    for half in (1, 2):
        h = team[team["half"] == half]
        fig.add_trace(go.Scatter(x=h["minute"], y=h["team_mpm"], mode="lines", line=dict(color="#555", width=1),
                                 name="Team (outfield)", showlegend=half == 1, legendgroup="team"))
    for i, p in enumerate(players):
        tl = pl.player_timeline(an, p)
        for half in (1, 2):
            h = tl[tl["half"] == half]
            fig.add_trace(go.Scatter(x=h["minute"], y=h["m_per_min"], mode="lines", name=p, legendgroup=p,
                                     showlegend=half == 1, line=dict(color=COLOURS[i % 6], width=2)))
    fig.update_layout(**DARK, height=340, margin=dict(l=40, r=10, t=30, b=40),
                      xaxis_title="Match minute", yaxis_title=f"m/min (rolling {an.settings.window_s // 60}-min)",
                      legend=dict(orientation="h", y=-0.25))
    return fig


def frames_for(player: str, spells: list[dict]) -> dict:
    out = {}
    if not ss.get("video_path"):
        return out
    for sp in spells:
        out[(player, sp["half"], sp["start_sec"])] = window_frames(ss.video_path, sp, WORK / "player_frames")
    return out


def note() -> str:
    return "Synthetic demo data" if ss.get("load_key") and "sample_gps_10hz.csv" in str(ss.load_key[0]) else ""


# ------------------------------------------------------------------ one player
if mode == "One player":
    p = st.selectbox("Player", outfield)
    row = table.set_index("player").loc[p]
    avg, peers = pl.peer_average(an, p)
    st.subheader(f"{p} · {row['position'] or '?'}" + (f" · {row['role']}" if row.get("role") else "")
                 + f" · {row['minutes']:.0f} min")
    if row["short_minutes"]:
        st.warning(f"Under {pl.SHORT_MINUTES} minutes: treat per-90 numbers with care.")
    if row["data_flag"]:
        st.warning(f"Data quality: {row['data_flag']}. Numbers may be under-reported.")
    cols = st.columns(5)
    for i, (c, lab, unit) in enumerate(pl.PER90):
        delta = None
        if avg is not None and avg[c]:
            delta = f"{100 * (row[c] / avg[c] - 1):+.0f}% vs {peers}"
        cols[i % 5].metric(f"{lab} ({unit})", f"{row[c]:g}", delta, delta_color="off")
    if avg is None:
        st.caption("No other player in this role or position with enough minutes to compare against.")
    st.plotly_chart(timeline_fig([p]), width="stretch")

    st.markdown("#### Their most intense spells")
    spells = pl.player_peaks(an, p)
    fr = frames_for(p, spells)
    for sp in spells:
        with st.container(border=True):
            st.markdown(f"**{sp['clock_start']} – {sp['clock_end']}** · {sp['team_mpm']} m/min "
                        f"({sp['vs_match_avg_pct']:+.0f}% vs their match average)")
            f = fr.get((p, sp["half"], sp["start_sec"]), [])
            if f:
                ic = st.columns(len(f))
                for col, x in zip(ic, f):
                    col.image(str(x["path"]), caption=x["clock"], width="stretch")
            if f and st.toggle("Show clip", key=f"pclip_{p}_{sp['half']}_{sp['start_sec']}",
                               help="Their most intense 30 s of this spell."):
                from pipeline.video_pack import spell_clip
                with st.spinner("Cutting the clip…"):
                    clip = spell_clip(an, ss.video_path, sp, WORK / "player_clips", 30)
                if clip:
                    st.video(str(clip))
            if sp["events"]:
                st.caption("Analyst tags: " + " · ".join(f"{e['clock']} {e['label']}" for e in sp["events"]))

    if "efforts" in ss and DB_PATH.exists():
        L = cx.load_labels(cx.open_db(DB_PATH), ss.get("match_id", "match-1"), ss.get("coder", "coder-1"))
        if len(L):
            prof = cx.profile(ss.efforts, L, an.summary)
            mine = prof[prof["player"] == p]
            if len(mine):
                st.markdown("#### What their high-intensity running was for")
                fig = px.bar(mine, x="distance_p90", y="category", orientation="h", color="phase",
                             color_discrete_map={"In possession": "#C9A24A", "Out of possession": "#A3A3A3",
                                                 "Other": "#555"})
                fig.update_layout(**DARK, height=360, xaxis_title="High-intensity distance per 90 (m)",
                                  yaxis_title="", legend_title_text="")
                st.plotly_chart(fig, width="stretch")
    chosen = [p]

# ------------------------------------------------------------------ comparison
else:
    chosen = st.multiselect("Players (2 to 4)", outfield, default=outfield[:2], max_selections=4)
    if len(chosen) < 2:
        st.info("Pick at least two players.")
        st.stop()
    cmp = pl.comparison(an, chosen)
    short = cmp[cmp["short_minutes"]]["player"].tolist()
    if short:
        st.warning(f"Under {pl.SHORT_MINUTES} minutes, so per-90 numbers are less reliable: {', '.join(short)}.")
    flagged = cmp[cmp["data_flag"] != ""]
    for _, r in flagged.iterrows():
        st.warning(f"{r['player']}: {r['data_flag']}. Numbers may be under-reported.")

    long = cmp.melt(id_vars=["player"], value_vars=[c for c, _, _ in pl.PER90], var_name="metric", value_name="value")
    names = {c: f"{lab} ({u})" for c, lab, u in pl.PER90}
    long["metric"] = long["metric"].map(names)
    fig = px.bar(long, x="player", y="value", color="player", facet_col="metric", facet_col_wrap=5,
                 color_discrete_sequence=COLOURS, category_orders={"player": chosen})
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(showticklabels=False, title_text="")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(**DARK, height=520, legend_title_text="", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    show = cmp.drop(columns=["short_minutes"]).rename(columns={"data_flag": "data quality", **names})
    st.dataframe(show, width="stretch", hide_index=True)
    st.plotly_chart(timeline_fig(chosen), width="stretch")

    if "efforts" in ss and DB_PATH.exists():
        L = cx.load_labels(cx.open_db(DB_PATH), ss.get("match_id", "match-1"), ss.get("coder", "coder-1"))
        if len(L):
            prof = cx.profile(ss.efforts, L, an.summary)
            prof = prof[prof["player"].isin(chosen)]
            if len(prof):
                st.markdown("#### What their high-intensity running was for")
                fig = px.bar(prof, x="player", y="distance_p90", color="category",
                             category_orders={"player": chosen, "category": CAT_ORDER},
                             color_discrete_sequence=CAT_COLOURS)
                fig.update_layout(**DARK, height=420, yaxis_title="High-intensity distance per 90 (m)",
                                  xaxis_title="", legend_title_text="")
                st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ PDF
st.divider()
if st.button("Prepare PDF", help="A report of the player, or the comparison, with their top spells."):
    with st.spinner("Building the PDF…"):
        frames = {}
        for p in chosen:
            frames.update(frames_for(p, pl.player_peaks(an, p)))
        ss.players_pdf = pdf_report.build_players_pdf(an, chosen, frames, note=note())
        ss.players_pdf_for = list(chosen)
if ss.get("players_pdf") and ss.get("players_pdf_for") == list(chosen):
    st.download_button("Download PDF", ss.players_pdf, file_name="player_report.pdf", mime="application/pdf")
if ss.get("video_path") and st.button("Prepare player highlight reel",
                                      help="Each chosen player's top spells: a card and their most intense 30 s."):
    from pipeline import video_pack as vp
    with st.spinner("Cutting and joining clips…"):
        spells = [sp for p in chosen for sp in pl.player_peaks(an, p)]
        reel = vp.highlight_reel(an, ss.video_path, WORK / f"players_{'_'.join(c.replace(' ', '') for c in chosen)}.mp4",
                                 peaks=spells, title=" vs ".join(chosen) if len(chosen) > 1 else chosen[0], note=note())
        ss.players_reel, ss.players_reel_for = (reel.read_bytes() if reel else None), list(chosen)
if ss.get("players_reel") and ss.get("players_reel_for") == list(chosen):
    st.download_button("Download player reel (MP4)", ss.players_reel, "player_highlights.mp4", "video/mp4")
