"""Contextualised profiles, peak-spell context and coding reliability."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import contextual as cx  # noqa: E402

st.set_page_config(page_title="Profiles", page_icon="⚽", layout="wide")
ss = st.session_state
DB_PATH = Path(os.environ.get("SSM_LABELS_DB", ROOT / "labels" / "labels.db"))

st.markdown("<h1>PROFILES <span style='color:#C9A24A'>/</span> CONTEXTUALISED RUNNING</h1>", unsafe_allow_html=True)
if "efforts" not in ss or "analysis" not in ss:
    st.info("Run the analysis on the main page, then code some efforts first.")
    st.stop()

an, E = ss.analysis, ss.efforts
con = cx.open_db(DB_PATH)
match_id = ss.get("match_id", "match-1")
coder = st.sidebar.text_input("Coder", ss.get("coder", "coder-1"))
L = cx.load_labels(con, match_id, coder)
st.caption(f"Match **{match_id}** · coder **{coder}** · {len(L)} of {len(E)} efforts coded")
if L.empty:
    st.info("No labels yet for this match and coder.")
    st.stop()
if len(L) < len(E):
    st.warning(f"{len(E) - len(L)} efforts aren't coded yet, so these profiles are incomplete.")
not_vis = int((L["category"] == "Not visible").sum())
if not_vis:
    st.caption(f"{not_vis} efforts marked Not visible are left out of the profiles.")

P = cx.profile(E, L, an.summary)
if "accels" not in ss:
    ss.accels = cx.event_table(an, "accel", E)
    ss.decels = cx.event_table(an, "decel", E)
GOLD = ["#C9A24A", "#D9A520", "#8C7A4B", "#E8D9A8", "#6E5A2A", "#B08D3C", "#F2E6C2"]
GREY = ["#A3A3A3", "#6B6B6B", "#D4D4D4", "#4A4A4A", "#8A8A8A"]

st.header("By tactical purpose")
c1, c2 = st.columns([3, 1])
measure = c1.radio("Measure", list(cx.MEASURES), horizontal=True, format_func=cx.MEASURES.get)
per90 = c2.toggle("Per 90 minutes", True)
MP = cx.measure_profile(measure, E, L, an.summary, ss.accels, ss.decels)
order = [c["name"] for c in cx.load_taxonomy()["categories"] if c["phase"] in ("In possession", "Out of possession", "Other")]
if MP.empty:
    st.caption("Nothing coded for this measure yet.")
else:
    y = "value_p90" if per90 else "value"
    fig = px.bar(MP, x="player", y=y, color="category", category_orders={"category": order},
                 color_discrete_sequence=GOLD + GREY, hover_data=["position", "phase", "value", "inherited"])
    fig.update_layout(paper_bgcolor="#0A0A0A", plot_bgcolor="#0A0A0A", font_color="#FFFFFF", height=460,
                      legend_title_text="", xaxis_title="",
                      yaxis_title=cx.MEASURES[measure] + (" per 90" if per90 else ""))
    st.plotly_chart(fig, width="stretch")
    st.caption("In-possession categories in gold, out-of-possession in grey. Hover for the numbers.")
    if measure in ("accels", "decels"):
        n, inh = int(MP["value"].sum()), int(MP["inherited"].sum())
        st.caption(f"{inh} of these {n} take their label from the run they belong to; the rest were coded directly. "
                   "The categories were defined for high-intensity running, so treat these as exploratory.")

st.header("In vs out of possession")
split = (MP.groupby(["player", "position", "phase"])["value_p90"].sum().unstack(fill_value=0).reset_index()
         if len(MP) else P.groupby(["player", "position", "phase"])["distance_p90"].sum().unstack(fill_value=0).reset_index())
st.caption(cx.MEASURES[measure] + " per 90, split by phase")
st.dataframe(split, width="stretch", hide_index=True)

st.header("What happened in the peak spells")
pc = cx.peak_context(E, L, an.peaks)
if pc.empty:
    st.caption("No coded efforts fall inside the peak spells yet.")
else:
    st.dataframe(pc.pivot_table(index="category", columns="spell", values="efforts", fill_value=0),
                 width="stretch")

st.header("Reliability")
coders = sorted(cx.load_labels(con, match_id)["coder"].unique())
if len(coders) < 2:
    st.caption("Code the reliability sample under a second coder name (Code efforts page) to see agreement here.")
else:
    c1, c2 = st.columns(2)
    a = c1.selectbox("Coder A", coders, index=0)
    b = c2.selectbox("Coder B", coders, index=1)
    r = cx.agreement(cx.load_labels(con, match_id, a), cx.load_labels(con, match_id, b))
    m = st.columns(3)
    m[0].metric("Efforts both coded", r["n"])
    m[1].metric("Agreement", "-" if r["agreement_pct"] is None else f"{r['agreement_pct']}%")
    m[2].metric("Cohen's kappa", "-" if r["kappa"] is None else r["kappa"])

st.header("Export")
c1, c2 = st.columns(2)
c1.download_button("Labels CSV", L.to_csv(index=False), f"{match_id}_labels.csv", "text/csv")
c2.download_button("Profiles CSV", P.to_csv(index=False), f"{match_id}_profiles.csv", "text/csv")
