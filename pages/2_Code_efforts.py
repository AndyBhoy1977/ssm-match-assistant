"""Code every high-intensity effort by its tactical purpose, one clip at a time."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import contextual as cx  # noqa: E402

st.set_page_config(page_title="Code efforts", page_icon="⚽", layout="wide")
ss = st.session_state
WORK = Path(tempfile.gettempdir()) / "ssm_match_assistant"
DB_PATH = Path(os.environ.get("SSM_LABELS_DB", ROOT / "labels" / "labels.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

st.markdown("<h1>CODE EFFORTS <span style='color:#C9A24A'>/</span> TACTICAL PURPOSE</h1>", unsafe_allow_html=True)
if "analysis" not in ss:
    st.info("Load a match and click **Run analysis** on the main page first.")
    st.stop()

an = ss.analysis
tax = cx.load_taxonomy()
if ss.get("efforts_key") != ss.get("run_key"):
    ss.efforts = cx.effort_table(an)
    ss.accels = cx.event_table(an, "accel", ss.efforts)
    ss.decels = cx.event_table(an, "decel", ss.efforts)
    ss.efforts_key = ss.get("run_key")
    ss.cursor = 0
con = cx.open_db(DB_PATH)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Coding")
    match_id = st.text_input("Match ID", ss.get("match_id", "match-1"),
                             help="Labels are saved per match. Use the same ID to pick up where you left off.")
    ss.match_id = match_id
    coder = st.text_input("Coder", ss.get("coder", "coder-1"),
                          help="Use a second name (e.g. andy-recode) to code a reliability sample.")
    ss.coder = coder
    kind = st.radio("Code", ["High-intensity runs", "Accelerations", "Decelerations"],
                    help="Accelerations and decelerations linked to a coded run take that run's label automatically.")
    E = {"High-intensity runs": ss.efforts, "Accelerations": ss.accels, "Decelerations": ss.decels}[kind]
    skip_linked = False
    if kind != "High-intensity runs":
        skip_linked = st.checkbox("Skip ones linked to a coded run", True,
                                  help="They inherit the run's label. Untick to code them yourself anyway.")
    players = st.multiselect("Players", sorted(E["player"].unique()))
    recode = st.checkbox("Reliability sample only (10%)", help="Code these again later under a second coder name.")
    only_new = st.checkbox("Only efforts not yet coded", True)
    up = st.file_uploader("Load labels CSV", type=["csv"],
                          help="Carry on from a labels CSV you downloaded earlier (Profiles page).")
    if up is not None and ss.get("imported") != up.name:
        n = cx.import_labels(con, pd.read_csv(up, dtype=str))
        ss.imported = up.name
        st.success(f"Loaded {n} labels.")
    st.subheader("AI suggestions (optional)")
    backend = st.selectbox("Backend", ["none", "ollama", "claude"],
                           help="ollama: free, runs on your computer. claude: needs an API key (paid).")
    ai_model = st.text_input("Model", "llava" if backend == "ollama" else "")
    st.caption("A suggestion only ever pre-selects a category. You confirm every label.")

labels = cx.load_labels(con, match_id, coder)
queue = cx.recode_sample(E) if recode else E
if players:
    queue = queue[queue["player"].isin(players)]
if only_new:
    queue = queue[~queue["effort_id"].isin(labels["effort_id"])]
if skip_linked:
    queue = queue[~queue["linked_effort"].isin(labels["effort_id"])]

pool = cx.recode_sample(E) if recode else E
total = len(pool)
done = int(pool["effort_id"].isin(labels["effort_id"]).sum())
inherited = int(((~pool["effort_id"].isin(labels["effort_id"]))
                 & pool.get("linked_effort", pd.Series("", index=pool.index)).isin(labels["effort_id"])).sum())
st.progress(min(1.0, (done + inherited) / max(total, 1)),
            text=f"{kind}: {done} coded" + (f" + {inherited} inherited from runs" if inherited else "")
                 + f" of {total} by {coder}")
if kind != "High-intensity runs":
    st.caption("The categories were defined for high-intensity running. Using them for accelerations and "
               "decelerations is an extension of the published framework, so treat those profiles as exploratory.")

if queue.empty:
    st.success("Nothing left in this queue. See **Profiles** for the results.")
    st.stop()

cur = ss.get("cursor", 0) % len(queue)
e = queue.iloc[cur]
existing = labels[labels["effort_id"] == e["effort_id"]]

# ------------------------------------------------------------------ the effort
left, right = st.columns([3, 2], gap="large")
with left:
    clip = cx.cut_clip(ss.video_path, e, WORK / "clips") if ss.get("video_path") else None
    if clip:
        st.video(str(clip), autoplay=True, loop=True, muted=True)
        st.caption("Clip runs from 3 s before the effort to 2 s after it.")
    else:
        st.warning("No video: add the video and both kick-off times on the main page.")
with right:
    st.subheader(f"{e['player']} · {e['position'] or '?'} · {e['clock']}")
    m = st.columns(3)
    m[0].metric("Duration", f"{e['duration']:.1f} s")
    if e["kind"] == "hsr":
        m[1].metric("Distance (m)", f"{e['distance']:.0f}", f"{e['sprint_m']:.0f} m sprinting" if e["sprint_m"] else None,
                    delta_color="off")
        m[2].metric("Peak (m/s)", f"{e['peak_speed']:.1f}")
    else:
        m[1].metric(("Accel" if e["kind"] == "accel" else "Decel") + " (m/s²)", f"{e['peak_acc']:.1f}")
        m[2].metric("Top speed (m/s)", f"{e['peak_speed']:.1f}")
        if e["linked_effort"]:
            lk = labels[labels["effort_id"] == e["linked_effort"]]
            st.caption("Part of a high-intensity run" + (f", coded as **{lk['category'].iloc[0]}**." if len(lk) else
                                                         " that isn't coded yet."))

    names = cx.category_names(tax)
    suggestion = ss.get("suggestions", {}).get(e["effort_id"], {})
    if backend != "none" and not suggestion and ss.get("video_path"):
        if st.button("Get AI suggestion"):
            try:
                suggestion = cx.suggest_label(ss.video_path, e, WORK / "ai_frames", backend, ai_model)
            except Exception as ex:  # noqa: BLE001
                suggestion = {"category": "", "confidence": "low", "reason": f"Failed: {ex}"}
            ss.setdefault("suggestions", {})[e["effort_id"]] = suggestion
    if suggestion:
        st.info(f"AI suggests **{suggestion.get('category') or 'nothing usable'}** "
                f"({suggestion.get('confidence', '?')} confidence). {suggestion.get('reason', '')}")

    default = (existing["category"].iloc[0] if len(existing) else suggestion.get("category")) or None
    k = e["effort_id"]
    labelled = [f"{c['name']}  ·  {c['phase']}" for c in tax["categories"]]
    pick = st.radio("Tactical purpose", labelled, key=f"cat_{k}",
                    index=names.index(default) if default in names else None)
    cat_name = pick.split("  ·  ")[0] if pick else None
    option = secondary = ""
    if cat_name:
        c = cx.category(tax, cat_name)
        st.caption(c["definition"])
        if c["options"]:
            option = st.selectbox("Direction / zone", [""] + c["options"], key=f"opt_{k}")
        secondary = st.selectbox("Hybrid run? Secondary action", [""] + [n for n in names[:11] if n != cat_name],
                                 key=f"sec_{k}", help="Only if the run clearly combined two actions.")
    notes = st.text_input("Notes", key=f"notes_{k}")

    b1, b2, b3 = st.columns(3)
    if b1.button("Save and next", type="primary", disabled=not cat_name):
        cx.save_label(con, match_id, coder, e, cat_name, option, secondary, notes,
                      suggestion.get("category", ""), suggestion.get("confidence", ""))
        if not only_new:
            ss.cursor = cur + 1
        st.rerun()
    if b2.button("Skip"):
        ss.cursor = cur + 1
        st.rerun()
    if b3.button("Back"):
        ss.cursor = max(0, cur - 1)
        st.rerun()
