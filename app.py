"""SSM Match Assistant: GPS + footage.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import ai
from pipeline.frames import extract_frame, video_duration, window_frames
from pipeline.loader import guess_columns, load_events, load_gps, load_lineup, read_csv_any
from pipeline.metrics import Settings, analyse
from pipeline.report import build_html, timeline_figure
from pipeline.sync import MatchTimes, parse_hms

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "tools"))

ai.load_env(ROOT / ".env")  # picks up ANTHROPIC_API_KEY from .env if present (see .env.example)
WORK = Path(tempfile.gettempdir()) / "ssm_match_assistant"
WORK.mkdir(exist_ok=True)


def is_hosted() -> bool:
    """True when the app is opened from anywhere other than this computer (e.g. Streamlit Cloud)."""
    try:
        host = (st.context.headers.get("host") or "").split(":")[0]
    except Exception:  # noqa: BLE001
        return False
    return host not in ("", "localhost", "127.0.0.1", "0.0.0.0")


def sample_folder() -> Path:
    d = ROOT / "sample_data"
    try:
        d.mkdir(exist_ok=True)
        (d / ".write_test").touch()
        (d / ".write_test").unlink()
        return d
    except OSError:  # read-only deploy: use a temp folder instead
        return WORK / "sample_data"


@st.cache_resource(show_spinner=False)
def ensure_sample_data() -> Path:
    """Create the synthetic test match once per server if it isn't there (first launch on the cloud)."""
    import make_sample_gps
    import make_test_video
    import make_sample_context
    d = sample_folder()
    if not (d / "sample_gps_10hz.csv").exists():
        make_sample_gps.main(d)
    if not (d / "sample_sportscode.xml").exists():
        make_sample_context.main(d)
    if not (d / "test_match.mp4").exists():
        make_test_video.main(d / "test_match.mp4", light=True)
    return d

st.set_page_config(page_title="SSM Match Assistant", page_icon="⚽", layout="wide")
st.markdown("""<style>
h1, h2, h3 {letter-spacing: .06em;}
h1 span {color:#C9A24A;}
div[data-testid="stMetricValue"] {color:#FFFFFF;}
.small {color:#A3A3A3; font-size:.9em;}
</style>""", unsafe_allow_html=True)
st.markdown("<h1>SSM MATCH ASSISTANT <span>/</span> GPS + FOOTAGE</h1>", unsafe_allow_html=True)
st.markdown("<p class='small'>Upload a raw GPS export and the match video. The app computes the numbers, "
            "finds the most intense spells, pulls frames from the video at those moments and asks the AI "
            "what was happening. Suggestions are a starting point for your own review.</p>",
            unsafe_allow_html=True)

HOSTED = is_hosted()
if HOSTED:
    st.warning("**Hosted demo.** Files you upload here go to a shared server. Use the sample data or "
               "made-up files only, and never real player data or club footage. For real data, run the app on "
               "your own computer (see the README).")

ss = st.session_state

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    use_sample = st.toggle("Use sample data", value=False,
                           help="Synthetic test match from sample_data/ (run python tools/make_sample_data.py first).")
    st.subheader("Thresholds")
    hsr = st.number_input("High-speed running (m/s)", 3.0, 9.0, 5.5, 0.1,
                          help="Set to your department's bands. 5.5 m/s = 19.8 km/h.")
    sprint = st.number_input("Sprint (m/s)", 4.0, 11.0, 7.0, 0.1, help="7.0 m/s = 25.2 km/h.")
    accel = st.number_input("Accel / decel (m/s²)", 1.0, 5.0, 3.0, 0.1)
    st.subheader("Peak windows")
    window_min = st.select_slider("Window length (min)", [1, 2, 3, 5], value=3)
    n_peaks = st.slider("Windows to analyse", 1, 8, 4)
    exclude_gk = st.checkbox("Exclude goalkeepers from team intensity", True)
    st.subheader("AI")
    try:
        owner_key = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:  # noqa: BLE001  (no secrets file)
        owner_key = ""
    typed_key = st.text_input("Anthropic API key", type="password",
                              value="" if (HOSTED or owner_key) else os.environ.get("ANTHROPIC_API_KEY", ""),
                              help="Your own key from console.anthropic.com. It's only kept for this session. "
                                   "Never commit a key to GitHub.")
    api_key = typed_key or owner_key
    if owner_key and not typed_key:
        st.caption("Using the app owner's API key.")
    model = st.text_input("Model", ai.DEFAULT_MODEL)
    dry_run = st.checkbox("Dry run (no API call)", value=not bool(api_key),
                          help="Builds the exact prompts without calling the API.")

# ------------------------------------------------------------------ 1. GPS
st.header("1 · GPS data")
sample_dir = sample_folder()
if use_sample:
    if not (sample_dir / "sample_gps_10hz.csv").exists() or not (sample_dir / "test_match.mp4").exists():
        with st.spinner("Creating the sample match (first launch only, about a minute)…"):
            sample_dir = ensure_sample_data()
    gps_files = [("sample_gps_10hz.csv", sample_dir / "sample_gps_10hz.csv")]
else:
    ups = st.file_uploader("GPS export CSV (one long file, or one file per player)", type=["csv"],
                           accept_multiple_files=True)
    gps_files = [(u.name, u) for u in ups] if ups else []

if not gps_files:
    st.info("Upload a GPS CSV to start, or switch on **Use sample data** in the sidebar.")
    st.stop()

head = read_csv_any(gps_files[0][1])
g = guess_columns(head)
cols = list(head.columns)
c1, c2, c3, c4 = st.columns(4)
time_col = c1.selectbox("Time column", cols, index=cols.index(g["time"]) if g["time"] in cols else 0)
speed_col = c2.selectbox("Speed column", cols, index=cols.index(g["speed"]) if g["speed"] in cols else 0)
pl_opts = ["(one file per player: name from the export)"] + cols
player_col = c3.selectbox("Player column", pl_opts,
                          index=pl_opts.index(g["player"]) if g["player"] in pl_opts else 0)
speed_unit = c4.radio("Speed unit", ["m/s", "km/h"], horizontal=True,
                      index=1 if speed_col and "km" in speed_col.lower() else 0)
with st.expander("Preview raw file"):
    st.dataframe(head.head(20), width="stretch")

load_key = (tuple(n for n, _ in gps_files), time_col, speed_col, player_col, speed_unit)
if ss.get("load_key") != load_key:
    with st.spinner("Reading GPS…"):
        for _, f in gps_files:
            if hasattr(f, "seek"):
                f.seek(0)
        ss.gps = load_gps(gps_files, time_col, speed_col,
                          None if player_col.startswith("(") else player_col, speed_unit)
        ss.load_key = load_key
        ss.pop("analysis", None)
gps = ss.gps
t0, t1 = gps["t"].min(), gps["t"].max()
st.success(f"{len(gps):,} samples · {gps['player'].nunique()} players · "
           f"{t0:%d %b %Y %H:%M:%S} → {t1:%H:%M:%S}")

# ------------------------------------------------------------------ 2. lineup / tags
st.header("2 · Lineup and analyst tags (optional, recommended)")
c1, c2 = st.columns(2)
with c1:
    st.markdown("<p class='small'>Lineup CSV: <code>player, position, on_min, off_min</code>. "
                "Without it, bench players wearing units count as playing.</p>", unsafe_allow_html=True)
    lu_up = None if use_sample else st.file_uploader("Lineup CSV", type=["csv"], key="lu")
with c2:
    st.markdown("<p class='small'>Tags CSV: <code>half, clock, label</code> with clock as match clock "
                "(e.g. 2, 58:20, Change to high press).</p>", unsafe_allow_html=True)
    ev_up = None if use_sample else st.file_uploader("Analyst tags CSV", type=["csv"], key="ev")
lineup = load_lineup(sample_dir / "sample_lineup.csv" if use_sample else lu_up)
events = load_events(sample_dir / "sample_events.csv" if use_sample else ev_up)
if lineup is not None:
    with st.expander("Lineup"):
        st.dataframe(lineup, width="stretch", hide_index=True)

# ------------------------------------------------------------------ 3. video + match times
st.header("3 · Video and match times")
st.markdown("<p class='small'>Enter each half's kick-off and final whistle on the <b>GPS clock</b> "
            "(as in the file), and each kick-off on the <b>video</b>. This lines up the two clocks. "
            "Use <i>Check sync</i> to confirm frames land on the right moment.</p>", unsafe_allow_html=True)
video_path = ""
vid_up = None
if use_sample:
    video_path = str(sample_dir / "test_match.mp4")
    st.caption("Using the sample match video.")
else:
    vid_up = st.file_uploader("Match video" + (" (keep it short on the hosted demo)" if HOSTED else ""),
                              type=["mp4", "mov", "m4v", "mkv"])
    if not HOSTED:
        with st.expander("Full match? Use a file path instead (faster than uploading)"):
            video_path = st.text_input("Video file path on this computer", value="",
                                       placeholder="/Users/you/Videos/match.mp4")
if vid_up is not None:
    dest = WORK / vid_up.name
    if not dest.exists() or dest.stat().st_size != vid_up.size:
        dest.write_bytes(vid_up.getbuffer())
    video_path = str(dest)
video_ok = bool(video_path) and Path(video_path).exists()
ss.video_path = video_path if video_ok else None  # used by the effort-coding page
if video_path and not video_ok:
    st.warning("Video file not found at that path.")
elif video_ok:
    dur = video_duration(video_path)
    st.caption(f"Video found · {dur / 60:.1f} min" if dur else "Video found")

d = {"date": f"{t0:%Y-%m-%d}", "h1": "19:35:00", "h1e": "20:22:12", "h2": "20:37:30", "h2e": "21:26:10",
     "v1": "03:48", "v2": "55:40"} if use_sample else {"date": f"{t0:%Y-%m-%d}", "h1": "", "h1e": "", "h2": "",
                                                        "h2e": "", "v1": "", "v2": ""}
c = st.columns(7)
date = c[0].text_input("Match date", d["date"])
h1 = c[1].text_input("1H kick-off (GPS)", d["h1"], placeholder="19:35:00")
h1e = c[2].text_input("1H end (GPS)", d["h1e"], placeholder="20:22:12")
h2 = c[3].text_input("2H kick-off (GPS)", d["h2"], placeholder="20:37:30")
h2e = c[4].text_input("2H end (GPS)", d["h2e"], placeholder="21:26:10")
v1 = c[5].text_input("1H kick-off (video)", d["v1"], placeholder="03:48")
v2 = c[6].text_input("2H kick-off (video)", d["v2"], placeholder="55:40")

times = None
if all([date, h1, h1e, h2, h2e]):
    try:
        times = MatchTimes.from_strings(date, h1, h1e, h2, h2e, v1 or None, v2 or None)
        st.caption(f"1st half {times.half_length(1) / 60:.1f} min · 2nd half {times.half_length(2) / 60:.1f} min")
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't read the times: {e}")

if times and video_ok and v1 and v2 and st.button("Check sync"):
    cols_ = st.columns(2)
    for col, (half, lab) in zip(cols_, ((1, "1H kick-off"), (2, "2H kick-off"))):
        f = extract_frame(video_path, times.video_time(half, 0), WORK / f"sync_{half}.jpg", 960)
        if f:
            col.image(str(f), caption=f"{lab} - should show the kick-off", width="stretch")

if times is None:
    st.info("Enter the match times to continue.")
    st.stop()

# ------------------------------------------------------------------ 4. analyse
st.header("4 · Numbers and peak windows")
settings = Settings(hsr=hsr, sprint=sprint, accel=accel, window_s=window_min * 60,
                    n_peaks=n_peaks, exclude_gk=exclude_gk)
run_key = (load_key, str(times), str(settings),
           None if lineup is None else lineup.to_json(), None if events is None else events.to_json())
if st.button("Run analysis", type="primary") or (ss.get("run_key") == run_key and "analysis" in ss):
    if ss.get("run_key") != run_key:
        with st.spinner("Computing metrics and peak windows…"):
            try:
                ss.analysis = analyse(gps, times, settings, lineup, events)
            except ValueError as e:
                st.error(str(e)); st.stop()
            ss.run_key = run_key
            ss.frames, ss.ai, ss.summary_ai = {}, {}, None
    an = ss.analysis
    for w in an.warnings:
        st.warning(w)
    st.plotly_chart(timeline_figure(an), width="stretch")
    with st.expander("Player summary (on-pitch time)", expanded=True):
        st.dataframe(an.summary, width="stretch", hide_index=True)
    with st.expander("Data quality"):
        st.dataframe(an.quality, width="stretch", hide_index=True)
else:
    st.stop()

an = ss.analysis

# ------------------------------------------------------------------ 5. frames + AI
st.header("5 · Footage and AI context")
c1, c2 = st.columns([1, 3])
go_ai = c1.button("Analyse windows with AI" if not dry_run else "Build prompts (dry run)", type="primary")
c2.markdown(f"<p class='small'>{len(an.peaks)} windows × 4 frames each. "
            f"{'Dry run: no API calls.' if dry_run else f'Model: {model}.'}</p>", unsafe_allow_html=True)

if video_ok and v1 and v2 and not ss.frames:
    with st.spinner("Pulling frames from the video…"):
        for p in an.peaks:
            ss.frames[p["rank"]] = window_frames(video_path, p, WORK / "frames")

if go_ai:
    if not dry_run and not api_key:
        st.error("Add an API key in the sidebar, or tick Dry run.")
    else:
        prog = st.progress(0.0, "Analysing…")
        for i, p in enumerate(an.peaks):
            try:
                ss.ai[p["rank"]] = ai.analyse_window(an, p, ss.frames.get(p["rank"], []), model, api_key, dry_run)
            except Exception as e:  # noqa: BLE001
                ss.ai[p["rank"]] = {"phase_of_play": "error", "what_the_frames_show": str(e)}
            prog.progress((i + 1) / (len(an.peaks) + 1), f"Window {i + 1} done")
        try:
            ss.summary_ai = ai.match_summary(an, [ss.ai.get(p["rank"], {}) for p in an.peaks], model, api_key, dry_run)
        except Exception as e:  # noqa: BLE001
            ss.summary_ai = {"headline": f"Summary failed: {e}"}
        prog.empty()

if ss.summary_ai:
    s = ss.summary_ai
    st.subheader("Match overview")
    st.markdown(f"**{s.get('headline', '')}**")
    for k, lab in (("key_patterns", "Key patterns"), ("data_quality_notes", "Data quality"), ("next_steps", "Next steps")):
        if s.get(k):
            st.markdown(f"*{lab}*\n" + "\n".join(f"- {x}" for x in s[k]))

for p in an.peaks:
    with st.container(border=True):
        st.subheader(f"{p['clock_start']} – {p['clock_end']}  ·  intensity rank #{p['rank']}")
        m = st.columns(5)
        m[0].metric("Team m/min", p["team_mpm"],
                    None if p["vs_match_avg_pct"] is None else f"{p['vs_match_avg_pct']:+.0f}% vs avg")
        m[1].metric("Team HSR (m)", p["team_hsr_m"])
        m[2].metric("Sprint efforts", p["team_sprints"])
        m[3].metric("GPS clock", p["gps_clock_start"])
        m[4].metric("Video time", "-" if p["video_start"] is None else
                    f"{int(p['video_start'] // 3600)}:{int(p['video_start'] % 3600 // 60):02d}:{int(p['video_start'] % 60):02d}")
        aft = ss.get("aftermath")
        if aft is None or ss.get("aftermath_key") != ss.run_key:
            from pipeline.context import peak_aftermath
            ss.aftermath, ss.aftermath_key = peak_aftermath(an, 300), ss.run_key
            aft = ss.aftermath
        a_row = aft[aft["rank"] == p["rank"]] if len(aft) else aft
        if len(a_row) and a_row.iloc[0]["next_m_per_min"] is not None:
            r_ = a_row.iloc[0]
            st.caption(f"Next 5 minutes ({r_['next_window']}): {r_['next_m_per_min']} m/min, "
                       f"{r_['vs_spell_pct']:+.0f}% vs this spell, {r_['vs_match_avg_pct']:+.0f}% vs match average.")
        if getattr(an, "context", None) is not None:
            from pipeline.context import describe_spell_context, spell_context
            line = describe_spell_context(spell_context(an.context, p["half"], p["start_sec"], p["end_sec"]))
            if line:
                st.caption("Context: " + line)
        fr = ss.frames.get(p["rank"], [])
        if fr:
            ic = st.columns(len(fr))
            for col, f in zip(ic, fr):
                col.image(str(f["path"]), caption=f["clock"], width="stretch")
        else:
            st.caption("No frames: add the video path and both video kick-off times.")
        if fr and st.toggle("Show clip", key=f"clip_{p['rank']}", help="The most intense 60 s of this spell."):
            from pipeline.video_pack import spell_clip
            with st.spinner("Cutting the clip…"):
                clip = spell_clip(an, video_path, p, WORK / "spell_clips", 60)
            if clip:
                st.video(str(clip))
        if p["events"]:
            st.markdown("**Analyst tags:** " + " · ".join(f"{e['clock']} {e['label']}" for e in p["events"]))
        r = ss.ai.get(p["rank"])
        if r:
            st.markdown(f"**{r.get('phase_of_play', '')}** · confidence: {r.get('confidence', '-')}")
            st.markdown(f"*What the frames show:* {r.get('what_the_frames_show', '')}")
            if r.get("link_to_numbers"):
                st.markdown(f"*Link to the numbers:* {r['link_to_numbers']}")
            cc = st.columns(3)
            for col, (k, lab) in zip(cc, (("caveats", "Caveats"), ("questions_for_review", "Check on full video"),
                                          ("training_considerations", "Training considerations"))):
                if r.get(k):
                    col.markdown(f"**{lab}**\n" + "\n".join(f"- {x}" for x in r[k]))
            if r.get("_prompt"):
                with st.expander("Prompt sent to the AI"):
                    st.code(r["_prompt"], language=None)
        with st.expander("Player numbers in this window"):
            st.dataframe(p["players"], width="stretch", hide_index=True)

# ------------------------------------------------------------------ 6. export
st.header("6 · Export")
html_doc = build_html(an, ss.frames, ss.ai, ss.summary_ai)
if st.button("Prepare PDF report", help="The match report as a PDF: timeline, player table, peak spells with frames, "
                                       "AI context and, if coded, contextualised running."):
    with st.spinner("Building the PDF…"):
        from pipeline import contextual as cx
        from pipeline.pdf_report import build_match_pdf
        efforts = labels = None
        db = Path(os.environ.get("SSM_LABELS_DB", ROOT / "labels" / "labels.db"))
        if "efforts" in ss and db.exists():
            efforts = ss.efforts
            labels = cx.load_labels(cx.open_db(db), ss.get("match_id", "match-1"), ss.get("coder", "coder-1"))
        ss.match_pdf = build_match_pdf(an, ss.frames, ss.ai, ss.summary_ai, efforts, labels,
                                       note="Synthetic demo data" if use_sample else "",
                                       accels=ss.get("accels"), decels=ss.get("decels"))
        ss.match_pdf_key = ss.run_key
if ss.get("match_pdf") and ss.get("match_pdf_key") == ss.get("run_key"):
    st.download_button("Download PDF report", ss.match_pdf, "match_report.pdf", "application/pdf", type="primary")
if video_ok and v1 and v2:
    st.markdown("**Video**")
    vc1, vc2 = st.columns([2, 3])
    pack_len = vc1.selectbox("Clip per spell", [30, 60, 0], index=1,
                             format_func=lambda x: f"Most intense {x} s" if x else "Whole spell (slow on long videos)")
    b1, b2 = vc2.columns(2)
    from pipeline import video_pack as vp
    if b1.button("Prepare highlight reel", help="One MP4: a title card and the most intense 30 s of each spell."):
        with st.spinner("Cutting and joining clips…"):
            reel = vp.highlight_reel(an, video_path, WORK / f"highlights_{abs(hash(ss.run_key))}.mp4",
                                     note="Synthetic demo data" if use_sample else "")
            ss.reel = reel.read_bytes() if reel else None
    if b2.button("Prepare video pack (ZIP)", help="report.html with a clip beside each spell, the clips and the reel."):
        with st.spinner("Cutting clips and building the pack… this takes a while for long spells"):
            ss.pack = vp.video_pack_zip(an, video_path, ss.frames, ss.ai, ss.summary_ai,
                                        WORK / f"pack_{abs(hash(ss.run_key))}_{pack_len}", pack_len or None,
                                        note="Synthetic demo data" if use_sample else "")
    if ss.get("reel"):
        st.download_button("Download highlight reel (MP4)", ss.reel, "highlights.mp4", "video/mp4")
    if ss.get("pack"):
        st.download_button("Download video pack (ZIP)", ss.pack, "match_video_pack.zip", "application/zip")
c1, c2, c3 = st.columns(3)
c1.download_button("Download HTML report", html_doc, "match_report.html", "text/html")
c2.download_button("Player summary CSV", an.summary.to_csv(index=False), "player_summary.csv", "text/csv")
c3.download_button("AI results JSON", json.dumps({"summary": ss.summary_ai, "windows": ss.ai}, indent=2, default=str),
                   "ai_results.json", "application/json")
