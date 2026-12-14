"""Timeline chart and a self-contained HTML match report in SSM colours."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

BG, CARD, GOLD, GOLD_HI, WHITE, GREY = "#0A0A0A", "#141414", "#C9A24A", "#D9A520", "#FFFFFF", "#A3A3A3"


def timeline_figure(analysis) -> go.Figure:
    """Team rolling intensity across the match with the peak windows shaded."""
    W = analysis.settings.window_s
    t = analysis.team_series.dropna(subset=["team_mpm"]).copy()
    # x = match minute at the window's midpoint
    t["minute"] = (t["start_sec"] + W / 2) / 60 + (t["half"] - 1) * 45
    fig = go.Figure()
    for half, name in ((1, "1st half"), (2, "2nd half")):
        h = t[t["half"] == half]
        fig.add_trace(go.Scatter(x=h["minute"], y=h["team_mpm"], mode="lines", name=name,
                                 line=dict(color=GOLD if half == 1 else GOLD_HI, width=2.5),
                                 hovertemplate="%{x:.1f}' - %{y:.0f} m/min<extra></extra>"))
    for p in analysis.peaks:
        x0 = p["start_sec"] / 60 + (p["half"] - 1) * 45
        fig.add_vrect(x0=x0, x1=x0 + W / 60, fillcolor=GOLD, opacity=0.18, line_width=0,
                      annotation_text=f"#{p['rank']}", annotation_position="top left",
                      annotation_font_color=WHITE)
    if analysis.peaks and analysis.peaks[0].get("match_avg_mpm"):
        fig.add_hline(y=analysis.peaks[0]["match_avg_mpm"], line_dash="dot", line_color=GREY,
                      annotation_text="match average", annotation_font_color=GREY)
    fig.update_layout(
        title=f"Team outfield intensity - rolling {W // 60}-min (m/min)",
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=WHITE, family="Inter, Arial"),
        xaxis=dict(title="Match minute", gridcolor="#222", zeroline=False),
        yaxis=dict(title="m/min", gridcolor="#222", zeroline=False),
        legend=dict(orientation="h", y=-0.2), margin=dict(l=50, r=20, t=60, b=50), height=380,
    )
    return fig


def _table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No data</p>"
    return df.to_html(index=False, classes="tbl", border=0, na_rep="-")


def _list(items) -> str:
    items = [i for i in (items or []) if i]
    return "<ul>" + "".join(f"<li>{html.escape(str(i))}</li>" for i in items) + "</ul>" if items else "<p class='muted'>-</p>"


def _img(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build_html(analysis, frames_by_peak: dict[int, list[dict]], ai_by_peak: dict[int, dict],
               summary_ai: dict | None, title: str = "Match physical + video report",
               clips_by_peak: dict[int, str] | None = None) -> str:
    """clips_by_peak: relative paths to spell clips, played next to each spell (used by the video pack)."""
    clips_by_peak = clips_by_peak or {}
    st = analysis.settings
    fig_html = timeline_figure(analysis).to_html(full_html=False, include_plotlyjs=True)
    warn = "".join(f"<li>{html.escape(w)}</li>" for w in analysis.warnings)

    summ = ""
    if summary_ai:
        summ = f"""<section class="card">
          <h2>Match overview</h2>
          <p class="lead">{html.escape(summary_ai.get('headline', ''))}</p>
          <h3>Key patterns</h3>{_list(summary_ai.get('key_patterns'))}
          <h3>Next steps</h3>{_list(summary_ai.get('next_steps'))}
        </section>"""

    windows = []
    for p in analysis.peaks:
        fr = frames_by_peak.get(p["rank"], [])
        ai = ai_by_peak.get(p["rank"], {})
        imgs = "".join(f"<figure><img src='{_img(f['path'])}'/><figcaption>{f['clock']}</figcaption></figure>"
                       for f in fr) or "<p class='muted'>No frames (no video, or video times not set)</p>"
        ev = _list([f"{e['clock']} - {e['label']}" for e in p["events"]])
        ai_html = ""
        if ai:
            ai_html = f"""<div class="ai">
              <div class="pill">{html.escape(str(ai.get('phase_of_play', '')))}</div>
              <span class="muted"> confidence: {html.escape(str(ai.get('confidence', '-')))}</span>
              <h4>What the frames show</h4><p>{html.escape(str(ai.get('what_the_frames_show', '')))}</p>
              <h4>Link to the numbers</h4><p>{html.escape(str(ai.get('link_to_numbers', '')))}</p>
              <h4>Caveats</h4>{_list(ai.get('caveats'))}
              <h4>Check on the full video</h4>{_list(ai.get('questions_for_review'))}
              <h4>Training considerations</h4>{_list(ai.get('training_considerations'))}
            </div>"""
        vs = p.get("vs_match_avg_pct")
        windows.append(f"""<section class="card">
          <h2>{p['clock_start']} - {p['clock_end']} <span class="muted" style="font-size:.6em">intensity rank #{p['rank']}</span></h2>
          <div class="stats">
            <div><b>{p['team_mpm']}</b><span>team m/min</span></div>
            <div><b>{'' if vs is None else f'{vs:+.0f}%'}</b><span>vs match avg</span></div>
            <div><b>{p['team_hsr_m']}</b><span>team HSR m</span></div>
            <div><b>{p['team_sprints']}</b><span>sprint efforts</span></div>
          </div>
          {f'<video controls preload="metadata" src="{html.escape(clips_by_peak[p["rank"]])}"></video>' if p["rank"] in clips_by_peak else ''}
          <div class="frames">{imgs}</div>
          <h3>Analyst tags</h3>{ev}
          {ai_html}
          <details><summary>Player numbers in this window</summary>{_table(p['players'])}</details>
        </section>""")

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
<style>
body{{background:{BG};color:{WHITE};font-family:Inter,Arial,sans-serif;margin:0;padding:32px;max-width:1200px;margin:auto}}
h1{{letter-spacing:.12em;text-transform:uppercase;font-weight:800;margin:0}}
h1 span{{color:{GOLD}}} h2{{color:{GOLD};letter-spacing:.06em;margin-top:0}} h3,h4{{color:{GREY};margin:18px 0 6px}}
.card{{background:{CARD};border:1px solid rgba(201,162,74,.35);border-radius:16px;padding:24px;margin:22px 0}}
.muted{{color:{GREY}}} .lead{{font-size:1.15em}}
.warn{{border-color:{GOLD_HI}}} .warn li{{margin:4px 0}}
.stats{{display:flex;gap:28px;flex-wrap:wrap;margin-bottom:16px}} .stats div{{display:flex;flex-direction:column}}
.stats b{{font-size:1.8em;color:{WHITE}}} .stats span{{color:{GREY};font-size:.85em}}
video{{width:100%;border-radius:10px;margin-bottom:12px;background:#000}}
.frames{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}}
figure{{margin:0}} figure img{{width:100%;border-radius:8px;display:block}} figcaption{{color:{GREY};font-size:.85em;margin-top:4px}}
.pill{{display:inline-block;background:{GOLD};color:{BG};font-weight:800;padding:4px 12px;border-radius:99px}}
.ai{{border-top:1px solid #2a2a2a;margin-top:18px;padding-top:14px}}
table.tbl{{border-collapse:collapse;width:100%;font-size:.9em}} .tbl th{{color:{GOLD};text-align:left;border-bottom:1px solid #333;padding:6px}}
.tbl td{{border-bottom:1px solid #222;padding:6px}} details summary{{cursor:pointer;color:{GOLD};margin-top:14px}}
.foot{{color:{GREY};font-size:.85em;margin-top:30px}}
</style></head><body>
<h1>{html.escape(title)} <span>/</span></h1>
<p class="muted">Thresholds: HSR &ge; {st.hsr} m/s, sprint &ge; {st.sprint} m/s, accel/decel &ge; {st.accel} m/s&sup2;.
Peak windows: {st.window_s // 60}-min rolling, outfield players{' (GK excluded)' if st.exclude_gk else ''}.</p>
{f'<section class="card warn"><h2>Data quality</h2><ul>{warn}</ul></section>' if warn else ''}
{summ}
<section class="card">{fig_html}</section>
<section class="card"><h2>Player summary (on-pitch time)</h2>{_table(analysis.summary)}</section>
{''.join(windows)}
<p class="foot">AI output is a starting point for the practitioner's own review, not a conclusion.
Numbers are computed from the GPS file; the AI only adds context from a few still frames.</p>
</body></html>"""
