"""PDF exports in SSM colours: a match report and a player / comparison report.

Pure Python (reportlab + matplotlib), so it works on a laptop, in Codespaces and on
Streamlit Community Cloud with nothing else to install.
"""
from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4, landscape  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from . import players as pl  # noqa: E402

BG, CARD, LINE = "#0A0A0A", "#141414", "#2A2A2A"
GOLD, GOLD_HI, WHITE, GREY = "#C9A24A", "#D9A520", "#FFFFFF", "#A3A3A3"
SERIES = [GOLD, "#5B8DEF", "#E07A5F", "#81B29A", "#B388EB", "#F2CC8F"]
LOGO = Path(__file__).resolve().parent.parent / "assets" / "ssm-logo.png"
PAGE = landscape(A4)
CONTENT_W = PAGE[0] - 2 * 14 * mm

S = {
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=28, leading=33, textColor=WHITE),
    "kicker": ParagraphStyle("k", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=GOLD),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=GOLD, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=WHITE, spaceAfter=3),
    "body": ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14, textColor=WHITE),
    "grey": ParagraphStyle("g", fontName="Helvetica", fontSize=9, leading=12.5, textColor=GREY),
    "small": ParagraphStyle("s", fontName="Helvetica", fontSize=8, leading=10, textColor=GREY),
    "cell": ParagraphStyle("c", fontName="Helvetica", fontSize=8, leading=10, textColor=WHITE),
}


# ------------------------------------------------------------------ building blocks
def _p(text, style="body"):
    return Paragraph(escape(str(text)), S[style])


def _bullets(items, style="body"):
    return [Paragraph("&bull;&nbsp; " + escape(str(i)), S[style]) for i in items if i]


def _page(note: str):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(BG))
        canvas.rect(0, 0, PAGE[0], PAGE[1], stroke=0, fill=1)
        canvas.setStrokeColor(colors.HexColor(GOLD))
        canvas.setLineWidth(2)
        canvas.line(14 * mm, PAGE[1] - 9 * mm, 34 * mm, PAGE[1] - 9 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(GREY))
        canvas.drawString(14 * mm, 8 * mm, "Soccer Science Mentor  ·  GPS + footage match assistant")
        if note:
            canvas.drawCentredString(PAGE[0] / 2, 8 * mm, note)
        canvas.drawRightString(PAGE[0] - 14 * mm, 8 * mm, f"{doc.page}")
        canvas.restoreState()
    return draw


def _table(df: pd.DataFrame, col_widths=None, highlight_first=False):
    data = [[Paragraph(f"<b>{escape(str(c))}</b>", ParagraphStyle("hc", parent=S["cell"], textColor=GOLD))
             for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(escape("" if pd.isna(v) else str(v)), S["cell"]) for v in r])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1C1C1C")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor(CARD)),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if highlight_first:
        style.append(("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#221D10")))
    t.setStyle(TableStyle(style))
    return t


def _fig_to_image(fig, width, max_height=400):
    """Chart as an image `width` wide, shrunk if needed so it is never taller than max_height."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    from PIL import Image as PILImage
    pw, ph = PILImage.open(buf).size
    buf.seek(0)
    height = width * ph / pw
    if height > max_height:
        width, height = width * max_height / height, max_height
    return Image(buf, width=width, height=height)


def _style_ax(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#444")
    ax.tick_params(colors=GREY, labelsize=8)
    ax.yaxis.label.set_color(GREY)
    ax.xaxis.label.set_color(GREY)
    ax.grid(axis="y", color="#222", lw=0.6)
    ax.set_axisbelow(True)


def _frames_row(frames, width=CONTENT_W, max_n=4):
    frames = [f for f in frames if Path(f["path"]).exists()][:max_n]
    if not frames:
        return None
    gap = 6
    w = (width - gap * (len(frames) - 1)) / len(frames)
    cells = []
    for f in frames:
        img = Image(str(f["path"]), width=w, height=w * 9 / 16)
        cells.append([img, Paragraph(escape(f["clock"]), S["small"])])
    t = Table([[c for c in cells]], colWidths=[w + gap] * len(frames))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), gap)]))
    return t


def _is_real(ai: dict | None) -> bool:
    if not ai:
        return False
    text = str(ai.get("phase_of_play", "")) + str(ai.get("headline", ""))
    return "dry run" not in text.lower() and text.strip() not in ("", "error")


def _cover(title, subtitle, lines, note):
    out = []
    if LOGO.exists():
        out.append(Image(str(LOGO), width=52 * mm, height=52 * mm * 796 / 920, hAlign="LEFT"))
        out.append(Spacer(1, 10 * mm))
    out += [_p("MATCH ASSISTANT", "kicker"), Spacer(1, 3 * mm), _p(title, "h1"), Spacer(1, 3 * mm),
            _p(subtitle, "grey"), Spacer(1, 8 * mm)]
    out += [_p(l, "grey") for l in lines]
    if note:
        out += [Spacer(1, 4 * mm), _p(note, "kicker")]
    return out


# ------------------------------------------------------------------ charts
def team_timeline_chart(an, width=CONTENT_W):
    t = pl.team_timeline(an).dropna(subset=["team_mpm"])
    fig, ax = plt.subplots(figsize=(11, 3.4))
    _style_ax(ax)
    for half, c in ((1, GOLD), (2, GOLD_HI)):
        h = t[t["half"] == half]
        ax.plot(h["minute"], h["team_mpm"], color=c, lw=1.8)
    W = an.settings.window_s / 60
    for p in an.peaks:
        x0 = p["start_sec"] / 60 + (p["half"] - 1) * 45
        ax.axvspan(x0, x0 + W, color=GOLD, alpha=0.18, lw=0)
        ax.text(x0 + W / 2, ax.get_ylim()[1], f"#{p['rank']}", color=WHITE, ha="center", va="bottom", fontsize=8)
    avg = an.peaks[0]["match_avg_mpm"] if an.peaks else None
    if avg:
        ax.axhline(avg, color=GREY, ls=":", lw=1)
        ax.text(t["minute"].max(), avg, " match avg", color=GREY, fontsize=7.5, va="center")
    ax.set_xlabel("Match minute")
    ax.set_ylabel(f"m/min (rolling {int(W)}-min)")
    return _fig_to_image(fig, width)


def players_timeline_chart(an, players, width=CONTENT_W):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    _style_ax(ax)
    team = pl.team_timeline(an)
    for half in (1, 2):
        h = team[team["half"] == half]
        ax.plot(h["minute"], h["team_mpm"], color="#555", lw=1, label="Team (outfield)" if half == 1 else None)
    for i, p in enumerate(players):
        tl = pl.player_timeline(an, p)
        for half in (1, 2):
            h = tl[tl["half"] == half]
            ax.plot(h["minute"], h["m_per_min"], color=SERIES[i % len(SERIES)], lw=1.5, label=p if half == 1 else None)
    ax.set_xlabel("Match minute")
    ax.set_ylabel(f"m/min (rolling {an.settings.window_s // 60}-min)")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(5, len(players) + 1), frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(WHITE)
    return _fig_to_image(fig, width)


def comparison_chart(cmp: pd.DataFrame, width=CONTENT_W):
    metrics = pl.PER90
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.4))
    for ax, (col, label, unit) in zip(axes.flat, metrics):
        _style_ax(ax)
        vals = cmp[col].to_numpy(dtype=float)
        bars = ax.bar(range(len(vals)), vals, color=[SERIES[i % len(SERIES)] for i in range(len(vals))], width=0.7)
        for i, short in enumerate(cmp["short_minutes"]):
            if short:
                bars[i].set_alpha(0.45)
        ax.set_title(f"{label} ({unit})", color=WHITE, fontsize=8.5)
        ax.set_xticks([])
        top = np.nanmax(vals) if len(vals) else 1
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.02, f"{v:g}", ha="center", va="bottom", color=GREY, fontsize=6.5)
        ax.set_ylim(0, top * 1.18 if top > 0 else 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i % len(SERIES)]) for i in range(len(cmp))]
    leg = fig.legend(handles, list(cmp["player"]), loc="lower center", ncol=len(cmp), frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(WHITE)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _fig_to_image(fig, width)


def context_chart(prof: pd.DataFrame, width=CONTENT_W):
    piv = prof.pivot_table(index="player", columns="category", values="distance_p90", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 0.26 * len(piv) + 1.3))
    _style_ax(ax)
    ax.grid(axis="x", color="#222", lw=0.6)
    ax.grid(axis="y", visible=False)
    left = np.zeros(len(piv))
    palette = [GOLD, GOLD_HI, "#8C7A4B", "#E8D9A8", "#6E5A2A", "#B08D3C", "#F2E6C2",
               "#A3A3A3", "#6B6B6B", "#D4D4D4", "#4A4A4A", "#8A8A8A"]
    for i, c in enumerate(piv.columns):
        ax.barh(piv.index, piv[c], left=left, color=palette[i % len(palette)], label=c, height=0.65)
        left += piv[c].to_numpy()
    ax.invert_yaxis()
    ax.set_xlabel("High-intensity distance per 90 (m)")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=7.5)
    for t in leg.get_texts():
        t.set_color(WHITE)
    return _fig_to_image(fig, width)


def context_grid(efforts, labels, summary, accels=None, decels=None, width=CONTENT_W):
    """2 x 2 small multiples: HSR distance, sprint distance, accels and decels per 90 by tactical purpose."""
    from . import contextual as cx
    measures = ["hsr_distance", "sprint_distance", "accels", "decels"]
    profs = {m: cx.measure_profile(m, efforts, labels, summary, accels, decels) for m in measures}
    players = sorted(set().union(*[set(p["player"]) for p in profs.values()]), reverse=True)  # first at top
    cats = [c["name"] for c in cx.load_taxonomy()["categories"] if c["phase"] in ("In possession", "Out of possession", "Other")]
    palette = [GOLD, GOLD_HI, "#8C7A4B", "#E8D9A8", "#6E5A2A", "#B08D3C", "#F2E6C2",
               "#A3A3A3", "#6B6B6B", "#D4D4D4", "#4A4A4A", "#8A8A8A"]
    colour = {c: palette[i % len(palette)] for i, c in enumerate(cats)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 0.22 * len(players) * 2 + 2.4), sharey=True)
    for ax, m in zip(axes.flat, measures):
        _style_ax(ax)
        ax.grid(axis="x", color="#222", lw=0.6)
        ax.grid(axis="y", visible=False)
        piv = profs[m].pivot_table(index="player", columns="category", values="value_p90", aggfunc="sum",
                                   fill_value=0).reindex(players, fill_value=0)
        left = np.zeros(len(players))
        for c in [c for c in cats if c in piv.columns]:
            ax.barh(players, piv[c], left=left, color=colour[c], height=0.65)
            left += piv[c].to_numpy()
        ax.set_title(cx.MEASURES[m] + " per 90", color=WHITE, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour[c]) for c in cats]
    leg = fig.legend(handles, cats, loc="lower center", ncol=6, frameon=False, fontsize=7)
    for t in leg.get_texts():
        t.set_color(WHITE)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _fig_to_image(fig, width)


# ------------------------------------------------------------------ match report
def build_match_pdf(an, frames_by_peak=None, ai_by_peak=None, summary_ai=None,
                    efforts=None, labels=None, title="Match report", subtitle="", note="",
                    accels=None, decels=None) -> bytes:
    frames_by_peak, ai_by_peak = frames_by_peak or {}, ai_by_peak or {}
    st = an.settings
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=PAGE, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title=title, author="Soccer Science Mentor")
    el = _cover(title, subtitle or f"{an.times.h1_kickoff:%d %B %Y}",
                [f"High-speed running ≥ {st.hsr} m/s · sprint ≥ {st.sprint} m/s · accel/decel ≥ {st.accel} m/s²",
                 f"Peak spells: rolling {st.window_s // 60}-min team intensity, outfield players"
                 + (", goalkeepers excluded" if st.exclude_gk else "")], note)

    el += [PageBreak(), _p("Match overview", "h2")]
    if _is_real(summary_ai):
        el += [_p(summary_ai.get("headline", ""), "h3")] + _bullets(summary_ai.get("key_patterns"))
        el += [Spacer(1, 3 * mm), _p("Next steps", "h3")] + _bullets(summary_ai.get("next_steps"))
        el.append(Spacer(1, 4 * mm))
    if an.warnings:
        el += [_p("Data quality", "h3")] + _bullets(an.warnings, "grey") + [Spacer(1, 4 * mm)]
    el += [_p("Team intensity across the match", "h3"), team_timeline_chart(an),
           _p("Shaded: the peak spells analysed in this report. Dotted: match average.", "small")]
    from . import context as cxm
    ctx = getattr(an, "context", None)
    aft = cxm.peak_aftermath(an, 300, efforts, labels)
    if len(aft):
        cols_a = {"spell": "Peak spell", "spell_m_per_min": "Spell m/min", "next_window": "Next 5 min",
                  "next_m_per_min": "Next m/min", "vs_spell_pct": "vs spell %", "vs_match_avg_pct": "vs match avg %"}
        if "coded_actions_after" in aft:
            cols_a["coded_actions_after"] = "Coded runs after"
        el += [PageBreak(), _p("After the peaks", "h2"),
               _p("Team intensity in the 5 minutes after each peak spell. High-intensity running typically dips "
                  "after intense passages (Ju et al., 2022); the context and footage show why.", "grey"),
               Spacer(1, 2 * mm), _table(aft[list(cols_a)].rename(columns=cols_a))]
    if ctx is not None and (ctx.has_possession or ctx.has_formations or ctx.has_score):
        el += [PageBreak(), _p("The match in context", "h2")]
        info = ctx.info or {}
        meta = " · ".join(x for x in [info.get("opponent"), info.get("venue"),
                                       f"opposition: {info['level']}" if info.get("level") not in (None, "", "Unknown") else ""] if x)
        if meta:
            el.append(_p(meta, "grey"))
        if ctx.sources:
            el.append(_p("Context from: " + ", ".join(ctx.sources), "small"))
        keep = ["share_of_time_pct", "m_per_min", "hsr_m_per_min", "sprint_m_per_min", "accels_per_10min"]
        heads = {"share_of_time_pct": "% of time", "m_per_min": "m/min", "hsr_m_per_min": "HSR m/min",
                 "sprint_m_per_min": "Sprint m/min", "accels_per_10min": "Accels /10 min"}
        for by, title, ok in (("possession", "By possession", ctx.has_possession), ("phase", "By phase of play", ctx.has_phases),
                              ("our_formation", "By our formation", ctx.has_formations),
                              ("game_state", "By game state", ctx.has_score)):
            if not ok:
                continue
            sp = cxm.context_split(an, ctx, by, "team")
            if len(sp):
                t = sp[[by] + keep].rename(columns={by: title.replace("By ", "").capitalize(), **heads})
                el += [Spacer(1, 3 * mm), KeepTogether([_p(title + " (team, outfield)", "h3"), _table(t)])]
        b = cxm.ball_in_play(an, ctx)
        if b:
            h = b["halves"]
            el += [Spacer(1, 3 * mm), _p(f"Ball in play: {h[1]['ball_in_play_min']} min in the 1st half "
                                         f"({h[1]['ball_in_play_pct']}%), {h[2]['ball_in_play_min']} min in the 2nd "
                                         f"({h[2]['ball_in_play_pct']}%).", "grey")]
        el.append(_p("Rates are per minute spent in each context, so a phase the team was rarely in isn't under-counted.",
                     "small"))

    el += [PageBreak(), _p("Player summary (on-pitch time)", "h2")]
    cols = {"player": "Player", "position": "Pos", "minutes": "Min", "distance_m": "Distance (m)",
            "m_per_min": "m/min", "hsr_m": "HSR (m)", "sprint_m": "Sprint (m)", "sprints": "Sprints",
            "accels": "Acc", "decels": "Dec", "max_speed_ms": "Max (m/s)", "mip_3min": "Peak 3-min"}
    el.append(_table(an.summary[list(cols)].rename(columns=cols)))

    for p in an.peaks:
        block = [_p(f"Peak spell  {p['clock_start']} – {p['clock_end']}", "h2"),
                 _p(f"Intensity rank #{p['rank']}  ·  team {p['team_mpm']} m/min "
                    f"({p['vs_match_avg_pct']:+.0f}% vs match average)  ·  team HSR {p['team_hsr_m']} m  ·  "
                    f"{p['team_sprints']} sprint efforts", "grey"), Spacer(1, 3 * mm)]
        if ctx is not None:
            line = cxm.describe_spell_context(cxm.spell_context(ctx, p["half"], p["start_sec"], p["end_sec"]))
            if line:
                block += [_p("Context: " + line, "grey"), Spacer(1, 2 * mm)]
        fr = _frames_row(frames_by_peak.get(p["rank"], []))
        if fr:
            block += [fr, Spacer(1, 2 * mm)]
        if p["events"]:
            block += [_p("Analyst tags", "h3")] + _bullets([f"{e['clock']}  {e['label']}" for e in p["events"]], "grey")
        ai = ai_by_peak.get(p["rank"])
        if _is_real(ai):
            block += [Spacer(1, 2 * mm), _p(f"{ai.get('phase_of_play', '')}  ·  confidence {ai.get('confidence', '-')}", "h3"),
                      _p(ai.get("what_the_frames_show", "")), Spacer(1, 1.5 * mm), _p(ai.get("link_to_numbers", ""), "grey")]
            for key, lab in (("questions_for_review", "Check on the full video"),
                             ("training_considerations", "Training considerations")):
                if ai.get(key):
                    block += [_p(lab, "h3")] + _bullets(ai[key], "grey")
        el += [PageBreak()] + block
        if len(p["players"]):
            top = p["players"].head(6)[["player", "m_per_min", "hsr_m", "sprint_m", "sprints", "accels", "decels"]]
            el += [Spacer(1, 3 * mm), _p("Top players in this spell", "h3"),
                   _table(top.rename(columns={"player": "Player", "m_per_min": "m/min", "hsr_m": "HSR (m)",
                                              "sprint_m": "Sprint (m)", "sprints": "Sprints", "accels": "Acc",
                                              "decels": "Dec"}))]

    if efforts is not None and labels is not None and len(labels):
        from . import contextual as cx
        prof = cx.profile(efforts, labels, an.summary)
        if len(prof):
            el += [PageBreak(), KeepTogether([
                _p("Contextualised high-intensity running", "h2"),
                _p(f"{len(labels)} of {len(efforts)} efforts coded"
                   + ("; profiles are incomplete" if len(labels) < len(efforts) else "") + ".", "grey"),
                Spacer(1, 2 * mm), context_grid(efforts, labels, an.summary, accels, decels, width=CONTENT_W * 0.92),
                _p("Sprint distance comes from the coded runs. Accelerations and decelerations take their own label, "
                   "or the label of the run they belong to; the categories were defined for high-intensity running, "
                   "so treat those two as exploratory. Categories adapted from Ju et al. (2023), CC BY-SA 4.0.", "small")])]
    el += [Spacer(1, 6 * mm),
           _p("Numbers are calculated from the GPS file. AI text, where shown, is context for the practitioner's "
              "own review, not a conclusion. Differences between players reflect role, tactics and minutes, "
              "not fitness alone.", "small")]
    doc.build(el, onFirstPage=_page(note), onLaterPages=_page(note))
    return buf.getvalue()


# ------------------------------------------------------------------ player report
def build_players_pdf(an, players: list[str], frames_by_player=None, title=None, subtitle="", note="") -> bytes:
    frames_by_player = frames_by_player or {}
    title = title or ("Player report" if len(players) == 1 else "Player comparison")
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=PAGE, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title=title, author="Soccer Science Mentor")
    el = _cover(title, subtitle or f"{', '.join(players)}  ·  {an.times.h1_kickoff:%d %B %Y}",
                ["Per-90 numbers put starters and substitutes on the same scale.",
                 f"Fewer than {pl.SHORT_MINUTES} minutes: per-90 numbers are unreliable and shown faded."], note)

    cmp = pl.comparison(an, players)
    if len(players) > 1:
        el += [PageBreak(), _p("Side by side (per 90 minutes)", "h2"), comparison_chart(cmp)]
        tbl = cmp[["player", "position", "minutes"] + [c for c, _, _ in pl.PER90]].copy()
        tbl.columns = ["Player", "Pos", "Min"] + [f"{lab} ({u})" for _, lab, u in pl.PER90]
        el += [PageBreak(), _p("The numbers", "h2"), _table(tbl), Spacer(1, 4 * mm),
               _p("Intensity across the match", "h3"), players_timeline_chart(an, players)]

    for p in players:
        row = cmp[cmp["player"] == p].iloc[0]
        avg, peers = pl.peer_average(an, p)
        el += [PageBreak(), _p(f"{p}  ·  {row['position'] or 'position unknown'}"
                               + (f"  ·  {row['role']}" if row.get("role") else "") + f"  ·  {row['minutes']:.0f} min", "h2")]
        if row["short_minutes"]:
            el.append(_p(f"Under {pl.SHORT_MINUTES} minutes on the pitch: treat per-90 numbers with care.", "kicker"))
        if row["data_flag"]:
            el.append(_p(f"Data quality: {row['data_flag']}. Numbers may be under-reported.", "kicker"))
        lines = []
        for col, lab, unit in pl.PER90:
            v = row[col]
            if avg is not None and avg[col]:
                diff = 100 * (v / avg[col] - 1)
                lines.append([f"{lab} ({unit})", f"{v:g}", f"{avg[col]:g}", f"{diff:+.0f}%"])
            else:
                lines.append([f"{lab} ({unit})", f"{v:g}", "-", "-"])
        t = pd.DataFrame(lines, columns=["Metric", p, f"{(peers or 'peers').capitalize()} (avg)", "Difference"])
        left = [_table(t, col_widths=[95, 60, 90, 60])]
        if avg is None:
            left.append(_p("No other player in this role or position with enough minutes to compare against.", "small"))
        right = [players_timeline_chart(an, [p], width=CONTENT_W - 330)]
        el.append(Table([[left, right]], colWidths=[320, CONTENT_W - 320],
                        style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        spells = pl.player_peaks(an, p)
        if spells:
            el += [PageBreak(), _p(f"{p}: most intense spells", "h2"),
                   _p(f"Their top {len(spells)} rolling {an.settings.window_s // 60}-min spells, "
                      "compared with their own match average.", "grey"), Spacer(1, 3 * mm)]
            for sp in spells:
                line = _p(f"{sp['clock_start']} – {sp['clock_end']}  ·  {sp['team_mpm']} m/min "
                          f"({sp['vs_match_avg_pct']:+.0f}% vs their match average)", "grey")
                fr = _frames_row(frames_by_player.get((p, sp["half"], sp["start_sec"]), []), max_n=4)
                el.append(KeepTogether([line, Spacer(1, 1.5 * mm)] + ([fr] if fr else []) + [Spacer(1, 2 * mm)]))
    el += [Spacer(1, 6 * mm),
           _p("Differences between players reflect role, tactical instructions, game state and minutes as much as "
              "physical capacity. Don't judge a player's fitness from these numbers alone.", "small")]
    doc.build(el, onFirstPage=_page(note), onLaterPages=_page(note))
    return buf.getvalue()
