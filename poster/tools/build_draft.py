#!/usr/bin/env python3
"""Build the FIRST DRAFT of the Capstone poster (48 x 36 in, landscape) as poster/poster.pptx.

Once poster.pptx exists it is the source of truth: the user edits it in PowerPoint, and Claude edits it in place
with python-pptx, finding shapes by name (see ../README.md). Rerunning this script would throw those edits away, so
it refuses to overwrite poster.pptx unless --force is given (use --out to build a copy elsewhere).

Run from anywhere:  python3 poster/tools/build_draft.py [--force] [--out PATH]

Numbers and their sources are listed in ../README.md (thesis Conclusion.tex, results READMEs, the Demo 2 deck build).
"""
import argparse
import csv
import math
import re
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.chart import XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

POSTER = Path(__file__).resolve().parent.parent
CAP = POSTER.parent
ASSETS = POSTER / "assets"

# RIT deck palette (docs/602/_build/build_demo2.py)
ORANGE = RGBColor(0xF7, 0x69, 0x04)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x59, 0x59, 0x59)
CARD = RGBColor(0xF2, 0xF2, 0xF2)
GREY_BAR = RGBColor(0xA6, 0xA6, 0xA6)
LIGHT_GREY = RGBColor(0xD9, 0xD9, 0xD9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

# Type scale (pt). UC Davis guide: title 60-80+, headings 44, body 36 (never below 16).
TITLE, SUBTITLE, AUTHORS = 84, 40, 30
KICKER, HEAD, BODY, CAPTION, SMALL = 26, 42, 30, 24, 22
STAT, STAT_LABEL, CHART = 80, 24, 26

# Page geometry (in)
W_IN, H_IN = 48, 36
MARGIN, GUTTER = 1.0, 0.8
N_COLS = 4
COL_W = (W_IN - 2 * MARGIN - (N_COLS - 1) * GUTTER) / N_COLS
COL_X = [MARGIN + i * (COL_W + GUTTER) for i in range(N_COLS)]
HEADER_H = 6.2
BODY_TOP = HEADER_H + 0.8
SEC_GAP = 0.6


# ----------------------------------------------------------------------------------------------------- text helpers
def runs_of(t):
    """'plain **bold** plain' -> [(text, bold)]."""
    out = []
    for i, part in enumerate(re.split(r"\*\*", t)):
        if part:
            out.append((part, i % 2 == 1))
    return out


def norm(p):
    return {"text": p} if isinstance(p, str) else dict(p)


def est_height(paras, w, size, line=1.08, after=None):
    """Rough text height (in) for Arial: ~0.52 em per character."""
    h = 0.0
    for p in map(norm, paras):
        s = p.get("size", size)
        width = w - (0.45 if p.get("bullet") else 0)
        cpl = max(1, int(width * 72 / (s * 0.52)))
        n = sum(max(1, math.ceil(len(seg.replace("**", "")) / cpl)) for seg in p["text"].split("\n"))
        a = p.get("after", after if after is not None else s * 0.45)
        h += n * s * 1.16 * line / 72 + a / 72
    return h


def add_text(shapes, name, x, y, w, h, paras, size=BODY, color=DARK, bold=False, italic=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line=1.08, after=None):
    tb = shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    for i, p in enumerate(map(norm, paras)):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        s = p.get("size", size)
        para.alignment = p.get("align", align)
        para.line_spacing = line
        para.space_after = Pt(p.get("after", after if after is not None else s * 0.45))
        if p.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.45))))
            pPr.set("indent", str(int(-Inches(0.45))))
            bu_clr = pPr.makeelement(qn("a:buClr"), {})
            clr = bu_clr.makeelement(qn("a:srgbClr"), {"val": str(p.get("bullet_color", ORANGE))})
            bu_clr.append(clr)
            pPr.append(bu_clr)
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        for t, b in runs_of(p["text"]):
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(s)
            f.bold = b or p.get("bold", bold)
            f.italic = p.get("italic", italic)
            f.color.rgb = p.get("color", color)
    return tb


def flow_text(col, shapes, name, paras, size=BODY, gap_after=0.25, **kw):
    """Place a text box at the column cursor, sized by estimate, and move the cursor below it."""
    h = est_height(paras, COL_W, size, after=kw.get("after"))
    add_text(shapes, name, col.x, col.y, COL_W, h, paras, size=size, **kw)
    col.y += h + gap_after
    return h


def rect(shapes, name, x, y, w, h, fill, rounded=True, adj=0.04, line=None):
    shp = shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                           Inches(x), Inches(y), Inches(w), Inches(h))
    shp.name = name
    if rounded:
        shp.adjustments[0] = adj
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
    shp.shadow.inherit = False
    return shp


def circle_num(shapes, name, x, y, d, n, size):
    c = shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.name = name
    c.fill.solid()
    c.fill.fore_color.rgb = ORANGE
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), True, WHITE


class Col:
    def __init__(self, i):
        self.x = COL_X[i]
        self.y = BODY_TOP
        self.sections = []

    def spread(self, bottom, max_step=1.2):
        """Push sections apart so the column ends nearer the bottom margin (heights are estimates)."""
        n = len(self.sections)
        left = bottom - self.y
        if n < 2 or left <= 0:
            return
        step = min(left / (n - 1), max_step)
        for k, g in enumerate(self.sections):
            # move the children, not the group frame, so each shape's own y stays its position on the page
            for child in g.shapes:
                child.top = child.top + Inches(step * k)
            g.shapes._recalculate_extents()
        self.y += step * (n - 1)


def section(slide, name, col=None):
    g = slide.shapes.add_group_shape()
    g.name = name
    if col is not None:
        col.sections.append(g)
    return g.shapes


def heading(col, shapes, prefix, title, kicker=None):
    if kicker:
        flow_text(col, shapes, f"{prefix}.Kicker", [{"text": kicker.upper(), "after": 0}], size=KICKER,
                  color=ORANGE, bold=True, gap_after=0.08)
    flow_text(col, shapes, f"{prefix}.Heading", [{"text": title, "after": 0}], size=HEAD, bold=True,
              line=1.0, gap_after=0.3)


def stat_row(col, shapes, prefix, stats, label_lines=4):
    n = len(stats)
    gap = 0.35
    w = (COL_W - gap * (n - 1)) / n
    vh = STAT * 1.15 / 72
    lh = label_lines * STAT_LABEL * 1.2 / 72
    for i, (val, label) in enumerate(stats):
        x = col.x + i * (w + gap)
        add_text(shapes, f"{prefix}.Stat{i + 1}.Value", x, col.y, w, vh, [{"text": val, "after": 0}], size=STAT,
                 bold=True, color=ORANGE, line=1.0)
        add_text(shapes, f"{prefix}.Stat{i + 1}.Label", x, col.y + vh + 0.05, w, lh, [{"text": label, "after": 0}],
                 size=STAT_LABEL, color=MUTED, line=1.05)
    col.y += vh + 0.05 + lh + 0.3


# ---------------------------------------------------------------------------------------------------- chart helpers
def style_axis(ax, size=CHART, color=DARK):
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.name = FONT
    ax.tick_labels.font.color.rgb = color


def axis_title(ax, t):
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    r = ax.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(CHART), False, FONT, MUTED


def chart_base(gf, name):
    gf.name = name
    ch = gf.chart
    ch.font.size = Pt(CHART)
    ch.font.name = FONT
    ch.has_title = False
    return ch


def bar_chart(shapes, name, x, y, w, h, cats, vals, colors, max_v):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("% less tardiness", vals)
    ch = chart_base(shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd),
                    name)
    ch.has_legend = False
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = '0.0"%"'
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold, dl.font.name, dl.font.color.rgb = Pt(CHART + 4), True, FONT, DARK
    ser = plot.series[0]
    ser.invert_if_negative = False
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    ca = ch.category_axis
    ca.reverse_order = True
    style_axis(ca)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ca.format.line.color.rgb = GREY_BAR
    ca.has_major_gridlines = False
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale, va.maximum_scale = 0, max_v
    return ch


def line_chart(shapes, name, x, y, w, h, cats, series, x_title, labels=()):
    cd = CategoryChartData()
    cd.categories = cats
    for sname, vals, _ in series:
        cd.add_series(sname, vals)
    ch = chart_base(shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd),
                    name)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size, ch.legend.font.name, ch.legend.font.color.rgb = Pt(CHART), FONT, DARK
    plot = ch.plots[0]
    for ser, (_, _, color) in zip(plot.series, series):
        ser.smooth = False
        ser.format.line.color.rgb = color
        ser.format.line.width = Pt(5)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 14
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = color
    for si, pi, t, pos in labels:
        d = plot.series[si].points[pi].data_label
        d.position = pos
        d.text_frame.text = t
        r = d.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(CHART + 2), True, FONT, series[si][2]
    ca = ch.category_axis
    style_axis(ca)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ca.format.line.color.rgb = GREY_BAR
    ca.has_major_gridlines = False
    axis_title(ca, x_title)
    va = ch.value_axis
    style_axis(va)
    va.tick_labels.number_format = '0"%"'
    va.tick_labels.number_format_is_linked = False
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 20
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LIGHT_GREY
    va.format.line.fill.background()
    return ch


def scatter_chart(shapes, name, x, y, w, h, groups, guide, x_title, y_title, x_rng, y_rng):
    """groups: (name, [(x, y)], color, marker size, marker style); guide: (name, [(x, y), (x, y)], color), drawn as
    a dashed line."""
    cd = XyChartData()
    for gname, pts, _, _, _ in groups:
        s = cd.add_series(gname)
        for px, py in pts:
            s.add_data_point(px, py)
    gs = cd.add_series(guide[0])
    for px, py in guide[1]:
        gs.add_data_point(px, py)
    ch = chart_base(shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), cd), name)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size, ch.legend.font.name, ch.legend.font.color.rgb = Pt(CHART), FONT, DARK
    plot = ch.plots[0]
    for ser, (_, _, color, msize, mstyle) in zip(plot.series, groups):
        ser.format.line.fill.background()
        ser.marker.size = msize
        ser.marker.style = XL_MARKER_STYLE.CIRCLE if mstyle == "ring" else mstyle
        if mstyle == "ring":  # hollow, so it shows even where other points are drawn over it
            ser.marker.format.fill.background()
            ser.marker.format.line.color.rgb = color
            ser.marker.format.line.width = Pt(4)
            continue
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = WHITE
    g = plot.series[len(groups)]
    g.marker.style = XL_MARKER_STYLE.NONE
    g.format.line.color.rgb = guide[2]
    g.format.line.width = Pt(4)
    g.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    xa, ya = ch.category_axis, ch.value_axis
    for ax, (lo, hi, major), t in ((xa, x_rng, x_title), (ya, y_rng, y_title)):
        style_axis(ax)
        ax.minimum_scale, ax.maximum_scale, ax.major_unit = lo, hi, major
        ax.tick_labels.number_format = '0"%"'
        ax.tick_labels.number_format_is_linked = False
        ax.tick_label_position = XL_TICK_LABEL_POSITION.LOW
        ax.format.line.color.rgb = GREY_BAR
        ax.has_major_gridlines = True
        ax.major_gridlines.format.line.color.rgb = LIGHT_GREY
        axis_title(ax, t)
    return ch


def transfer_points():
    """Final policy family (T15, twin) on every changed floor: x = room for switching, y = edge over MDD-PTECT, both
    as % less tardiness (positive = better). B2 duplicates ('base') dropped, as in rq3-transfer-map/analyze.py."""
    rows = list(csv.DictReader(open(CAP / "results/rq3-transfer-map/transfer_map.csv")))
    fam = [r for r in rows if r["policy"] == "T15 family" and r["sim"] == "twin" and r["condition"] != "base"]
    b2 = [(-float(r["room"]), -float(r["edge"])) for r in fam if r["condition"] == "m15"]
    other = [(-float(r["room"]), -float(r["edge"])) for r in fam if r["condition"] != "m15"]
    return b2, other


# ----------------------------------------------------------------------------------------------------------- poster
def build(out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
    prs.core_properties.title = "DRL-Based Dynamic Flexible Job Shop Scheduling in Spatially Constrained Environments"
    prs.core_properties.author = "Michael Eaton"
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Header --------------------------------------------------------------------------------------------------------
    hs = section(slide, "Header")
    rect(hs, "Header.Band", 0, 0, W_IN, HEADER_H, ORANGE, rounded=False)
    logo_w = 10.6
    logo = hs.add_picture(str(ASSETS / "rit_wordmark_white.png"), Inches(W_IN - MARGIN - logo_w), Inches(1.0),
                          width=Inches(logo_w))
    logo.name = "Header.Logo"
    text_w = W_IN - 2 * MARGIN - logo_w - 1.2
    add_text(hs, "Header.Title", MARGIN, 0.75, text_w, 2.75,
             [{"text": "DRL-Based Dynamic Flexible Job Shop Scheduling in Spatially Constrained Environments",
               "after": 0}], size=TITLE, bold=True, color=WHITE, line=0.95, anchor=MSO_ANCHOR.TOP)
    add_text(hs, "Header.Takeaway", MARGIN, 3.65, W_IN - 2 * MARGIN, 0.8,
             [{"text": "On a floor where AGVs physically carry the jobs, a better dispatching rule beats learning to "
                       "switch between rules.", "after": 0}], size=SUBTITLE, color=WHITE, italic=True)
    add_text(hs, "Header.Authors", MARGIN, 4.75, W_IN - 2 * MARGIN, 0.7,
             [{"text": "**Michael Eaton**, MS Data Science   ·   Advisor: **Dr. Michael Kuhl**, Industrial and "
                       "Systems Engineering   ·   Rochester Institute of Technology", "after": 0}],
             size=AUTHORS, color=WHITE)

    cols = [Col(i) for i in range(N_COLS)]

    # Column 1: problem, platform, questions -------------------------------------------------------------------------
    c = cols[0]
    s = section(slide, "Problem", c)
    heading(c, s, "Problem", "Why physical transport matters")
    flow_text(c, s, "Problem.Body", [
        "Dynamic flexible job shop scheduling assigns arriving jobs to machines as the floor changes. Deep "
        "reinforcement learning (DRL) can learn dispatching policies for it, but most training environments treat "
        "transport as a fixed travel time. On a real floor, automated guided vehicles (AGVs) share aisles and block "
        "each other. This project builds a floor where they do, and measures what that changes."],
        gap_after=SEC_GAP)

    s = section(slide, "Platform", c)
    heading(c, s, "Platform", "Two simulators, one floor")
    pic = s.add_picture(str(ASSETS / "unity_floor.png"), Inches(c.x), Inches(c.y), width=Inches(COL_W))
    pic.name = "Platform.Image"
    c.y += pic.height / 914400 + 0.12
    flow_text(c, s, "Platform.Caption", [{"text": "The Unity floor: AGVs carry every job along a zone-reserved aisle "
                                                  "network between the machines.", "after": 0}],
              size=CAPTION, color=MUTED, italic=True, gap_after=0.35)
    flow_text(c, s, "Platform.Body", [
        {"text": "**Unity floor:** AGVs physically carry each job, so congestion comes from vehicle motion.",
         "bullet": True},
        {"text": "**Event-based twin:** same jobs, same Python rules, much faster, but its AGVs never block each "
                 "other.", "bullet": True},
        {"text": "**Train and plan in the twin, check in Unity.**", "bullet": True},
        {"text": "**Action:** every 15 min, pick a rule pair (a job rule and a machine rule). **Score:** mean "
                 "tardiness over a 6 h shift on **B2**, a 15-machine benchmark.", "bullet": True, "after": 0}],
        gap_after=SEC_GAP)

    s = section(slide, "Questions", c)
    heading(c, s, "Questions", "Research questions")
    questions = [
        "Where can the fast twin stand in for the physical floor?",
        "Does the design of the machine rule matter more than switching rules?",
        "Can a learned policy beat the best fixed rule pair?",
        "Does the policy's edge carry over to new floors?",
        "How often should a planner on the twin re-plan?",
    ]
    d = 0.72
    for i, q in enumerate(questions, 1):
        h = max(d, est_height([q], COL_W - d - 0.35, BODY, after=0))
        circle_num(s, f"Questions.Num{i}", c.x, c.y + 0.02, d, i, 28)
        add_text(s, f"Questions.Q{i}", c.x + d + 0.35, c.y + 0.02, COL_W - d - 0.35, h, [{"text": q, "after": 0}],
                 anchor=MSO_ANCHOR.TOP)
        c.y += h + 0.3

    # Column 2: RQ1, RQ2 ----------------------------------------------------------------------------------------------
    c = cols[1]
    s = section(slide, "RQ1", c)
    heading(c, s, "RQ1", "The twin is close where machines are the bottleneck", kicker="RQ1 · Twin vs physical floor")
    flow_text(c, s, "RQ1.Body", ["Both simulators ran the same jobs and rules with fleets of 2 to 25 AGVs."],
              gap_after=0.35)
    stat_row(c, s, "RQ1", [
        ("≈1%", "gap in mean flow time where machines are the bottleneck"),
        ("2–8%", "slower in Unity where transport binds (up to 22% in single runs)"),
        ("0", "collisions or deadlocks: up to 25 AGVs on 15 machines, 84 on 105"),
    ])
    flow_text(c, s, "RQ1.Note", ["On B2 the two simulators rank all six rule pairs the same way, so rankings learned "
                                 "in the twin hold in Unity."], gap_after=SEC_GAP)

    s = section(slide, "RQ2", c)
    heading(c, s, "RQ2", "A better machine rule beats switching between rules", kicker="RQ2 · Rule design")
    flow_text(c, s, "RQ2.Body", [
        "Adding a convex processing-time penalty to the earliest-completion-time machine rule gives **MDD-PTECT**. It "
        "has 10.3–23.0% less tardiness than the best earlier rule pair in all 12 conditions tested. Its one parameter "
        "α falls as machine speeds spread and as AGVs get scarce, and a law that sets α from those two properties "
        "recovers most of what switching could add."], gap_after=0.35)
    flow_text(c, s, "RQ2.ChartTitle", [{"text": "% less tardiness than the best earlier rule pair (B2)", "after": 0}],
              size=CAPTION + 2, bold=True, gap_after=0.1)
    ch_h = 5.0
    bar_chart(s, "RQ2.Chart", c.x, c.y, COL_W, ch_h,
              ["Earlier rules, switched with hindsight", "New machine rule, one fixed pair (MDD-PTECT)"],
              [10.8, 15.6], [GREY_BAR, ORANGE], 19)
    c.y += ch_h + 0.2
    flow_text(c, s, "RQ2.Note", [
        {"text": "Letting the learned policy also set an offset on the α law gives **16.4%** less tardiness than "
                 "MDD-PTECT on floors with very uneven machine speeds."},
        {"text": "A genetic-programming search over the machine rule adds another **4.6%** on B2, and the gain holds "
                 "in Unity.", "after": 0}], gap_after=SEC_GAP)

    # Column 3: RQ3, RQ4 ----------------------------------------------------------------------------------------------
    c = cols[2]
    s = section(slide, "RQ3", c)
    heading(c, s, "RQ3", "Learned switching ties the best rule; the rest is foresight",
            kicker="RQ3 · Learned rule selection")
    flow_text(c, s, "RQ3.Body", [
        "A PPO policy that picks a rule pair every 15 min is **2.1%** better than MDD-PTECT over 200 held-out shifts, "
        "a gain Unity cannot resolve on 40 seeds. Switching with hindsight would gain **9.4%**, but most of that "
        "needs the future arrivals: every controller that sees only the present stays within about 2%."],
        gap_after=0.35)
    flow_text(c, s, "RQ3.ChartTitle", [{"text": "% less tardiness than MDD-PTECT (B2)", "after": 0}],
              size=CAPTION + 2, bold=True, gap_after=0.1)
    ch_h = 5.6
    bar_chart(s, "RQ3.Chart", c.x, c.y, COL_W, ch_h,
              ["Switching, present state only (bound)", "Learned policy (PPO)", "Searched machine rule (GP)",
               "Switching with hindsight (oracle)"],
              [1.8, 2.1, 4.6, 9.4], [GREY_BAR, DARK, ORANGE, GREY_BAR], 11.5)
    c.y += ch_h + 0.1
    flow_text(c, s, "RQ3.Footnote", [{"text": "Bound and oracle on 40 test shifts; PPO and GP on 200.", "after": 0}],
              size=SMALL, color=MUTED, gap_after=SEC_GAP)

    s = section(slide, "RQ4", c)
    heading(c, s, "RQ4", "On a new floor, the edge tracks the room it leaves", kicker="RQ4 · Transfer")
    flow_text(c, s, "RQ4.Body", [
        "On 42 changed floors (size, load, due dates, fleet, layout, noise) the policy's edge follows the room "
        "switching has there (Spearman ρ = 0.78), not how far the floor is from training, and it captures a median "
        "**0.38** of that room. At 75 machines and more the room is gone and the policy falls behind."],
        gap_after=0.3)
    flow_text(c, s, "RQ4.ChartTitle", [{"text": "Policy's edge vs the room on each floor (% less tardiness)",
                                        "after": 0}], size=CAPTION + 2, bold=True, gap_after=0.1)
    b2, other = transfer_points()
    ch_h = 6.6
    sc = scatter_chart(s, "RQ4.Chart", c.x, c.y, COL_W, ch_h,
                  [("Changed floors", other, ORANGE, 15, XL_MARKER_STYLE.CIRCLE),
                   ("B2 (training floor)", b2, DARK, 30, "ring")],
                  ("0.38 × room", [(0, 0), (10, 3.8)], MUTED),
                  "room for switching (hindsight best pair)", "policy vs MDD-PTECT", (0, 10, 2), (-10, 6, 2))
    d = sc.plots[0].series[1].points[0].data_label
    d.position = XL_LABEL_POSITION.LEFT
    d.text_frame.text = "B2"
    r = d.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(CHART + 2), True, FONT, DARK
    c.y += ch_h + 0.1
    flow_text(c, s, "RQ4.Footnote", [{"text": "Twin, 40 test shifts per floor; final policy family (5 seeds). Dashed: "
                                              "the median share captured.", "after": 0}], size=SMALL, color=MUTED, gap_after=SEC_GAP)

    # Column 4: RQ5, takeaways, limits, references ----------------------------------------------------------------------
    c = cols[3]
    s = section(slide, "RQ5", c)
    heading(c, s, "RQ5", "Re-plan as often as compute allows", kicker="RQ5 · Planning on the twin")
    flow_text(c, s, "RQ5.Body", [
        "A planner that simulates each rule pair ahead on the twin beats MDD-PTECT by **7.8%** re-planning hourly and "
        "**11.2%** every 5 min on B2. A tuned interval does not carry across 35 conditions, and no fitted law beats "
        "a constant: re-plan about every 0.36 mean operation times (≈2 min on B2). With Unity as the plant it keeps "
        "about half its twin gain (5.7%)."], gap_after=0.35)
    flow_text(c, s, "RQ5.ChartTitle", [{"text": "% of the best gain kept, by re-plan interval (35 conditions)",
                                        "after": 0}], size=CAPTION + 2, bold=True, gap_after=0.1)
    ch_h = 6.0
    line_chart(s, "RQ5.Chart", c.x, c.y, COL_W, ch_h, ["1", "2", "3", "5", "7.5", "10", "15", "30", "60"],
               [("Median condition", [100.0, 93.9, 91.3, 85.0, 79.3, 72.7, 68.4, 53.0, 41.4], DARK),
                ("Worst condition", [92.0, 83.9, 80.9, 66.4, 64.2, 58.7, 46.3, 34.8, 25.1], ORANGE)],
               "minutes between re-plans",
               labels=[(1, 0, "92%", XL_LABEL_POSITION.BELOW), (1, 3, "66%", XL_LABEL_POSITION.BELOW),
                       (0, 3, "85%", XL_LABEL_POSITION.ABOVE)])
    c.y += ch_h + SEC_GAP

    s = section(slide, "Takeaways", c)
    paras = [
        {"text": "What matters on this floor", "size": HEAD - 4, "bold": True, "color": WHITE, "after": 14},
        {"text": "**Check a fast twin against physical transport.** It is within 1% where machines bind and off by "
                 "up to 22% where transport binds.", "bullet": True, "color": WHITE, "bullet_color": WHITE},
        {"text": "**Design the rule first.** A machine rule with one well-set parameter beats learned switching.",
         "bullet": True, "color": WHITE, "bullet_color": WHITE},
        {"text": "**The rest of the gain is foresight.** A planner that knows the arrivals gains 11%; a controller "
                 "that sees only the present, about 2%.", "bullet": True, "color": WHITE, "bullet_color": WHITE,
         "after": 0},
    ]
    pad = 0.45
    th = est_height(paras, COL_W - 2 * pad, BODY)
    rect(s, "Takeaways.Card", c.x, c.y, COL_W, th + 2 * pad, ORANGE, adj=0.04)
    add_text(s, "Takeaways.Text", c.x + pad, c.y + pad, COL_W - 2 * pad, th, paras)
    c.y += th + 2 * pad + SEC_GAP

    s = section(slide, "Limits", c)
    flow_text(c, s, "Limits.Text", [
        "**Limits.** Most results come from one 15-machine benchmark and floors derived from it; each run scores a "
        "6 h shift. The physical floor is itself a simulation, and no result uses data from a real plant."],
        size=SMALL + 2, color=MUTED, gap_after=0.4)

    s = section(slide, "References", c)
    flow_text(c, s, "References.Text", [
        {"text": "**References**", "after": 4},
        {"text": "Pinedo (2022). Scheduling: Theory, Algorithms, and Systems, 6th ed. Springer.", "after": 2},
        {"text": "Destouet et al. (2026). Systematic review and future directions in dynamic flexible job shop "
                 "scheduling. J. Intelligent Manufacturing 37.", "after": 2},
        {"text": "Zhang & Zhu (2025). A literature review of reinforcement learning methods applied to job-shop "
                 "scheduling problems. Computers & Operations Research.", "after": 10},
        {"text": "**Acknowledgments.** Advisor Dr. Michael Kuhl. Compute: RIT Research Computing.", "after": 2},
        {"text": "**Contact:** [EMAIL]   ·   **Code:** [REPO LINK OR QR CODE]", "after": 0},
    ], size=SMALL, color=MUTED)

    for col in cols:
        col.spread(H_IN - MARGIN - 0.3)
    prs.save(out)
    return cols


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=POSTER / "poster.pptx")
    ap.add_argument("--force", action="store_true", help="overwrite an existing poster.pptx (loses manual edits)")
    a = ap.parse_args()
    if a.out.exists() and not a.force:
        raise SystemExit(f"{a.out} exists and is the source of truth now; edit it in place, or pass --force / --out")
    cols = build(a.out)
    print(f"wrote {a.out}")
    for i, col in enumerate(cols, 1):
        print(f"column {i}: content ends at y = {col.y:.1f} in (page height {H_IN} in, keep below {H_IN - MARGIN})")
