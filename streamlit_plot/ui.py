# the shared look of the app: colours, sections, text helpers, the buttons and the chart style.
# the pages only say what to show, everything about how it looks is here
# colour rule, the same on every page: yellow = our strategy and the selected button, grey = the market (buy and hold,
# the market's figure), red = losses only. each part of a page has its own background
from contextlib import contextmanager

import numpy as np
import plotly.graph_objects as go
import streamlit as st

BG, INK, MUTED, ACCENT, LOSS, GREY = "#0a0a0a", "#f7f4ea", "#a3a094", "#ffd84a", "#ff7a6b", "#8f8c82"
SOFT = "rgba(255,216,74,.35)"    # another version of our strategy, behind the one picked
SOFT_LOSS = "rgba(255,122,107,.45)"
BANDS = ["#0a0a0a", "#0f2a22", "#1b1b1b", "#2b1418", "#101d2e"]   # the background of each part, in turn
CHART = None   # None = the chart takes its height from the screen (see .fit in the CSS), so a part fits on any screen
GRID, PANEL, FONT = "rgba(255,255,255,.10)", "#1b1b1b", "Archivo, sans-serif"

CSS = """<style>
.stApp, .stApp > header, [data-testid="stHeader"] { background: #0a0a0a; }
.stMainBlockContainer { padding: 60px 0 0 !important; max-width: none !important; }
[data-testid="stVerticalBlock"]:has(> div > [class*="st-key-sec"]) { gap: 0 !important; }
[data-testid="stMain"] { scroll-snap-type: y mandatory; scroll-padding-top: 60px; }
[class*="st-key-sec"] { padding: 3vh 4vw; min-height: calc(100vh - 60px); justify-content: center; scroll-snap-align: start; scroll-snap-stop: always; }
""" + "".join('[class*="st-key-sec%d_"] { background: %s; }\n' % (i, c) for i, c in enumerate(BANDS)) + """
[class*="st-key-secx_"] { background: #ffd84a; }
[class*="st-key-secx_"] .cf, [class*="st-key-secx_"] .cf * { color: #111 !important; }
.stApp [class*="st-key-secx_"] * { color: #111 !important; }
.stApp [class*="st-key-secx_"] th, .stApp [class*="st-key-secx_"] td, .stApp [class*="st-key-secx_"] summary { border-color: rgba(0,0,0,.3) !important; }
.cf .steps { display: flex; gap: 0; align-items: stretch; margin: 8px 0; }
.cf .step { flex: 1; border: 1px solid rgba(255,255,255,.22); border-radius: 18px; padding: 1.8vh 20px; }
.cf .step .t { font-size: 15px; color: #a3a094; display: block; margin-bottom: 6px; }
.cf .step .v { font-size: clamp(14px, 2.2vh, 20px); font-weight: 700; line-height: 1.3; }
.cf .arrow { align-self: center; padding: 0 12px; font-size: 26px; color: #a3a094; }
.cf .bar { display: flex; gap: 8px; height: 11vh; }
.cf .bar div { border-radius: 14px; padding: 18px 22px; display: flex; flex-direction: column; justify-content: center; background: rgba(255,255,255,.07); }
.cf .bar div.on { background: #ffd84a; color: #111; }
.cf .bar div.t2 { background: #0f2a22; border: 1px solid rgba(255,255,255,.18); }
.cf .bar .n { font-size: clamp(18px, 2.6vh, 24px); font-weight: 900; font-stretch: 115%; }
.cf .bar .d { font-size: clamp(14px, 1.9vh, 17px); opacity: .8; }
.cf .two { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.cf .cmp { display: grid; grid-template-columns: 1.1fr 1fr 1fr; column-gap: 32px; align-items: baseline; }
.cf .cmp > * { padding: 0.9vh 0; border-bottom: 1px solid rgba(255,255,255,.10); }
.cf .cmp .kl { font-size: clamp(14px, 1.9vh, 18px); }
.cf .cmp .kv { font-size: clamp(30px, 3vw, 46px); }
.cf .cmp .hd { font-size: 22px; font-weight: 900; font-stretch: 115%; border-bottom: none; }
.cf h3 { font-size: 24px; font-weight: 900; font-stretch: 115%; margin: 0 0 8px; }
.cf h1 { font-size: clamp(48px, min(6.2vw, 10vh), 96px); font-weight: 900; font-stretch: 125%; letter-spacing: -0.05em; line-height: .9; margin: 0 0 28px; padding: 0; }
.cf h2 { font-size: clamp(26px, min(3.2vw, 5vh), 46px); font-weight: 900; font-stretch: 120%; letter-spacing: -0.035em; line-height: 1.05; margin: 0; padding: 0; }
.cf .p { font-size: clamp(15px, 2.1vh, 20px); line-height: 1.55; margin: 0; }
.cf .p b { color: #ffd84a; font-weight: 700; }
.cf .legend { font-size: 17px; line-height: 1.5; margin: 0; color: #a3a094; }
.cf .legend b { font-weight: 700; }
.cf .kpis { display: grid; gap: 4vh 40px; margin: 8px 0; }
.cf .kpis.narrow { gap: 2.2vh 40px; }
.cf .kpis.narrow .kl { font-size: clamp(13px, 1.8vh, 17px); }
.cf .kpis.narrow .kv { font-size: clamp(22px, min(2vw, 4vh), 36px) !important; }
.cf .cmp .kv { font-size: clamp(20px, min(1.9vw, 3.4vh), 32px) !important; }
.cf .kpi { display: flex; flex-direction: column; gap: 6px; }
.cf .kl { font-size: 17px; color: #a3a094; }
.cf .kv { font-size: clamp(40px, 4.4vw, 68px); font-weight: 900; font-stretch: 125%; letter-spacing: -0.04em; line-height: 1; font-variant-numeric: tabular-nums; }
.cf .reads p { font-size: clamp(24px, 2.4vw, 36px); font-weight: 900; font-stretch: 110%; line-height: 1.15; letter-spacing: -0.03em; margin: 0 0 24px; max-width: 34ch; }
.cf .card { border: 1px solid rgba(255,255,255,.14); border-radius: 16px; padding: 18px 22px; font-size: 18px; line-height: 1.55; }
.cf .card b { color: #ffd84a; }
[class*="st-key-fit_"] [data-testid="stFullScreenFrame"], [class*="st-key-fit_"] .element-container, [class*="st-key-fit_"] [data-testid="stPlotlyChart"], [class*="st-key-fit_"] .js-plotly-plot, [class*="st-key-fit_"] .plot-container, [class*="st-key-fit_"] .svg-container { height: 38vh !important; flex: 0 0 auto !important; min-height: 220px; }
@media (max-height: 820px) {
  [class*="st-key-sec"] { padding-top: 1.5vh; padding-bottom: 1.5vh; gap: 0.6rem !important; }
  .cf .kpis.narrow { gap: 1.2vh 32px; }
  .cf .kpis.narrow .kv { font-size: clamp(20px, 3.6vh, 30px) !important; }
  .cf .cmp > * { padding: 0.5vh 0; }
  [class*="st-key-fit_"] [data-testid="stFullScreenFrame"], [class*="st-key-fit_"] .element-container, [class*="st-key-fit_"] [data-testid="stPlotlyChart"], [class*="st-key-fit_"] .js-plotly-plot, [class*="st-key-fit_"] .plot-container, [class*="st-key-fit_"] .svg-container { height: 30vh !important; flex: 0 0 auto !important; }
}
[data-testid="stLatex"], [data-testid="stLatex"] * { overflow: visible !important; color: #f7f4ea; }
.katex-display { text-align: left !important; margin: 0 !important; }
.katex-display > .katex { text-align: left !important; font-size: 2em !important; white-space: nowrap; }

/* one shape for every button: a rounded pill. selected = yellow fill, the rest = grey outline */
[data-testid="stButtonGroup"] > div { gap: 10px !important; flex-wrap: wrap; }
[data-testid="stButtonGroup"] button, [data-testid="stPopover"] button, [data-testid="stExpander"] summary {
  border-radius: 999px !important; border: 1px solid rgba(255,255,255,.22) !important; background: transparent !important;
  color: #f7f4ea !important; min-height: 44px; padding: 0 22px !important; font-size: 16px !important; box-shadow: none !important; margin: 0 !important; }
[data-testid="stButtonGroup"] button:hover, [data-testid="stPopover"] button:hover, [data-testid="stExpander"] summary:hover { border-color: #ffd84a !important; color: #ffd84a !important; }
[data-testid="stButtonGroup"] button[data-selected="true"], [data-testid="stButtonGroup"] button[data-selected="true"]:hover {
  background: #ffd84a !important; border-color: #ffd84a !important; color: #111 !important; font-weight: 700; }
[data-testid="stButtonGroup"] button[data-selected="true"] * { color: #111 !important; }
[data-testid="stExpander"] details { border: none !important; }
/* what opens from a button (the tables): large, so every column and row can be read */
[data-testid="stPopoverBody"] { width: min(1500px, 90vw) !important; max-width: 90vw !important; max-height: 85vh !important; overflow: auto !important; padding: 24px !important; }
[data-testid="stPopoverBody"] table { width: 100%; font-size: 19px; }
[data-testid="stPopoverBody"] th, [data-testid="stPopoverBody"] td { padding: 10px 16px !important; white-space: nowrap; }
[data-testid="stExpander"] summary { display: inline-flex; width: auto; align-items: center; }
[data-testid="stWidgetLabel"] p { font-size: 16px !important; color: #a3a094 !important; }
</style>"""


def setup():
    st.html(CSS)


# one part of the story, a full width band. n picks its background, closing makes it the yellow ending
@contextmanager
def section(name, n=0, closing=False):
    with st.container(key="sec%s_%s" % ("x" if closing else n % len(BANDS), name), gap="medium"):
        yield


# the two sides of a part: the words and the buttons on the left, the picture on the right
def sides():
    return st.columns([5, 7], gap="large", vertical_alignment="center")


def html(body):
    st.html('<div class="cf">' + body + "</div>")


def h1(text):
    html("<h1>" + text + "</h1>")


def h2(text):
    html("<h2>" + text + "</h2>")


def p(text):
    html('<p class="p">' + text + "</p>")


# the sentence above a chart, which is also its legend: the words in colour name the lines of that colour
def legend(text):
    html('<p class="legend">' + text + "</p>")


def c(text, color):
    return '<b style="color:' + color + '">' + text + "</b>"


# large figures: rows of (label, value), three on a row, nothing under them
def kpis(rows, columns=3):
    html('<div class="kpis%s" style="grid-template-columns: repeat(%d, minmax(0, 1fr))">' % (" narrow", columns) + "".join('<div class="kpi"><span class="kl">%s</span><span class="kv">%s</span></div>' % r for r in rows) + "</div>")


# two versions side by side: heads = [(name, colour), (name, colour)], rows = [(label, value 1, value 2)]
def compare(heads, rows):
    head = "<span></span>" + "".join('<span class="hd" style="color:%s">%s</span>' % (c, n) for n, c in heads)
    html('<div class="cmp">' + head + "".join('<span class="kl">%s</span><span class="kv">%s</span><span class="kv">%s</span>' % r for r in rows) + "</div>")


def reads(sentences):
    html('<div class="reads">' + "".join("<p>" + s + "</p>" for s in sentences) + "</div>")


def card(text):
    html('<div class="card">' + text + "</div>")


# a row of rounded buttons, one of them always picked
def choice(label, options, key, default=None, fmt=None, **more):
    return st.segmented_control(label, options, default=options[0] if default is None else default, key=key, required=True,
                                format_func=fmt or str, label_visibility="collapsed", **more)


# numbers as text. pct takes a share (0.028 gives +2.8%), pts takes a number already in percent
def pct(v, digits=1, sign=True):
    return (("{:+." if sign else "{:.") + str(digits) + "%}").format(v).replace("-", "−")


def pts(v, digits=1, sign=True):
    return (("{:+." if sign else "{:.") + str(digits) + "f}").format(v).replace("-", "−") + "%"


def money(v, sign=False):
    return ("{:+,.0f}" if sign else "{:,.0f}").format(v).replace("-", "−")


# the same look for every chart: no legend, no text inside, no range slider
def figure(height=480):
    fig = go.Figure()
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height, autosize=height is None, showlegend=False,
                      font=dict(family=FONT, color=MUTED, size=14), margin=dict(l=56, r=20, t=16, b=40),
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=INK, family=FONT, size=14)))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, key, **more):
    if fig.layout.height is None:    # a chart that follows the screen height
        with st.container(key="fit_" + key):
            return st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "responsive": True}, key=key, **more)
    return st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key, **more)


# how the results of the trades are spread: losses red, gains yellow, the average as a white line, the median as a dotted one.
# with drop, the 3 best trades are taken out and shown as empty boxes
def spread(values, drop, low, size, bins, title, tickformat=None, ticksuffix="", height=480):
    r = np.sort(np.asarray(values, dtype=float))
    best, kept = r[-3:], (r[:-3] if drop else r)
    edges = low + size * np.arange(bins + 1)
    place = lambda v: np.bincount(np.clip(((v - low) / size).astype(int), 0, bins - 1), minlength=bins)
    counts, out = place(kept), (place(best) if drop else np.zeros(bins))
    x, top = edges[:-1] + size / 2, counts.max() * 1.1
    avg, typical = kept.mean(), np.median(kept)
    fig = figure(height)
    fig.add_bar(x=x, y=counts, marker_color=[LOSS if v < 0 else ACCENT for v in x], hovertemplate="%{y} trades<extra></extra>")
    fig.add_bar(x=x, y=[v if v else None for v in out], marker=dict(color="rgba(0,0,0,0)", line=dict(color=ACCENT, width=1.5)), hovertemplate="<extra></extra>")
    fig.add_shape(type="line", x0=avg, x1=avg, y0=0, y1=top, line=dict(color=INK, width=2))
    fig.add_shape(type="line", x0=typical, x1=typical, y0=0, y1=top, line=dict(color=INK, width=1.5, dash="dot"))
    fig.update_layout(barmode="stack", bargap=0.12)
    fig.update_xaxes(title=dict(text=title, standoff=14), tickformat=tickformat, ticksuffix=ticksuffix)
    fig.update_yaxes(range=[0, top])
    return fig, avg, typical
