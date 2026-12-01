# the straddle on Apple. every number comes from part_two_results.sqlite (saved by scripts/part_two/results.py)
# and the long texts come from scripts/part_two/results.md, so this page can never say something else than the report.
# five parts for a 5 minute talk: the strategy, train and test 1 together, what test 1 taught us, test 2, what it says
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import ui

HERE = Path(__file__).resolve().parent
FILE = HERE / "part_two_results.sqlite"
REPORT = HERE.parent / "scripts" / "part_two" / "results.md"
START = 100000
# the betas of the fit made on the last train day, 2021-12-14, by the loop of scripts/part_two/volatility_forecast.py
# (the betas are fitted again every day). computed by Claude on 2026-11-30 with the same loop, shown, not used
BETAS = (-1.148, 0.226, 0.138, 0.222)


@st.cache_data
def table(name, stamp):
    with sqlite3.connect(FILE) as con:
        return pd.read_sql('SELECT * FROM "' + name + '"', con)


# the numbers of the kept setting (12 day contracts, sold after 10 days, 5% gap) for one period, one row per line
def kept(period):
    s = table("summary_" + period, stamp)
    s = s[(s["expiry"] == 12) & (s["exit rule"] == "time") & (s["min gap"].isin(["5%", "-"]))]
    return {row["model"]: row for _, row in s.iterrows()}


# train then test 1 as one account: test 1 starts from where train ended
def chained(column):
    first = table("accounts_train", stamp).set_index("date")[column]
    return pd.concat([first, table("accounts_test1", stamp).set_index("date")[column] * first.iloc[-1] / START])


def returns_of(period, line):
    t = table("trades_" + period, stamp)
    return t[t["line"] == line]["return"].to_numpy()


def spread_part(values, key, title):
    drop = st.toggle("take out the 3 best trades", key=key)
    fig, avg, typical = ui.spread(values, drop, -0.8, 0.1, 36, "gain or loss of one trade", tickformat="+.0%", height=ui.CHART)
    ui.legend(title + ": " + ui.c("losses", ui.LOSS) + ", " + ui.c("gains", ui.ACCENT) + ". "
              + ui.c("Solid line", ui.INK) + ": the average, " + ui.pct(avg) + ". " + ui.c("Dotted line", ui.INK) + ": the median, " + ui.pct(typical) + ".")
    ui.show(fig, key + "_fig")


# what the spread of the trade results looks like. with drop, the 3 best trades are taken out, as in the chart
def shape(r, drop):
    r = pd.Series(np.sort(np.asarray(r, dtype=float))[:-3] if drop else r)
    wins, losses = r[r > 0], r[r <= 0]
    return [("median trade", ui.pct(r.median())), ("best trade", ui.pct(r.max(), 0)), ("worst trade", ui.pct(r.min(), 0)),
            ("avg win", ui.pct(wins.mean())), ("avg loss", ui.pct(losses.mean())), ("win rate", ui.pct((r > 0).mean(), 0, False)),
            ("skew", "{:.2f}".format(r.skew()).replace("-", "−")), ("kurtosis", "{:.2f}".format(r.kurt() + 3)), ("avg gain per trade", ui.pct(r.mean()))]   # kurtosis as in results.py: 3 is a bell curve


def sharpe(v):
    return "{:+.2f}".format(v).replace("-", "−")


ui.setup()
stamp = FILE.stat().st_mtime
train, test1, test2 = kept("train"), kept("test1"), kept("test2")

# ---------------------------------------------------------------- 1. the strategy
with ui.section("open", 0):
    ui.h1("Long straddle")
    ui.p("A call pays when Apple ends above a set price, the strike; a put pays when it ends below it. Both are bought for a price and end on a set day, the expiry. "
         "We buy a call and a put on Apple with the same strike, the one closest to Apple's price, and the same expiry: a long straddle. "
         "It gains when Apple makes a large move, up or down. The option prices tell us how much the market expects Apple to move, the implied volatility. "
         "We forecast that move ourselves with a log HAR model on Apple's 5-minute returns, and buy when our forecast is higher.")
    b = ["{:.2f}".format(v) for v in BETAS]
    ui.html("<h3 style='margin-top:8px'>Log HAR model :</h3>")
    st.latex(r"\ln \sigma^2_{t+1 \to t+11} = " + b[0] + r" + " + b[1] + r"\,\ln \sigma^2_{\text{day}} + " + b[2] + r"\,\ln \sigma^2_{\text{week}} + " + b[3] + r"\,\ln \sigma^2_{\text{month}}")

with ui.section("rule", 4):
    ui.h2("The rule")
    ui.p("Each evening we compare our forecast with implied volatility. If the signal is on, we buy the straddle at the next close and sell it at the close 10 trading days later. "
         "We hold one straddle at a time, so no new signal is read until it is sold.")
    ui.html('<div class="steps">'
            '<div class="step"><span class="t">day t</span><span class="v">forecast above implied volatility by 5% or more</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">day t+1</span><span class="v">buy at the close, on an expiry at least 12 trading days away</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">hold</span><span class="v">10 trading days, never over an Apple earnings day</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">day t+11</span><span class="v">sell at the close</span></div></div>')
    ui.html("<h2 style='margin-top:24px'>The periods</h2>")
    ui.p("Everything is fitted and chosen on train. Test 1 runs the same rule untouched. After test 1 we added the cost rule and the strap, and test 2 judges them once.")
    ui.html('<div class="bar">'
            '<div class="on" style="flex:8"><span class="n">Train</span><span class="d">2014 to 2021, built and chosen here</span></div>'
            '<div class="on" style="flex:2"><span class="n">Test 1</span><span class="d">2022 to 2023</span></div>'
            '<div class="t2" style="flex:2.8"><span class="n">Test 2</span><span class="d">2024 to 2026</span></div></div>')

# ---------------------------------------------------------------- 2. train and test 1 together
with ui.section("first", 1):
    ui.h2("Train & test 1")
    first_day, last_day = pd.Timestamp(table("accounts_train", stamp)["date"].iloc[0]), pd.Timestamp(table("accounts_test1", stamp)["date"].iloc[-1])
    ui.p("From {:%-d %B %Y} to {:%-d %B %Y}: the train years, then test 1, run as one account that starts with 100,000 dollars.".format(first_day, last_day))
    curve = chained("all")
    rets = np.r_[returns_of("train", "all"), returns_of("test1", "all")]
    years = (pd.Timestamp(curve.index[-1]) - pd.Timestamp(curve.index[0])).days / 365.25
    trades_view = st.session_state.get("s_first_view") == "The trades"
    drop = st.session_state.get("s_first_best", False)
    left, right = st.columns([4, 7], gap="large")
    with left:
        rows = pd.concat([table("trades_train", stamp), table("trades_test1", stamp)])
        rows = rows[rows["line"] == "all"]
        cost = (rows["spread"] + rows["fee"] / (rows["cost"] * 100)).mean()    # cost of one trade, the same formula as results.py
        spans = {p: (pd.Timestamp(table("accounts_" + p, stamp)["date"].iloc[-1]) - pd.Timestamp(table("accounts_" + p, stamp)["date"].iloc[0])).days / 365.25 for p in ("train", "test1")}
        idle = (train["all"]["idle days a year"] * spans["train"] + test1["all"]["idle days a year"] * spans["test1"]) / sum(spans.values())
        if trades_view:
            ui.kpis(shape(rets, drop) + [("trades", str(len(rets) - 3 if drop else len(rets)))], columns=2)
        else:
            ui.kpis([("pnl, in dollars", ui.money(curve.iloc[-1] - START, sign=True)), ("total return", ui.pct(curve.iloc[-1] / START - 1, 1)),
                     ("win rate", ui.pct((rets > 0).mean(), 0, False)), ("avg gain per trade", ui.pct(rets.mean())),
                     ("trades", str(len(rets))), ("trades a year", "{:.0f}".format(len(rets) / years)),
                     ("Sharpe, train", sharpe(train["all"]["sharpe"])), ("Sharpe, test 1", sharpe(test1["all"]["sharpe"])),
                     ("max drawdown", ui.pct((curve / curve.cummax() - 1).min(), 1, False)), ("avg cost per trade, % of price paid", ui.pct(cost, 1, False)),
                     ("idle days a year", "{:.0f}".format(idle)), ("median trade", ui.pct(np.median(rets)))], columns=2)
    with right:
        view = ui.choice("view", ["The account", "The trades"], "s_first_view")
        if view == "The account":
            hold = st.toggle("show buy and hold Apple", key="s_first_hold")
            ui.legend("The account, from 100,000 dollars: " + ui.c("the straddle", ui.ACCENT)
                      + (", " + ui.c("buy and hold Apple", ui.GREY) if hold else "") + ". The dotted line is the start of test 1.")
            fig = ui.figure(ui.CHART)
            if hold:
                h = chained("buy and hold Apple")
                fig.add_scatter(x=h.index, y=h, mode="lines", line=dict(color=ui.GREY, width=2), hovertemplate="buy and hold %{y:,.0f}<extra></extra>")
            fig.add_scatter(x=curve.index, y=curve, mode="lines", line=dict(color=ui.ACCENT, width=3), hovertemplate="straddle %{y:,.0f}<extra></extra>")
            fig.add_vline(x=table("accounts_test1", stamp)["date"].iloc[0], line_dash="dot", line_color=ui.MUTED)
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(tickformat=",.0f")
            ui.show(fig, "s_first_account")
        else:
            spread_part(rets, "s_first_best", "Number of trades by result")

# ---------------------------------------------------------------- 3. what test 1 taught us, and what we changed
with ui.section("change", 2):
    ui.h2("What test 1 told us, and what we changed")
    a = test1["all"]
    ui.reads(["On test 1 a trade cost " + ui.pct(a["avg cost per trade"], 1, False) + " to get in and out, more than the 5% gap and more than twice the average gain of " + ui.pct(a["avg gain per trade"]) + ".",
              "Over 2014 to 2023 Apple rose strongly: buying and holding the shares turned 100,000 dollars into " + ui.money(chained("buy and hold Apple").iloc[-1])
              + ". A straddle only bets on the size of the move, not its direction, so it took nothing from that trend."])
    ui.html('<div class="two">'
            '<div class="card"><h3>The cost rule</h3>The fixed 5% gap became a daily check: we buy only when the gap of the day is larger than the cost of the day.</div>'
            '<div class="card"><h3>The strap</h3>Two calls and one put instead of one of each. This adds a bet on the direction of Apple, something our signal did not look at before.</div></div>')
# ---------------------------------------------------------------- 4. test 2: the strap against the straddle, both with the cost rule
NAMES = {"strap + cost rule": "strap + cost rule", "cost rule": "straddle + cost rule"}
COLOURS = {"strap + cost rule": ui.ACCENT, "cost rule": ui.SOFT}
with ui.section("test2", 3):
    ui.h2("Test 2, 2024 to 2026, both with the cost rule")
    acc = table("accounts_test2", stamp)
    s2, c2 = test2["strap + cost rule"], test2["cost rule"]
    left, right = st.columns([5, 6], gap="large")
    with left:
        if st.session_state.get("s_t2_view", "The account") != "The account":
            drop = st.session_state.get("s_t2_best", False)
            a_, b_ = shape(returns_of("test2", "strap + cost rule"), drop), shape(returns_of("test2", "cost rule"), drop)
            ui.compare([("strap", ui.ACCENT), ("straddle", ui.SOFT)], [(x[0], x[1], y[1]) for x, y in zip(a_, b_)])
        else:
            ui.compare([("strap", ui.ACCENT), ("straddle", ui.SOFT)],
                       [("pnl, in dollars", ui.money(s2["pnl"], sign=True), ui.money(c2["pnl"], sign=True)), ("Sharpe", sharpe(s2["sharpe"]), sharpe(c2["sharpe"])),
                        ("max drawdown", ui.pct(s2["max drawdown"], 1, False), ui.pct(c2["max drawdown"], 1, False)), ("win rate", ui.pct(s2["win rate"], 0, False), ui.pct(c2["win rate"], 0, False)),
                        ("avg gain per trade", ui.pct(s2["avg gain per trade"]), ui.pct(c2["avg gain per trade"])), ("avg cost per trade, % of price paid", ui.pct(s2["avg cost per trade"], 1, False), ui.pct(c2["avg cost per trade"], 1, False)),
                        ("total return", ui.pct(s2["total return"]), ui.pct(c2["total return"])), ("trades", str(int(s2["trades"])), str(int(c2["trades"]))),
                        ("trades a year", "{:.0f}".format(s2["trades a year"]), "{:.0f}".format(c2["trades a year"])), ("idle days a year", "{:.0f}".format(s2["idle days a year"]), "{:.0f}".format(c2["idle days a year"]))])
    with right:
        view = ui.choice("view", ["The account", "Strap trades", "Straddle trades"], "s_t2_view")
        if view == "The account":
            hold = st.toggle("show buy and hold Apple", key="s_t2_hold")
            ui.legend("The account, from 100,000 dollars: " + ui.c("strap + cost rule", ui.ACCENT) + ", " + ui.c("straddle + cost rule", ui.SOFT)
                      + (", " + ui.c("buy and hold Apple", ui.GREY) if hold else "") + ".")
            fig = ui.figure(ui.CHART)
            if hold:
                fig.add_scatter(x=acc["date"], y=acc["buy and hold Apple"], mode="lines", line=dict(color=ui.GREY, width=2), hovertemplate="buy and hold %{y:,.0f}<extra></extra>")
            for key in ["cost rule", "strap + cost rule"]:
                fig.add_scatter(x=acc["date"], y=acc[key], mode="lines", line=dict(color=COLOURS[key], width=3 if key == "strap + cost rule" else 1.5), hovertemplate=NAMES[key] + " %{y:,.0f}<extra></extra>")
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(tickformat=",.0f")
            ui.show(fig, "s_t2_account")
        else:
            pick = "strap + cost rule" if view == "Strap trades" else "cost rule"
            spread_part(returns_of("test2", pick), "s_t2_best", "Number of trades by result, " + NAMES[pick])

# ---------------------------------------------------------------- 5. what it says
with ui.section("says", closing=True):
    s, c, held = test2["strap + cost rule"], test2["cost rule"], acc["buy and hold Apple"].iloc[-1]
    ui.h2("What it says")
    ui.reads(["The strap ended at " + ui.money(s["account"]) + " dollars and the straddle at " + ui.money(c["account"]) + ", because Apple rose on these years. That is the direction paying, not our signal.",
              "Holding the shares ended at " + ui.money(held) + " dollars."])
    with st.expander("The full report"):
        st.markdown(REPORT.read_text())
