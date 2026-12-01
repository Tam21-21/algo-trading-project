# partie 1 : le swing trading sur 9 actions américaines. cette page ne calcule rien elle-même :
# elle appelle les calculs du tableau de bord de la partie 1 (scripts/part_one/analytics.py) avec les valeurs choisies, sans rien y changer.
# six parties, une par écran : l'idée, la règle et les périodes, la calibration, le méta-labeling et k, le test, ce qu'on en retient
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "part_one"))
import analytics as a  # noqa: E402

STOCKS = list(a.ALL_STOCKS)
VIEWS = ["Le compte", "Les trades", "Une action", "Exposition", "Coûts"]


# les prix des 9 actions ne sont pas dans le dépôt. quand ils sont là, la page relance le backtest.
# sinon elle lit les résultats enregistrés par scripts/part_one/save_results.py dans part_one_results.sqlite
LIVE = a.stocks.FOLDER.exists()
SAVED = Path(__file__).resolve().parent / "part_one_results.sqlite"


# tous les résultats enregistrés, remis dans la même forme que ceux du backtest : {"Test": {"base": {"r": ...}}} etc.
@st.cache_data(show_spinner="Lecture des résultats du swing…")
def saved():
    out = {}
    with sqlite3.connect("file:" + str(SAVED) + "?mode=ro", uri=True) as con:
        for row in pd.read_sql("select * from _catalog", con).itertuples():
            x = pd.read_sql(f'select * from "{row.name}"', con).set_index("_index").rename_axis(None)
            if row.dated_index:
                x.index = pd.to_datetime(x.index)
            for column in x.columns[x.isna().all()]:          # sqlite rend une colonne toute vide en None, on remet NaN
                x[column] = x[column].astype(float)
            for column in filter(None, row.dated_columns.split(",")):
                x[column] = pd.to_datetime(x[column])
            put(out, row.name, x["value"] if row.kind == "series" else x)
        for row in pd.read_sql("select * from _values", con).itertuples():
            put(out, row.name, pd.Timestamp(row.value) if row.kind == "Timestamp" else float(row.value))
    return out


# range une valeur dans le dictionnaire à son chemin, par exemple "Test/base/r"
def put(out, path, x):
    *keys, last = path.split("/")
    for key in keys:
        out = out.setdefault(key, {})
    out[last] = x


# le backtest de la partie 1 avec ses valeurs choisies, gardé en mémoire
@st.cache_data(show_spinner="Backtest du swing en cours…")
def run(period):
    return a.run_stocks(a.STOCK_DEFAULTS, period) if LIVE else saved()[period]


# les dates de la calibration et du test
@st.cache_data(show_spinner=False)
def dates():
    if LIVE:
        return a.period_dates()
    return {name: (d["first"], d["last"]) for name, d in saved()["dates"].items()}


# le tableau du choix de k (plusieurs backtests, donc lancé seulement quand on le demande)
@st.cache_data(show_spinner="Calcul des k…")
def k_table(k_values, up, down):
    return a.run_choose_k(a.STOCK_DEFAULTS, k_values, up, down) if LIVE else saved()["k_table"]


# le prix d'une action et ses jours de tendance haussière (grands swings, k choisi)
@st.cache_data(show_spinner=False)
def trend(name):
    if not LIVE:
        return saved()["trend"][name]
    a.configure_stocks(a.STOCK_DEFAULTS)
    df = a.stocks.load_stocks("full")[0][name]
    up = a.rules.find_uptrend(df, a.rules.find_swings(df, a.STOCK_DEFAULTS["k"]))
    return pd.DataFrame({"close": df["close"], "up": pd.Series(np.asarray(up, dtype=float), index=df.index).fillna(0)})


# nombres à la française : 1 234,5
def fr(text):
    return str(text).replace(",", " ").replace(".", ",")


def pts(v, digits=1, sign=True):
    return "—" if v is None or pd.isna(v) else fr(ui.pts(v, digits, sign)).replace("%", " %")


def num(v, digits=2, suffix=""):
    return "—" if v is None or pd.isna(v) else fr("{:,.{}f}".format(v, digits)).replace("-", "−") + suffix


def dollars(v, sign=False):
    return fr(ui.money(v, sign)) + " $"


# a table for reading: whole numbers without decimals, the others with 2, written the French way
def neat(df):
    return df.map(lambda v: (num(v, 0) if float(v).is_integer() else num(v, 2)) if isinstance(v, (int, float, np.number)) and not pd.isna(v) else v)


def zero_line(fig):
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, y0=0, y1=0, line=dict(color=ui.MUTED, width=1, dash="dot"))


# tout ce qu'une période donne, calculé une fois
def numbers(period):
    out = run(period)
    r, log = out["base"]["r"], out["base"]["log"]
    years = (r.index[-1] - r.index[0]).days / 365.25
    trades = a.trades_of(out["base"]["lots"], out["start"], out["end"], out["base"]["full_log"])
    cl, free = out["costs"]["Frais + glissement"]["log"], out["costs"]["Sans frais ni glissement"]["r"]
    return dict(out=out, r=r, rm=out["meta"]["r"], bh=out["bh"], log=log, years=years, trades=trades, cl=cl,
                perf=a.performance(r, out["bh"]), perf_m=a.performance(out["meta"]["r"], out["bh"]), perf_bh=a.performance(out["bh"]),
                perf_free=a.performance(free), stats=a.trade_stats(trades, years), paid=cl["fees"].sum() + cl["slippage"].sum())


# la forme de la répartition des trades. avec drop, les 3 meilleurs sont retirés, comme sur le graphique
def shape(nets, drop):
    x = pd.Series(np.sort(np.asarray(nets, dtype=float))[:-3] if drop else np.asarray(nets, dtype=float))
    wins, losses = x[x > 0], x[x <= 0]
    return [("trades", str(len(x))), ("win rate", pts(100 * (x > 0).mean(), 0, False)), ("avg gain per trade", pts(x.mean(), 2)), ("trade médian", pts(x.median(), 2)),
            ("gain moyen", pts(wins.mean(), 2)), ("perte moyenne", pts(losses.mean(), 2)), ("meilleur trade", pts(x.max(), 1)), ("pire trade", pts(x.min(), 1)),
            ("skew", num(x.skew())), ("kurtosis", num(x.kurt() + 3))]


# ---------------------------------------------------------------- les vues du graphique de droite, chacune rend ses chiffres de gauche
def view_account(n, k):
    perf, perf_bh, stats, log, acct = n["perf"], n["perf_bh"], n["stats"], n["log"], n["log"]["account"]
    row = st.container(horizontal=True, gap="small")
    with row:
        view = ui.choice("vue", ["Gains cumulés", "Par année", "Drawdown", "Sharpe glissant", "Carte des mois"], k + "_acc")
    row = st.container(horizontal=True, gap="medium")
    hold = row.toggle("buy & hold", value=True, key=k + "_hold")
    meta = row.toggle("avec le méta-labeling", key=k + "_meta")
    series = ([("buy & hold", n["bh"], ui.GREY, 2)] if hold else []) + ([("swing + méta-labeling", n["rm"], ui.SOFT, 2)] if meta else []) + [("swing", n["r"], ui.ACCENT, 3)]
    names = ui.c("le swing", ui.ACCENT) + (", " + ui.c("le swing + méta-labeling", ui.SOFT) if meta else "") + (", " + ui.c("le buy & hold des 9 actions", ui.GREY) if hold else "")
    fig = ui.figure(ui.CHART)
    if view == "Par année":
        ui.legend("Le gain ou la perte de chaque année : " + names + ".")
        for name, x, color, _ in series:
            y = 100 * x.groupby(x.index.year).apply(a.measures.compound)
            fig.add_bar(x=y.index, y=y.values, name=name, marker_color=color, hovertemplate=name + " %{y:.1f} %<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.25, hovermode="x unified")
        fig.update_yaxes(ticksuffix=" %")
    elif view == "Carte des mois":
        ui.legend("Le gain de chaque mois du swing, en % du compte : " + ui.c("gains", ui.ACCENT) + ", " + ui.c("pertes", ui.LOSS) + ".")
        m = a.monthly_table(n["r"]).drop(columns="Année")
        fig.add_heatmap(z=m.values, x=list(m.columns), y=[str(y) for y in m.index], zmid=0, showscale=False, xgap=2, ygap=2,
                        colorscale=[[0, ui.LOSS], [0.5, "#2a2a2a"], [1, ui.ACCENT]], hovertemplate="%{y} %{x} : %{z:.2f} %<extra></extra>")
        fig.update_yaxes(autorange="reversed", type="category")
    else:
        ui.legend({"Gains cumulés": "Le gain depuis le début, gains réinvestis : ", "Drawdown": "La baisse depuis le dernier sommet : ",
                   "Sharpe glissant": "Le Sharpe des 252 derniers jours : ", "Volatilité glissante": "La volatilité sur un an des 63 derniers jours : "}[view] + names + ".")
        curve = {"Gains cumulés": lambda x: 100 * (a.growth(x) - 1), "Drawdown": lambda x: 100 * a.drawdown(x),
                 "Sharpe glissant": a.rolling_sharpe, "Volatilité glissante": lambda x: 100 * x.rolling(63).std() * np.sqrt(252)}[view]
        for name, x, color, width in series:
            y = curve(x)
            fig.add_scatter(x=y.index, y=y, mode="lines", line=dict(color=color, width=width), hovertemplate=name + " %{y:.1f}<extra></extra>")
        zero_line(fig)
        fig.update_layout(hovermode="x unified")
        if view != "Sharpe glissant":
            fig.update_yaxes(ticksuffix=" %")
    ui.show(fig, k + "_acc_fig")
    paid = n["paid"]
    if meta:    # the numbers on the left follow the button: the swing with the meta-labeling filter
        m, out = n["out"]["meta"], n["out"]
        log, perf = m["log"], n["perf_m"]
        acct = log["account"]
        stats = a.trade_stats(a.trades_of(m["lots"], out["start"], out["end"], m["full_log"]), n["years"])
        paid = log["fees"].sum() + log["slippage"].sum()
    idle = 252 * (log["held_stocks"] == 0).mean()
    return [("pnl",("+" if acct.iloc[-1] >= acct.iloc[0] else "") + num((acct.iloc[-1] - acct.iloc[0]) / 1e6, 1, " M$")), ("total return", pts(perf["Rendement total %"], 0)),
            ("max drawdown", pts(perf["Drawdown max %"])), ("Sharpe", num(perf["Sharpe"])),
            ("win rate", pts(stats["Gagnants %"], 0, False)), ("avg gain per trade", pts(stats["Espérance par trade %"], 2)),
            ("trades", str(int(stats["Trades"]))), ("trades a year", num(stats["Trades/an"], 0)),
            ("idle days a year", num(idle, 0)), ("avg cost per trade", dollars(paid / max(stats["Trades"], 1))),
            ("buy & hold, total return", pts(perf_bh["Rendement total %"], 0)), ("buy & hold, max drawdown", pts(perf_bh["Drawdown max %"]))]


def view_trades(n, k):
    trades = n["trades"]
    row = st.container(horizontal=True, gap="small")
    with row:
        tview = ui.choice("vue", ["Répartition", "Durée et résultat", "Concentration", "Par action"], k + "_tv")
    row = st.container(horizontal=True, gap="medium", vertical_alignment="center")
    with row:
        which = st.selectbox("action", ["toutes les actions"] + STOCKS, key=k + "_tf", label_visibility="collapsed", width=220)
        drop = st.toggle("retirer les 3 meilleurs trades", key=k + "_best")
    mine = (trades if which == "toutes les actions" else trades[trades["stock"] == which]).reset_index(drop=True)
    nets = mine["net %"]
    if drop and len(nets) > 3:
        mine = mine.drop(index=nets.nlargest(3).index).reset_index(drop=True)
    fig = ui.figure(ui.CHART)
    if tview == "Répartition" and len(nets) > 3:
        fig, avg, typical = ui.spread(nets, drop, -2, 0.25, 60, "résultat d'un trade, en % du compte", tickformat="+.0f", ticksuffix=" %", height=ui.CHART)
        ui.legend("Nombre de trades par résultat : " + ui.c("pertes", ui.LOSS) + ", " + ui.c("gains", ui.ACCENT) + ". "
                  + ui.c("Ligne pleine", ui.INK) + " : la moyenne, " + pts(avg, 2) + ". " + ui.c("Pointillé", ui.INK) + " : la médiane, " + pts(typical, 2) + ".")
    elif tview == "Durée et résultat":
        ui.legend("Un point par trade, sa durée et son résultat en % du compte : " + ui.c("gagnants", ui.ACCENT) + ", " + ui.c("perdants", ui.LOSS) + ".")
        fig.add_scatter(x=mine["days"], y=mine["net %"], mode="markers", marker=dict(size=9, opacity=0.8, color=[ui.ACCENT if v > 0 else ui.LOSS for v in mine["net %"]]),
                        customdata=np.c_[mine["stock"], mine["entry_day"].dt.strftime("%d/%m/%Y"), mine["exit_day"].dt.strftime("%d/%m/%Y")],
                        hovertemplate="%{customdata[0]} · %{customdata[1]} → %{customdata[2]}<br>%{x} jours · %{y:.2f} %<extra></extra>")
        zero_line(fig)
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title_text="durée du trade, en jours")
        fig.update_yaxes(ticksuffix=" %")
    elif tview == "Concentration":
        ordered = mine["net %"].sort_values(ascending=False).cumsum().reset_index(drop=True)
        ui.legend(ui.c("La somme des résultats", ui.ACCENT) + " quand on ajoute les trades du meilleur au pire.")
        fig.add_scatter(x=np.arange(1, len(ordered) + 1), y=ordered, mode="lines", line=dict(color=ui.ACCENT, width=3), fill="tozeroy", fillcolor="rgba(255,216,74,.12)",
                        hovertemplate="les %{x} meilleurs trades : %{y:.1f} %<extra></extra>")
        fig.update_xaxes(title_text="nombre de trades, du meilleur au pire")
        fig.update_yaxes(ticksuffix=" %")
    else:
        ui.legend("La somme des trades de chaque action, en % du compte : " + ui.c("gain", ui.ACCENT) + " ou " + ui.c("perte", ui.LOSS) + ".")
        per = trades.groupby("stock").agg(trades=("net %", "size"), gagnants=("net %", lambda x: 100 * (x > 0).mean()), duree=("days", "median"), resultat=("net %", "sum")).reindex(STOCKS)
        fig.add_bar(x=per.index, y=per["resultat"], marker_color=[ui.ACCENT if v > 0 else ui.LOSS for v in per["resultat"].fillna(0)],
                    customdata=np.c_[per["trades"], per["gagnants"], per["duree"]],
                    hovertemplate="%{x} : %{y:.1f} %<br>%{customdata[0]:.0f} trades, %{customdata[1]:.0f} % gagnants<br>durée médiane %{customdata[2]:.0f} jours<extra></extra>")
        fig.update_yaxes(ticksuffix=" %")
    ui.show(fig, k + "_tr_fig")
    with st.popover("La liste des trades"):
        st.dataframe(mine[["stock", "entry_day", "exit_day", "lots", "days", "net %"]].sort_values("exit_day", ascending=False)
                     .rename(columns={"stock": "Action", "entry_day": "Entrée", "exit_day": "Sortie", "lots": "Lots", "days": "Jours"}),
                     hide_index=True, height=560, column_config={"Entrée": st.column_config.DateColumn(format="DD/MM/YYYY"), "Sortie": st.column_config.DateColumn(format="DD/MM/YYYY"),
                                                     "net %": st.column_config.NumberColumn("Résultat (% du compte)", format="%.2f %%")})
    return shape(nets, drop)


def view_stock(n, k):
    trades, out = n["trades"], n["out"]
    stock = ui.choice("Action", STOCKS, k + "_stock", default="XOM")
    own = trades[trades["stock"] == stock].sort_values("entry_day").reset_index(drop=True)
    row = st.container(horizontal=True, gap="medium", vertical_alignment="center")
    tr = None
    with row:
        with_stop = st.toggle("stop loss", key=k + "_stop")
        whole = st.toggle("toute la période", key=k + "_whole")
        if not own.empty and not whole:
            i = st.select_slider("Trade", list(own.index), key=k + "_trade_" + stock, label_visibility="collapsed", width=420,
                                 format_func=lambda j: "trade {} : {:%d/%m/%Y}".format(j + 1, own.loc[j, "entry_day"]))
            tr = own.loc[i]
    t = trend(stock)
    t = t[(t.index >= out["start"]) & (t.index <= out["end"])]
    if tr is not None:
        t = t[(t.index >= tr["entry_day"] - pd.Timedelta(days=120)) & (t.index <= tr["exit_day"] + pd.Timedelta(days=60))]
    win = tr is not None and tr["net %"] > 0
    ui.legend(stock + ", prix en dollars. " + ui.c("Bandes jaunes", ui.ACCENT) + " : tendance haussière."
              + (" " + ui.c("Le trade", ui.ACCENT if win else ui.LOSS) + "." if tr is not None else "") + (" " + ui.c("Le stop loss", ui.LOSS) + "." if with_stop else ""))
    fig = ui.figure(ui.CHART)
    change = t["up"].diff().fillna(t["up"])
    begins, ends = list(t.index[change > 0]), list(t.index[change < 0])
    for j, first in enumerate(begins):
        fig.add_shape(type="rect", xref="x", yref="paper", x0=first, x1=ends[j] if j < len(ends) else t.index[-1], y0=0, y1=1, fillcolor=ui.ACCENT, opacity=0.12, line_width=0)
    fig.add_scatter(x=t.index, y=t["close"], mode="lines", line=dict(color=ui.INK, width=1.6), hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} $<extra></extra>")
    if with_stop:
        stops = out["base"]["full_log"]["stop " + stock].reindex(t.index)
        fig.add_scatter(x=t.index, y=stops, mode="lines", line=dict(color=ui.LOSS, width=1.4, shape="hv"), hovertemplate="stop %{y:.2f} $<extra></extra>")
    if tr is not None:
        color = ui.ACCENT if win else ui.LOSS
        held = t[(t.index >= tr["entry_day"]) & (t.index <= tr["exit_day"])]
        fig.add_scatter(x=held.index, y=held["close"], mode="lines", line=dict(color=color, width=4), hoverinfo="skip")
        fig.add_scatter(x=[tr["entry_day"], tr["exit_day"]], y=[t["close"].asof(tr["entry_day"]), t["close"].asof(tr["exit_day"])], mode="markers",
                        marker=dict(size=12, color=color, line=dict(color=ui.BG, width=2)), customdata=["achat", "vente"],
                        hovertemplate="%{customdata} %{x|%d/%m/%Y}<br>%{y:.2f} $<extra></extra>")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickformat="%m/%Y")
    ui.show(fig, k + "_price")
    nets = own["net %"]
    rows = [("trades sur " + stock, str(len(own))), ("win rate", pts(100 * (nets > 0).mean(), 0, False) if len(own) else "—"),
            ("avg gain per trade", pts(nets.mean(), 2) if len(own) else "—"), ("somme des trades", pts(nets.sum(), 1))]
    if tr is not None:
        rows += [("achat", "{:%d/%m/%y}".format(tr["entry_day"])), ("vente", "{:%d/%m/%y}".format(tr["exit_day"])),
                 ("jours tenus", str(int(tr["days"]))), ("lots", str(int(tr["lots"]))), ("résultat du trade", pts(tr["net %"], 2))]
    return rows


def view_exposure(n, k):
    log = n["log"]
    values = log[["value " + s for s in STOCKS]] * 100
    eview = ui.choice("vue", ["Part investie", "Temps investi par action", "Actions tenues le même jour"], k + "_ev")
    fig = ui.figure(ui.CHART)
    if eview == "Part investie":
        ui.legend(ui.c("La valeur des positions", ui.ACCENT) + " à la clôture, en % du compte.")
        total = values.sum(axis=1)
        fig.add_scatter(x=total.index, y=total, mode="lines", line=dict(color=ui.ACCENT, width=1.5), fill="tozeroy", fillcolor="rgba(255,216,74,.18)", hovertemplate="%{x|%d/%m/%Y} : %{y:.0f} %<extra></extra>")
    elif eview == "Temps investi par action":
        ui.legend(ui.c("La part des jours", ui.ACCENT) + " où l'on tient une position sur chaque action.")
        share = (values > 0).mean() * 100
        fig.add_bar(x=STOCKS, y=share.values, marker_color=ui.ACCENT, hovertemplate="%{x} : %{y:.0f} % des jours<extra></extra>")
    else:
        ui.legend(ui.c("La part des jours", ui.ACCENT) + " selon le nombre d'actions tenues le même jour.")
        counts = log["held_stocks"].value_counts(normalize=True).sort_index() * 100
        fig.add_bar(x=counts.index.astype(int), y=counts.values, marker_color=ui.ACCENT, hovertemplate="%{x} actions : %{y:.0f} % des jours<extra></extra>")
        fig.update_xaxes(title_text="actions tenues le même jour", dtick=1)
    fig.update_yaxes(ticksuffix=" %")
    ui.show(fig, k + "_exp_fig")
    held = log["held_stocks"]
    return [("part investie, en moyenne", num(100 * log["exposure"].mean(), 0, " %")), ("part investie, au plus", num(100 * log["exposure"].max(), 0, " %")),
            ("actions tenues, en moyenne", num(held.mean(), 1)), ("actions tenues, au plus", str(int(held.max()))),
            ("idle days a year", num(252 * (held == 0).mean(), 0)), ("jours sans position", pts(100 * (held == 0).mean(), 0, False))]


def view_costs(n, k):
    out, cl = n["out"], n["cl"]
    cview = ui.choice("vue", ["Compte avec et sans coûts", "Coûts payés cumulés"], k + "_cv")
    fig = ui.figure(ui.CHART)
    if cview == "Compte avec et sans coûts":
        ui.legend("Le compte en millions de dollars : " + ui.c("avec les coûts", ui.ACCENT) + ", " + ui.c("sans les coûts", ui.SOFT) + ".")
        for name, color, width in [("Sans frais ni glissement", ui.SOFT, 2), ("Frais + glissement", ui.ACCENT, 3)]:
            account = out["costs"][name]["log"]["account"] / 1e6
            fig.add_scatter(x=account.index, y=account, mode="lines", line=dict(color=color, width=width), hovertemplate=name + " %{y:.2f} M$<extra></extra>")
    else:
        ui.legend("Les coûts payés depuis le début, en millions de dollars : " + ui.c("frais IBKR", ui.LOSS) + " et " + ui.c("glissement", ui.SOFT_LOSS) + ".")
        for name, column, color in [("frais IBKR", "fees", ui.LOSS), ("glissement", "slippage", ui.SOFT_LOSS)]:
            fig.add_scatter(x=cl.index, y=cl[column].cumsum() / 1e6, stackgroup="one", mode="lines", line=dict(width=0.5, color=color), fillcolor=color, hovertemplate=name + " %{y:.2f} M$<extra></extra>")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(ticksuffix=" M$")
    ui.show(fig, k + "_cost_fig")
    with st.popover("Avec et sans chaque coût"):
        st.table(pd.DataFrame({name: {"Rendement %/an": a.performance(c["r"])["Rendement %/an"], "Sharpe": a.performance(c["r"])["Sharpe"],
                                          "Compte à la fin (M$)": c["log"]["account"].iloc[-1] / 1e6} for name, c in out["costs"].items()}).T.pipe(neat))
    trades = max(n["stats"]["Trades"], 1)
    return [("avg cost per trade", dollars(n["paid"] / trades)), ("coûts payés", dollars(n["paid"])),
            ("frais IBKR", dollars(cl["fees"].sum())), ("glissement", dollars(cl["slippage"].sum())),
            ("rendement / an", pts(n["perf"]["Rendement %/an"])), ("sans coûts", pts(n["perf_free"]["Rendement %/an"]))]


# une partie de résultats : les chiffres à gauche (2 colonnes), le graphique à droite, les boutons choisissent la vue
def results(n, k):
    left, right = st.columns([4, 7], gap="large")
    with right:
        view = ui.choice("vue", VIEWS, k + "_view")
        rows = {"Le compte": view_account, "Les trades": view_trades, "Une action": view_stock, "Exposition": view_exposure, "Coûts": view_costs}[view](n, k)
    with left:
        ui.kpis(rows, columns=2)


ui.setup()
(c0, c1), (t0, t1) = dates()["Calibration"], dates()["Test"]

# ---------------------------------------------------------------- 1. l'idée
with ui.section("open", 0):
    ui.h1("Swing")
    ui.p("On suit la tendance de 9 actions américaines avec les swings de Kaufman (<i>Trading Systems and Methods</i>, ch. 5). "
         "Un swing est un mouvement du prix plus grand qu'un filtre. Le filtre suit l'écart moyen entre le plus haut et le plus bas d'un jour sur les 20 derniers jours (ATR). "
         "Quand les grands swings font des sommets et des creux de plus en plus hauts, l'action est en tendance haussière : c'est le seul moment où on achète.")
    ui.html("<h3 style='margin-top:8px'>Le filtre :</h3>")
    st.latex(r"\text{grand filtre} = k \times \text{ATR}_{20} \times \text{prix}, \quad k = 5 \qquad \text{petit filtre} = \tfrac{1}{2}\ \text{grand filtre}")

# ---------------------------------------------------------------- 2. la règle et les périodes
with ui.section("rule", 4):
    ui.h2("La règle")
    ui.p("Les grands swings donnent la tendance, les petits swings donnent le stop loss. Achats seulement, payés avec le cash du compte, 1 % du compte risqué par lot.")
    ui.html('<div class="steps">'
            '<div class="step"><span class="t">tendance</span><span class="v">sommets et creux des grands swings de plus en plus hauts</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">achat</span><span class="v">le prix dépasse le plus haut de la veille</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">stop loss</span><span class="v">sous le dernier petit creux, il ne fait que monter</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">ajout</span><span class="v">un lot de plus après chaque nouveau petit creux</span></div><span class="arrow">→</span>'
            '<div class="step"><span class="t">sortie</span><span class="v">au stop loss seulement, pas de take profit</span></div></div>')
    ui.html("<h2 style='margin-top:24px'>Les périodes</h2>")
    ui.p("Les règles et k = 5 sont choisis sur la calibration. Le test applique la même règle, sans rien changer.")
    ui.html('<div class="bar">'
            '<div class="on" style="flex:8"><span class="n">Calibration</span><span class="d">{:%m/%Y} à {:%m/%Y}, 80 % des jours</span></div>'
            '<div class="t2" style="flex:2"><span class="n">Test</span><span class="d">{:%m/%Y} à {:%m/%Y}</span></div></div>'.format(c0, c1, t0, t1))

# ---------------------------------------------------------------- 3. la calibration
cal = numbers("Calibration")
with ui.section("calibration", 1):
    ui.h2("Calibration, {:%Y} à {:%Y}".format(c0, c1))
    ui.p("C'est ici que les règles et k = 5 ont été choisis. Le compte part de 10 M$. Idle days a year : les jours sans aucune position.")
    results(cal, "wc")

# ---------------------------------------------------------------- 4. ce qu'on a ajouté : le méta-labeling, et le choix de k
with ui.section("meta", 2):
    ui.h2("Le méta-labeling, et pourquoi k = 5")
    ui.p("Un second modèle (une régression logistique) lit chaque signal et écarte ceux qu'il pense perdants. "
         "Les résultats des autres parties sont <b>sans</b> lui, sauf avec le bouton « avec le méta-labeling ».")
    left, right = st.columns([4, 7], gap="large")
    with right:
        row = st.container(horizontal=True, gap="small")
        with row:
            mview = ui.choice("vue", ["Gagnants et perdants", "Probabilité et taux réel", "Poids des variables", "Choix de k"], "wm_view")
            mp = ui.choice("période", ["Calibration", "Test"], "wm_period") if mview != "Choix de k" else "Calibration"
        n = cal if mp == "Calibration" else numbers("Test")
        events, perf, perf_m = n["out"]["events"], n["perf"], n["perf_m"]
        if mview == "Choix de k":
            # k = 5 against a few other values, one barrier (the first of the teammate's list), on calibration only
            k_values, barrier = [3.0, 4.0, 5.0, 6.0, 7.0], (2, 1)
            metric = ui.choice("mesure", ["Sharpe", "Rendement %/an", "Drawdown max %"], "wk_metric")
            go_k = st.toggle("comparer k = 5 aux autres valeurs (calcul d'une minute environ)", key="wk_go")
            if go_k and k_values:
                table = k_table(tuple(k_values), *barrier)
                ui.legend(metric + " pour chaque k : " + ui.c("k = 5", ui.ACCENT) + ", " + ui.c("les autres valeurs", ui.SOFT) + ".")
                fig = ui.figure(ui.CHART)
                fig.add_bar(x=table.index, y=table[metric], marker_color=[ui.ACCENT if i == "k=5" else ui.SOFT for i in table.index], hovertemplate="%{x} : %{y:.2f}<extra></extra>")
                ui.show(fig, "wk_fig")
                with st.popover("Le tableau complet"):
                    st.table(neat(table))
            else:
                ui.card("Activez <b>comparer k = 5 aux autres valeurs</b>.")
        else:
            fig = ui.figure(ui.CHART)
            if mview == "Poids des variables":
                ui.legend("Le poids de chaque variable : " + ui.c("plus de gagnants", ui.ACCENT) + " ou " + ui.c("plus de perdants", ui.LOSS) + " quand la variable est haute.")
                names = {"risk %": "Risque du trade %", "big swing %": "Grand swing %", "big swing days": "Jours du grand swing", "Keltner changes 60": "Retournements Keltner (60 j)",
                         "pivot high %": "Écart au pivot haut %", "pivot low %": "Écart au pivot bas %", "ATR %": "ATR %", "return 20 days %": "Rendement 20 jours %"}
                w = n["out"]["weights"].rename(index=names).sort_values()
                fig.add_bar(x=w.values, y=w.index, orientation="h", marker_color=[ui.ACCENT if v > 0 else ui.LOSS for v in w.values], hovertemplate="%{y} : %{x:.3f}<extra></extra>")
            elif mview == "Probabilité et taux réel":
                ui.legend(ui.c("La part réelle de gagnants", ui.ACCENT) + " selon la probabilité annoncée. Un modèle juste suivrait " + ui.c("la diagonale", ui.GREY) + ".")
                curve = a.calibration_curve(events)
                lim = [min(curve.p_moyen.min(), curve.gagnants.min()) - 0.02, max(curve.p_moyen.max(), curve.gagnants.max()) + 0.02]
                fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=ui.GREY, dash="dash"), hoverinfo="skip")
                fig.add_scatter(x=curve.p_moyen, y=curve.gagnants, mode="lines+markers", line=dict(color=ui.ACCENT, width=3), marker=dict(size=10), hovertemplate="annoncé %{x:.2f}, réel %{y:.2f}<extra></extra>")
                fig.update_xaxes(title_text="probabilité de gain annoncée")
            else:
                ui.legend("La probabilité annoncée pour " + ui.c("les gagnants", ui.ACCENT) + " et " + ui.c("les perdants", ui.LOSS) + ". Plus les deux formes se séparent, plus le modèle est utile.")
                lab = events.dropna(subset=["win"])
                fig.add_histogram(x=lab.loc[lab.win == 0, "p"], marker_color=ui.LOSS, opacity=0.65, histnorm="probability", nbinsx=50)
                fig.add_histogram(x=lab.loc[lab.win == 1, "p"], marker_color=ui.ACCENT, opacity=0.65, histnorm="probability", nbinsx=50)
                fig.update_layout(barmode="overlay")
                fig.update_xaxes(title_text="probabilité annoncée")
            ui.show(fig, "wm_fig")
            with st.popover("Qualité hors échantillon, bloc par bloc"):
                st.table(neat(a.meta_blocks(events)))
    with left:
        whole = a.meta_blocks(events).iloc[-1]
        ui.kpis([("AUC (0,5 = hasard)", num(whole["AUC"], 3)), ("signaux gardés", pts(whole["Gardés %"], 0, False)),
                 ("gagnants gardés", pts(whole["Gagnants % gardés"], 0, False)), ("gagnants écartés", pts(whole["Gagnants % écartés"], 0, False)),
                 ("Sharpe sans", num(perf["Sharpe"])), ("Sharpe avec", num(perf_m["Sharpe"])),
                 ("total return sans", pts(perf["Rendement total %"], 0)), ("total return avec", pts(perf_m["Rendement total %"], 0)),
                 ("max drawdown sans", pts(perf["Drawdown max %"])), ("max drawdown avec", pts(perf_m["Drawdown max %"]))], columns=2)

# ---------------------------------------------------------------- 5. le test
test = numbers("Test")
with ui.section("test", 3):
    ui.h2("Test, {:%Y} à {:%Y}".format(t0, t1))
    ui.p("La même règle, avec k = 5, sans rien changer. Le compte repart de là où la calibration s'est arrêtée : "
         + num(test["log"]["account"].iloc[0] / 1e6, 1, " M$") + ".")
    results(test, "wt")

# ---------------------------------------------------------------- 6. ce qu'on en retient
with ui.section("says", closing=True):
    p, b, s = test["perf"], test["perf_bh"], test["stats"]
    ui.h2("Ce qu'on en retient")
    ui.reads(["Sur le test, le swing gagne " + pts(p["Rendement %/an"], 1, False) + " par an, le buy & hold " + pts(b["Rendement %/an"], 1, False) + ".",
              "Sa plus grande baisse est de " + pts(p["Drawdown max %"], 0) + ", contre " + pts(b["Drawdown max %"], 0) + " pour le buy & hold.",
              "Seulement " + pts(s["Gagnants %"], 0, False) + " des trades gagnent, et les 3 meilleurs apportent " + pts(s["Part des 3 meilleurs trades %"], 0, False) + " du gain."])
