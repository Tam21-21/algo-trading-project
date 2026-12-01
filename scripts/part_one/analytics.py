# ici on fait tous les calculs de la page Swing de l'app (streamlit_plot/part_one.py), comme ça la page ne s'occupe que de l'affichage.

# on fait tourner le portefeuille swing des 9 actions avec les réglages choisis dans l'app, puis on mesure les résultats, le risque et les trades.
# on ne touche à aucune règle de la stratégie ici : on change juste les constantes des fichiers de la stratégie
# (scripts/part_one/swing_rules.py, swing_backtest.py, swing_stocks_choose_k.py et swing_stocks_meta.py)
# avant d'appeler leurs propres fonctions. avec les réglages par défaut, chaque chiffre est le même que celui des scripts.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swing_rules as rules             # noqa: E402  (les règles des swings : find_swings, find_uptrend)
import swing_backtest as stocks         # noqa: E402  (le moteur du portefeuille des 9 actions et ses réglages)
import swing_results as measures        # noqa: E402  (les mesures : rendements, Sharpe, drawdown, trades)
import swing_stocks_choose_k as choose_k  # noqa: E402
import swing_stocks_meta as meta        # noqa: E402

ALL_STOCKS = ("XOM", "GE", "WMT", "KO", "PFE", "C", "CSCO", "T", "DUK")
PERIODS = ("Calibration", "Test", "Toute la période")

# les valeurs qu'on a décidées (dans les scripts et le plan), l'app démarre avec celles là
STOCK_DEFAULTS = {
    "stocks": ALL_STOCKS, "k": 5.0, "atr_days": 20, "small_share": 0.5, "stop_share": 0.5,
    "capital": 10_000_000, "risk": 0.01, "max_exposure": 1.0, "fee_per_share": 0.005, "fee_min": 1.0,
    "fee_max_share": 0.01, "slippage": 0.01, "dividends": True, "priority": "closest stop",
}


# les réglages

# on recopie les réglages de l'app dans les constantes des fichiers de la stratégie
def configure_stocks(s):
    rules.ATR_DAYS = stocks.ATR_DAYS = choose_k.ATR_DAYS = s["atr_days"]
    stocks.STOCKS = list(s["stocks"])
    stocks.CAPITAL, stocks.RISK_PER_LOT, stocks.MAX_EXPOSURE = s["capital"], s["risk"], s["max_exposure"]
    stocks.FEE_PER_SHARE, stocks.FEE_MIN, stocks.FEE_MAX_SHARE = s["fee_per_share"], s["fee_min"], s["fee_max_share"]
    stocks.SLIPPAGE_PER_SHARE = s["slippage"]
    stocks.SMALL_FILTER_SHARE, stocks.STOP_OFFSET_SHARE = s["small_share"], s["stop_share"]
    stocks.DIVIDENDS, stocks.PRIORITY = s["dividends"], s["priority"]
    meta.K = s["k"]
    meta.COST_PER_SHARE = 2 * (s["fee_per_share"] + s["slippage"])


# le premier et le dernier jour de la période choisie dans l'app
def period_bounds(period, days, first_test_day):
    if period == "Calibration":
        return days[0], first_test_day - pd.Timedelta(days=1)
    if period == "Test":
        return first_test_day, days[-1]
    return days[0], days[-1]


# on garde seulement les lignes entre start et end
def cut(x, start, end):
    return x[(x.index >= start) & (x.index <= end)]


# les backtests

# le backtest du portefeuille des 9 actions sur une période, tout seul et avec le filtre du méta-labeling.
# on relance aussi la stratégie sans frais, sans glissement et sans les deux pour l'onglet des coûts
def run_stocks(s, period):
    configure_stocks(s)
    calibration, first_test_day = stocks.load_stocks("calibration")
    data = calibration if period == "Calibration" else stocks.load_stocks("full")[0]
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    start, end = period_bounds(period, days, first_test_day)

    out = {"start": start, "end": end, "first_test_day": first_test_day, "data": data}
    pnl, lots, log, skipped = stocks.backtest(data, s["k"])
    out["base"] = {"r": cut(measures.daily_returns(pnl, log), start, end), "lots": lots, "log": cut(log, start, end),
                   "full_log": log, "skipped": skipped}

    prices = "adj_close" if s["dividends"] else "close"
    bh = pd.DataFrame({name: df[prices].pct_change() for name, df in data.items()}).mean(axis=1)
    out["bh"] = cut(bh, start, end).dropna()

    # les mêmes trades, avec les frais ou le glissement rendus chaque jour : on mesure l'effet des coûts seuls.
    # (relancer le backtest sans coûts donnerait d'autres trades, car le compte n'a plus la même taille)
    # le compte de chaque version part de la même valeur que le vrai compte au début de la période
    before = log["account"].shift(1).fillna(stocks.CAPITAL)
    first = before[before.index >= start].iloc[0]
    out["costs"] = {}
    for name, fees_back, slippage_back in [("Frais + glissement", False, False), ("Frais seuls", False, True),
                                           ("Glissement seul", True, False), ("Sans frais ni glissement", True, True)]:
        pnl_c = pnl + (log["fees"] if fees_back else 0) + (log["slippage"] if slippage_back else 0)
        r_c = cut(pnl_c / before, start, end)
        log_c = cut(log, start, end)[["fees", "slippage"]].copy()
        log_c["fees"] *= not fees_back
        log_c["slippage"] *= not slippage_back
        log_c["account"] = first * growth(r_c)
        out["costs"][name] = {"r": r_c, "log": log_c}

    if period == "Calibration":
        events = meta.purged_predictions(meta.build_events(data), days)
    else:
        before, test, _ = meta.test_decisions(calibration, data, first_test_day)
        events = pd.concat([before, test], ignore_index=True)
    pnl_m, lots_m, log_m, skipped_m = stocks.backtest(data, s["k"], meta.sizes_from(events, data))
    out["meta"] = {"r": cut(measures.daily_returns(pnl_m, log_m), start, end), "lots": lots_m,
                   "log": cut(log_m, start, end), "full_log": log_m, "skipped": skipped_m}
    out["events"] = events[(events.entry_day >= start) & (events.entry_day <= end)]
    out["weights"] = calibration_events_for_weights(calibration, s)
    return out


# les poids d'un modèle ajusté sur toute la calibration, juste pour les lire, ils ne servent pas aux décisions
def calibration_events_for_weights(calibration, s):
    events = meta.build_events(calibration).dropna(subset=["win"])
    model = meta.new_model().fit(events[meta.FEATURES], events.win,
                                 logisticregression__sample_weight=events.weight)
    return pd.Series(model.named_steps["logisticregression"].coef_[0], index=meta.FEATURES)


# le premier et le dernier jour de bourse de la calibration et du test (les 9 actions ensemble), pour le bandeau en haut de l'app
def period_dates():
    data, first_test_day = stocks.load_stocks("full")
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    return {"Calibration": (days[0], days[days < first_test_day][-1]), "Test": (first_test_day, days[-1])}


# les parties 1 à 3 de swing_stocks_choose_k.py, pour les k choisis et un seul étalon de triple barrière
def run_choose_k(s, k_values, up, down):
    configure_stocks(s)
    data, _ = stocks.load_stocks("calibration")
    days = sorted(set().union(*(df.index for df in data.values())))
    truth = {name: choose_k.good_days(df, up, down) for name, df in data.items()}
    rows = {}
    for k in k_values:
        pnl, lots, log, _ = stocks.backtest(data, k)
        r = measures.results(pnl, lots, log, days[0], days[-1])
        ind = choose_k.independent_examples(data, k)
        rec = choose_k.recall_precision(data, k, truth)
        rows[f"k={k:g}"] = {"Sharpe": r["sharpe"], "Rendement %/an": r["return %/yr"],
                            "Drawdown max %": r["max drawdown %"], "Trades/an": r["trades/yr"],
                            "Exemples indépendants": ind["INDEPENDENT EXAMPLES"],
                            "Variables max": ind["max variables (10 per rarer case)"],
                            "Corrélation ρ": ind["label correlation rho"],
                            "Rappel %": rec["recall %"], "Précision %": rec["precision %"], "F1 %": rec["F1 %"]}
    return pd.DataFrame(rows).T


# les mesures

# un trade c'est tous les lots d'une action vendus ensemble par le même stop (on garde seulement les trades fermés pendant la période).
# "net %" c'est le résultat en % de la valeur du compte à la clôture avant son premier achat
def trades_of(lots, start, end, log):
    lots = lots[(lots["exit_day"] >= start) & (lots["exit_day"] <= end)]
    if lots.empty:
        return pd.DataFrame(columns=["stock", "entry_day", "exit_day", "lots", "net", "days", "net %"])
    t = measures.trades_of(lots, log).rename(columns={"net_pct": "net %"})
    return t.sort_values("exit_day", ignore_index=True)


# la valeur du compte en multiple de sa valeur de départ, gains réinvestis : (1 + r1) fois (1 + r2) etc.
def growth(r):
    return (1 + r).cumprod()


# la baisse de la valeur du compte depuis son dernier sommet, en part de ce sommet
def drawdown(r):
    wealth = growth(r)
    return wealth / wealth.cummax().clip(lower=1) - 1


# le plus long moment passé sous le dernier sommet, en jours calendaires
def longest_drawdown_days(r):
    dd = drawdown(r)
    under, longest, start = dd < 0, 0, None
    for day, is_under in under.items():
        if is_under and start is None:
            start = day
        if not is_under and start is not None:
            longest, start = max(longest, (day - start).days), None
    if start is not None:
        longest = max(longest, (r.index[-1] - start).days)
    return longest


# toutes les mesures de rendement et de risque d'une série de rendements quotidiens (gain du jour / valeur du compte la veille)
def performance(r, benchmark=None):
    years = (r.index[-1] - r.index[0]).days / 365.25
    downside = r[r < 0].std() * np.sqrt(252)
    monthly = r.groupby([r.index.year, r.index.month]).apply(measures.compound)
    yearly = r.groupby(r.index.year).apply(measures.compound)
    var95 = r.quantile(0.05)
    per_year = (1 + measures.compound(r)) ** (1 / years) - 1
    out = {
        "Rendement %/an": 100 * per_year,
        "Rendement total %": 100 * measures.compound(r),
        "Volatilité %": 100 * r.std() * np.sqrt(252),
        "Sharpe": r.mean() / r.std() * np.sqrt(252),
        "Sortino": r.mean() * 252 / downside,
        "Drawdown max %": 100 * drawdown(r).min(),
        "Calmar": per_year / abs(drawdown(r).min()),
        "Plus long drawdown (jours)": longest_drawdown_days(r),
        "VaR 95 % (1 jour) %": 100 * var95,
        "CVaR 95 % (1 jour) %": 100 * r[r <= var95].mean(),
        "Pire jour %": 100 * r.min(),
        "Meilleur jour %": 100 * r.max(),
        "Pire mois %": 100 * monthly.min(),
        "Pire année %": 100 * yearly.min(),
        "Mois positifs %": 100 * (monthly > 0).mean(),
        "Asymétrie (skew)": r.skew(),
        "Kurtosis": r.kurt(),
    }
    # quand on donne le buy and hold, on ajoute la corrélation et le bêta par rapport à lui
    if benchmark is not None:
        both = pd.concat([r, benchmark], axis=1).dropna()
        out["Corrélation au buy & hold"] = both.corr().iloc[0, 1]
        out["Bêta au buy & hold"] = both.cov().iloc[0, 1] / both.iloc[:, 1].var()
    return out


# les statistiques des trades, à partir de leur résultat en % du compte
def trade_stats(trades, years):
    if trades.empty:
        return {}
    pct = trades["net %"]
    wins, losses = pct[pct > 0], pct[pct <= 0]
    streak = longest = 0
    for x in pct:
        streak = streak + 1 if x <= 0 else 0
        longest = max(longest, streak)
    top3 = pct.nlargest(3).sum()
    return {
        "Trades": len(trades),
        "Trades/an": len(trades) / years,
        "Gagnants %": 100 * len(wins) / len(pct),
        "Gain moyen % compte": wins.mean() if len(wins) else 0.0,
        "Perte moyenne % compte": losses.mean() if len(losses) else 0.0,
        "Ratio gain / perte": wins.mean() / abs(losses.mean()) if len(wins) and len(losses) else np.nan,
        "Profit factor": wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan,
        "Espérance par trade %": pct.mean(),
        "Pertes consécutives max": longest,
        "Durée médiane (jours)": trades["days"].median(),
        "Part des 3 meilleurs trades %": 100 * top3 / pct.sum() if pct.sum() > 0 else np.nan,
    }


# le gain de chaque mois (une ligne par année, une colonne par mois) et de chaque année, pour la carte des mois
def monthly_table(r):
    m = r.groupby([r.index.year, r.index.month]).apply(measures.compound).unstack() * 100
    m.columns = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"][:len(m.columns)] \
        if len(m.columns) == 12 else [f"M{c}" for c in m.columns]
    m["Année"] = r.groupby(r.index.year).apply(measures.compound) * 100
    return m


# le Sharpe calculé sur une fenêtre qui glisse (252 jours, à peu près un an)
def rolling_sharpe(r, window=252):
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(252)


# la qualité hors échantillon du méta-modèle, bloc par bloc (les blocs de la calibration) ou sur toute la période
def meta_blocks(events):
    from sklearn.metrics import roc_auc_score
    lab = events.dropna(subset=["win"])
    groups = [(f"Bloc {int(f) + 1}", lab[lab.fold == f]) for f in sorted(lab.fold.dropna().unique()) if f >= 0] \
        if "fold" in lab and (lab.fold >= 0).any() else []
    groups.append(("Toute la période", lab))
    rows = {}
    for name, x in groups:
        if len(x) < 10 or x.win.nunique() < 2:
            continue
        kept, skipped = x[x["size"] > 0], x[x["size"] == 0]
        rows[f"{name} ({x.entry_day.min().year}-{x.entry_day.max().year})"] = {
            "Signaux": len(x), "AUC": roc_auc_score(x.win, x.p), "Gardés %": 100 * len(kept) / len(x),
            "Gagnants % gardés": 100 * kept.win.mean(), "Gagnants % écartés": 100 * skipped.win.mean(),
            "R moyen gardés": kept.R.mean(), "R moyen écartés": skipped.R.mean()}
    return pd.DataFrame(rows).T


# on range les signaux en groupes selon leur probabilité annoncée, et on compare avec la vraie part de gagnants de chaque groupe
def calibration_curve(events, bins=8):
    lab = events.dropna(subset=["win"])
    q = pd.qcut(lab.p, bins, duplicates="drop")
    return lab.groupby(q, observed=True).agg(p_moyen=("p", "mean"), gagnants=("win", "mean"), n=("win", "size"))
