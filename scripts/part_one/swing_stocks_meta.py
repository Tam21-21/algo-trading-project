# ici on ajoute du méta-labeling par dessus le portefeuille swing V3 des 9 actions, avec k = 5.
# sans argument le script travaille seulement sur la calibration, avec "test" il lance la période de test.

# d'où vient l'idée : Lopez de Prado, Advances in Financial Machine Learning (2018)
# chapitre 3, le méta-labeling : le modèle primaire (nos règles V3) choisit le sens et le moment, et un deuxième modèle dit seulement
# combien miser sur chaque signal
# chapitre 4, le poids des exemples : une étiquette qui se chevauche avec beaucoup d'autres compte moins (l'unicité moyenne)
# chapitre 7, la validation croisée purgée avec un embargo d'environ 1% des jours

# les choix qu'on a faits ensemble le 17/11/2026 :
# le modèle : une régression logistique (un poids par variable, c'est facile à lire), avec les variables mises à la même échelle
# les variables : 8, toutes connues au moment de passer l'ordre (les prix jusqu'à la clôture d'hier, plus le prix d'entrée) :
# risk %, c'est (entrée - stop) / entrée
# big swing %, la clôture d'hier par rapport au dernier point du grand swing (le creux si le grand swing monte)
# big swing days, le nombre de jours de bourse depuis que ce point du grand swing est confirmé
# Keltner changes 60, combien de fois la minor trend de Keltner a changé de sens sur les 60 derniers jours (pour voir si le marché est haché)
# pivot high %, la clôture d'hier par rapport au dernier pivot haut sur 5 jours (Kaufman, les pivot points)
# pivot low %, la clôture d'hier par rapport au dernier pivot bas sur 5 jours
# ATR %, l'average true range sur 20 jours en % du prix
# return 20 days %, le rendement sur 20 jours
# l'étiquette : 1 si le signal, tradé tout seul avec le stop de la V3, gagne de l'argent après les frais et les dividendes, sinon 0
# (les dividendes sont comptés comme dans le backtest du portefeuille : chaque date de détachement après le jour d'entrée, jusqu'au jour de sortie)
# l'utilisation : c'est un filtre. on prend un signal, avec le risque habituel de 1%, seulement si p est plus grand que p*,
# p* étant le taux de réussite qui fait juste rentrer dans ses frais, mesuré sur les blocs d'entraînement
# (nos gains font à peu près deux fois nos pertes, donc p* est autour de 1/3 et pas 1/2). sinon on saute le signal.
# le méta-modèle peut seulement enlever des trades, jamais les agrandir.
# on avait d'abord essayé puis abandonné la taille de mise du chapitre 10, 2 Phi(z) - 1 avec z = (p - p*) / sqrt(p (1 - p)).
# les probabilités restaient trop proches de p*, donc les mises étaient minuscules (exposition moyenne de 0,01 fois à l'époque),
# et on ne pouvait pas comparer avec la stratégie seule

# toutes les probabilités ici sont hors échantillon : chaque signal est prédit par un modèle qui ne l'a jamais vu,
# qui n'a vu aucun signal qui le chevauche (la purge) et aucun des signaux juste après son bloc (l'embargo)

# pour le lancer :
# .venv/bin/python scripts/part_one/swing_stocks_meta.py          la calibration (validation croisée purgée)
# .venv/bin/python scripts/part_one/swing_stocks_meta.py test     la période de test, à lancer une seule fois

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import swing_backtest as portfolio
import swing_results as res
from swing_rules import find_swings
from swing_stocks_choose_k import simulate_alone

K = 5
FOLDS = 5
EMBARGO_SHARE = 0.01           # l'embargo h vaut 1% des jours (chapitre 7 : "h = .01 T often suffices")
PIVOT_SIDE = 2                 # pivot sur 5 jours, donc 2 jours de chaque côté (Kaufman)
KELTNER_WINDOW = 60
COST_PER_SHARE = 2 * (portfolio.FEE_PER_SHARE + portfolio.SLIPPAGE_PER_SHARE)   # aller et retour, on ignore le frais minimum
FEATURES = ["risk %", "big swing %", "big swing days", "Keltner changes 60",
            "pivot high %", "pivot low %", "ATR %", "return 20 days %"]


# les variables, une action à la fois

# le dernier pivot sur 5 jours qu'on connaît à chaque clôture. un pivot au jour t n'est connu qu'au jour t + 2
def last_pivot(values, high):
    n, out, last = len(values), np.full(len(values), np.nan), np.nan
    for i in range(2 * PIVOT_SIDE, n):
        t = i - PIVOT_SIDE
        window = np.r_[values[t - PIVOT_SIDE:t], values[t + 1:t + PIVOT_SIDE + 1]]
        if (high and values[t] > window.max()) or (not high and values[t] < window.min()):
            last = values[t]
        out[i] = last
    return out


# la minor trend de Keltner : elle monte quand le plus haut dépasse celui d'hier, elle descend quand le plus bas casse celui d'hier
# (un jour qui fait les deux garde l'état d'avant). on renvoie 1 chaque jour où la minor trend change de sens
def keltner_changes(high, low):
    state, changes = 0, np.zeros(len(high))
    for i in range(1, len(high)):
        up, down = high[i] > high[i - 1], low[i] < low[i - 1]
        new = 1 if up and not down else -1 if down and not up else state
        changes[i] = state != 0 and new != state
        state = new
    return changes


# les variables connues à chaque clôture (le jour d'entrée lit la ligne de la veille)
def daily_variables(df):
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    big = find_swings(df, K)
    point = np.where(big["going_up"].values == 1, big["last_low"].values, big["last_high"].values)
    new_point = (big["last_low"].diff().fillna(0) != 0) | (big["last_high"].diff().fillna(0) != 0)
    days_since = new_point.groupby(new_point.cumsum()).cumcount().values
    return pd.DataFrame({
        "big swing %": 100 * (c / point - 1),
        "big swing days": days_since,
        "Keltner changes 60": pd.Series(keltner_changes(h, l)).rolling(KELTNER_WINDOW).sum().values,
        "pivot high %": 100 * (c / last_pivot(h, True) - 1),
        "pivot low %": 100 * (c / last_pivot(l, False) - 1),
        "ATR %": 100 * df["atr_pct"].values,
        "return 20 days %": 100 * (c / np.r_[np.full(20, np.nan), c[:-20]] - 1),
    }, index=df.index)


# une ligne par signal d'achat de chaque action : les dates, l'étiquette, le poids et les 8 variables
def build_events(data):
    rows = []
    for name, df in data.items():
        sim = simulate_alone(df, K)
        variables = daily_variables(df).values
        closed = sim.dropna()
        uniq = {}
        if len(closed):
            spans = [(int(a), int(b)) for a, b in zip(closed.start, closed.end)]
            alive = np.zeros(len(df))
            for a, b in spans:
                alive[a:b + 1] += 1
            uniq = {a: np.mean(1 / alive[a:b + 1]) for a, b in spans}
        factor, dividend = df["price_factor"].values, df["dividend"].values
        for ev in sim.itertuples():
            i = int(ev.start)
            real_entry = ev.entry * factor[i]
            # les dividendes des dates de détachement après le jour d'entrée, jusqu'au jour de sortie (actions qu'on avait la veille)
            paid = dividend[i + 1:int(ev.end) + 1].sum() if not np.isnan(ev.end) else 0.0
            net = (ev.exit - ev.entry + paid) / ev.entry - COST_PER_SHARE / real_entry
            risk = (ev.entry - ev.stop) / ev.entry
            rows.append({"stock": name, "entry_day": df.index[i],
                         "exit_day": df.index[int(ev.end)] if not np.isnan(ev.end) else pd.NaT,
                         "R": net / risk, "win": float(net > 0) if not np.isnan(net) else np.nan,
                         "weight": uniq.get(i, np.nan), "risk %": 100 * risk,
                         **dict(zip(FEATURES[1:], variables[i - 1]))})
    return pd.DataFrame(rows).sort_values("entry_day", ignore_index=True)


# la validation croisée purgée

# le taux de réussite à partir duquel un signal rapporte autant qu'il coûte : pertes / (gains + pertes), en R
def break_even(train):
    win_r, loss_r = train.loc[train.win == 1, "R"].mean(), train.loc[train.win == 0, "R"].mean()
    return -loss_r / (win_r - loss_r)


# 1 = on prend le signal avec la taille habituelle, 0 = on le saute
def take(p, p_star):
    return np.where(p > p_star, 1.0, 0.0)


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# la probabilité hors échantillon et la décision prendre ou sauter pour chaque signal (5 blocs de temps, purge et embargo)
def purged_predictions(events, days):
    embargo = pd.Timedelta(days=int(EMBARGO_SHARE * len(days) * 365.25 / 252))
    edges = [days[int(len(days) * f / FOLDS)] for f in range(FOLDS)] + [days[-1] + pd.Timedelta(days=1)]
    events = events.copy()
    events["fold"], events["p"], events["p*"], events["size"] = -1, np.nan, np.nan, np.nan
    labeled = events.dropna(subset=["win"])
    for f in range(FOLDS):
        in_fold = (events.entry_day >= edges[f]) & (events.entry_day < edges[f + 1])
        test = events[in_fold]
        block_start = test.entry_day.min()
        block_end = test.exit_day.fillna(days[-1]).max() + embargo          # les étiquettes du bloc, plus l'embargo
        overlaps = (labeled.exit_day >= block_start) & (labeled.entry_day <= block_end)
        train = labeled[~overlaps]
        model = new_model().fit(train[FEATURES], train.win, logisticregression__sample_weight=train.weight)
        p = model.predict_proba(test[FEATURES])[:, 1]
        p_star = break_even(train)
        events.loc[in_fold, ["fold", "p", "p*"]] = np.c_[np.full(len(test), f), p, np.full(len(test), p_star)]
        events.loc[in_fold, "size"] = take(p, p_star)
    return events


# l'affichage

def show(title, table):
    print(f"\n{title}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(table).round(3).to_string())


# la qualité du modèle bloc par bloc, puis sur tout
def classification_table(events):
    lab = events.dropna(subset=["win"])
    taken, skipped = lab[lab["size"] > 0], lab[lab["size"] == 0]
    rows = {}
    for f in range(FOLDS):
        x = lab[lab.fold == f]
        rows[f"block {f + 1} ({x.entry_day.min().year}-{x.entry_day.max().year})"] = {
            "signals": len(x), "AUC": roc_auc_score(x.win, x.p), "p*": x["p*"].iloc[0],
            "kept %": 100 * (x["size"] > 0).mean(), "win % kept": 100 * x.loc[x["size"] > 0, "win"].mean(),
            "win % skipped": 100 * x.loc[x["size"] == 0, "win"].mean(),
            "avg R kept": x.loc[x["size"] > 0, "R"].mean(), "avg R skipped": x.loc[x["size"] == 0, "R"].mean()}
    rows["ALL"] = {"signals": len(lab), "AUC": roc_auc_score(lab.win, lab.p), "p*": np.nan,
                   "kept %": 100 * len(taken) / len(lab), "win % kept": 100 * taken.win.mean(),
                   "win % skipped": 100 * skipped.win.mean(), "avg R kept": taken.R.mean(),
                   "avg R skipped": skipped.R.mean()}
    return pd.DataFrame(rows).T


# {action: 1 ou 0 par jour} pour le backtest du portefeuille (0 les jours sans signal)
def sizes_from(events, data):
    return {s: events[events.stock == s].set_index("entry_day")["size"].reindex(data[s].index).fillna(0.0)
            for s in portfolio.STOCKS}


# les décisions sur toute la période. avant le test ce sont celles de la validation croisée purgée.
# pendant le test on utilise un seul modèle, entraîné sur les signaux de la calibration dont le trade s'est fini avant le premier jour du test
# (c'est la purge à la frontière)
def test_decisions(calibration, data, first_test_day):
    cal_days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in calibration.values()))))
    before = purged_predictions(build_events(calibration), cal_days)
    events = build_events(data)
    train = events[(events.exit_day < first_test_day) & events.win.notna()]
    model = new_model().fit(train[FEATURES], train.win, logisticregression__sample_weight=train.weight)
    p_star = break_even(train)
    test = events[events.entry_day >= first_test_day].copy()
    test["p"] = model.predict_proba(test[FEATURES])[:, 1]
    test["p*"] = p_star
    test["size"] = take(test.p, p_star)
    return before, test, train


# la période de test, à lancer une seule fois. les positions ouvertes le premier jour du test viennent des mêmes règles
def run_test():
    calibration, first_test_day = portfolio.load_stocks("calibration")
    data, _ = portfolio.load_stocks("full")
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    start, end = first_test_day, days[-1]
    print(f"TEST period {start.date()} to {end.date()}, k = {K}, model trained on the calibration only\n")

    before, test, train = test_decisions(calibration, data, first_test_day)
    p_star = test["p*"].iloc[0]
    print(f"Training: {len(train)} calibration signals closed before {first_test_day.date()}, p* = {p_star:.3f}")

    lab = test.dropna(subset=["win"])
    kept, skipped = lab[lab["size"] > 0], lab[lab["size"] == 0]
    show("1. Test signals (closed before the end)", pd.Series({
        "signals": len(lab), "winners %": 100 * lab.win.mean(), "AUC": roc_auc_score(lab.win, lab.p),
        "kept %": 100 * len(kept) / len(lab), "win % kept": 100 * kept.win.mean(),
        "win % skipped": 100 * skipped.win.mean(), "avg R kept": kept.R.mean(), "avg R skipped": skipped.R.mean()}))

    sizes = sizes_from(pd.concat([before[["stock", "entry_day", "size"]], test[["stock", "entry_day", "size"]]]), data)
    rows, years = {}, {}
    for label, size in [("k=5 alone", None), ("k=5 + meta-labeling", sizes)]:
        pnl, lots, log, _ = portfolio.backtest(data, K, size)
        r = res.results(pnl, lots, log, start, end)
        rows[label] = {x: r[x] for x in ["return %/yr", "vol %", "sharpe", "max drawdown %", "worst year %",
                                         "trades/yr", "lots bought/yr", "win %", "avg exposure x"]}
        test_r = res.daily_returns(pnl, log)
        test_r = test_r[test_r.index >= start]
        years[label] = 100 * test_r.groupby(test_r.index.year).apply(res.compound)
    rows["buy & hold 9 stocks"] = res.buy_and_hold(data, start, end)
    bh = pd.DataFrame({s: df["adj_close"].pct_change() for s, df in data.items()}).mean(axis=1)
    bh = bh[bh.index >= start]
    years["buy & hold 9 stocks"] = 100 * bh.groupby(bh.index.year).apply(res.compound)
    show("2. Portfolio backtest, test period", pd.DataFrame(rows))
    show("3. Result by year, %", pd.DataFrame(years).T)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "test":
        run_test()
        return
    data, first_test_day = portfolio.load_stocks("calibration")
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    start, end = days[0], days[-1]
    print(f"CALIBRATION period {start.date()} to {end.date()} (test period starts {first_test_day.date()}, not used)")

    events = purged_predictions(build_events(data), days)
    lab = events.dropna(subset=["win"])
    print(f"\nSignals: {len(events)} ({len(lab)} with a label), winners {100 * lab.win.mean():.1f}%, "
          f"average result {lab.R.mean():.3f} R, missing variables: {int(events[FEATURES].isna().any(axis=1).sum())}")

    show("1. Out-of-sample classification, by time block (purged, embargo)", classification_table(events))

    # on compare la stratégie seule et la stratégie filtrée par le méta-modèle, dans le même portefeuille
    sizes = sizes_from(events, data)
    rows = {}
    for label, size in [("k=5 alone", None), ("k=5 + meta-labeling", sizes)]:
        pnl, lots, log, _ = portfolio.backtest(data, K, size)
        r = res.results(pnl, lots, log, start, end)
        rows[label] = {x: r[x] for x in ["return %/yr", "vol %", "sharpe", "max drawdown %", "worst year %",
                                         "trades/yr", "lots bought/yr", "win %", "avg exposure x"]}
    rows["buy & hold 9 stocks"] = res.buy_and_hold(data, start, end)
    show("2. Portfolio backtest, calibration (take / skip decisions out of sample)", pd.DataFrame(rows))

    # ce modèle là sert juste à lire les poids, les décisions au dessus viennent des modèles hors échantillon
    final = new_model().fit(lab[FEATURES], lab.win, logisticregression__sample_weight=lab.weight)
    coef = final.named_steps["logisticregression"].coef_[0]
    show("3. Weights of a model fitted on the whole calibration (variables standardised; > 0 = more wins)",
         pd.Series(coef, index=FEATURES, name="weight").sort_values())


if __name__ == "__main__":
    main()
