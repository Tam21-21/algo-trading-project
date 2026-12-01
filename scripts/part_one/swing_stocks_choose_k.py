# ici on justifie pourquoi on a pris k = 5 pour le portefeuille des 9 actions. on travaille seulement sur la calibration, on ne lit jamais la période de test.

# on calcule trois mesures pour k = 3, 4, 5, toutes avec les mêmes règles V3 (scripts/part_one/swing_rules.py et swing_backtest.py) :

# 1. le backtest du portefeuille (scripts/part_one/swing_backtest.py) : rendement, Sharpe, drawdown

# 2. le nombre d'exemples indépendants qu'on aurait pour le méta-labeling.
# on simule chaque signal d'achat tout seul (pas de portefeuille, pas de plafond) : on achète au signal, le stop va sous le dernier
# petit creux moins p/2, on le remonte à chaque nouveau petit creux et on sort quand il est touché. l'étiquette dure de l'entrée à la sortie.
# pour une action, l'unicité d'une étiquette c'est la moyenne de 1 / (nombre d'étiquettes de cette action encore ouvertes ce jour là)
# sur toute sa durée, et la somme des unicités donne le nombre d'exemples indépendants de l'action
# (Lopez de Prado, Advances in Financial Machine Learning, chapitre 4, l'unicité moyenne).
# entre les actions : rho c'est la corrélation moyenne des étiquettes (gagné = 1, perdu = 0) de deux actions qui démarrent le même jour.
# 9 actions avec une même corrélation rho valent comme n_eff = 9 / (1 + 8 rho) actions indépendantes
# (c'est la variance d'une moyenne d'éléments corrélés pareil, l'effet de plan de Kish 1 + (m - 1) rho).
# à la fin, exemples indépendants = la somme sur les actions fois n_eff / 9

# 3. le rappel, la précision et le F1 de chaque k quand on s'en sert comme modèle primaire du méta-labeling
# (Lopez de Prado chapitre 3 : le modèle primaire doit avoir un bon rappel). pour comparer les k on prend le même étalon pour tous,
# une triple barrière : chaque jour on achète au prix d'entrée de la V3, max(open, plus haut d'hier), et le jour est une bonne occasion
# si le prix touche entrée + UP fois ATR avant entrée - DOWN fois ATR dans les 60 jours de bourse. l'ATR est celui de la veille.
# le jour de l'entrée on teste la barrière du bas avec le plus bas et celle du haut seulement avec la clôture
# (on ne sait pas si le plus haut est arrivé après l'entrée), c'est un choix prudent. si les deux sont touchées le même jour plus tard, c'est perdu.
# UP et DOWN sont choisis au hasard, donc on teste quatre couples.
# rappel = bons jours avec un signal / tous les bons jours, précision = bons jours avec un signal / jours avec un signal

# pour le lancer : .venv/bin/python scripts/part_one/swing_stocks_choose_k.py

import numpy as np
import pandas as pd

import swing_backtest as portfolio
import swing_results as res
from swing_rules import ATR_DAYS, find_swings, find_uptrend

K_VALUES = [3, 4, 5]
BARRIERS = [(2, 1), (3, 1.5), (4, 2), (6, 3)]   # (UP, DOWN) en ATR
HORIZON = 60                                      # en jours de bourse, pour la triple barrière
CASES_PER_VARIABLE = 10                           # règle d'usage pour un modèle logistique (Peduzzi et al., 1996)


# les signaux, une action à la fois

# les jours où la V3 donne un signal d'achat, avec le prix d'entrée et le premier stop, plus ce qu'il faut pour le remonter
def signals(df, k):
    big, small = find_swings(df, k), find_swings(df, k * portfolio.SMALL_FILTER_SHARE)
    uptrend = find_uptrend(df, big)
    o, h = df["open"].values, df["high"].values
    p, last_low = small["filter"].values, small["last_low"].values
    latest_low = np.where(small["going_up"].values == 1, last_low, small["running_low"].values)
    fire = np.zeros(len(df), dtype=bool)
    entry, stop = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for i in range(1, len(df)):
        if uptrend[i - 1] and h[i] > h[i - 1]:
            entry[i] = max(o[i], h[i - 1])
            stop[i] = latest_low[i - 1] - portfolio.STOP_OFFSET_SHARE * p[i - 1]
            fire[i] = stop[i] < entry[i]
    return fire, entry, stop, p, last_low


# chaque signal d'achat simulé tout seul avec le stop de la V3. une ligne par signal :
# start et end sont les numéros de ligne du jour d'entrée et du jour de sortie (end vaut NaN si c'est encore ouvert le dernier jour),
# entry, stop (le premier stop) et exit (NaN si c'est encore ouvert), le tout en prix ajustés
def simulate_alone(df, k):
    fire, entry, first_stop, p, last_low = signals(df, k)
    o, l = df["open"].values, df["low"].values
    rows = []
    for i in np.flatnonzero(fire):
        stop, j, exit_price = first_stop[i], i, np.nan
        if l[i] <= stop:                                   # stoppé le jour même
            exit_price = stop
        while np.isnan(exit_price):
            if last_low[j] != last_low[j - 1] and not np.isnan(last_low[j]):
                stop = max(stop, last_low[j] - portfolio.STOP_OFFSET_SHARE * p[j])   # on le remonte à chaque nouveau petit creux
            j += 1
            if j >= len(df):
                break                                      # encore ouvert à la fin
            if o[j] <= stop or l[j] <= stop:
                exit_price = min(o[j], stop)
        rows.append({"start": i, "end": j if not np.isnan(exit_price) else np.nan,
                     "entry": entry[i], "stop": first_stop[i], "exit": exit_price})
    return pd.DataFrame(rows, columns=["start", "end", "entry", "stop", "exit"])


# (ligne d'entrée, ligne de sortie, gagné ou pas) pour les signaux fermés avant la fin
def labels(df, k):
    sim = simulate_alone(df, k).dropna()
    return [(int(a), int(b), x > e) for a, b, e, x in zip(sim.start, sim.end, sim.entry, sim.exit)]


# 2. les exemples indépendants

# la somme des unicités des étiquettes d'une action
def sum_of_uniqueness(spans, n_days):
    alive = np.zeros(n_days)
    for a, b in spans:
        alive[a:b + 1] += 1
    return sum(np.mean(1 / alive[a:b + 1]) for a, b in spans)


# on fait la somme des unicités action par action, puis on corrige avec la corrélation rho entre les actions
def independent_examples(data, k):
    per_stock, win_series = 0.0, {}
    for name, df in data.items():
        lab = labels(df, k)
        per_stock += sum_of_uniqueness([(a, b) for a, b, _ in lab], len(df))
        win_series[name] = pd.Series({df.index[a]: float(win) for a, _, win in lab})
    corr = pd.DataFrame(win_series).corr(min_periods=50).values
    rho = corr[~np.eye(len(data), dtype=bool)].mean()
    n_eff = len(data) / (1 + (len(data) - 1) * rho)
    n_labels = sum(len(s) for s in win_series.values())
    win_share = np.mean([w for s in win_series.values() for w in s.values])
    independent = per_stock * n_eff / len(data)
    return {"labels": n_labels, "win %": 100 * win_share, "sum of uniqueness (per stock)": per_stock,
            "label correlation rho": rho, "independent stocks": n_eff, "INDEPENDENT EXAMPLES": independent,
            "max variables (10 per rarer case)": independent * min(win_share, 1 - win_share) / CASES_PER_VARIABLE}


# 3. rappel, précision et F1

# la triple barrière sur chaque jour : 1 si on touche +up ATR avant -down ATR dans les HORIZON jours, sinon 0
def good_days(df, up, down):
    o, h, l, c, atr = (df[x].values for x in ["open", "high", "low", "close", "atr_pct"])
    good = np.full(len(df), np.nan)
    for i in range(ATR_DAYS + 2, len(df) - HORIZON):
        entry = max(o[i], h[i - 1])
        size = atr[i - 1] * c[i - 1]
        top, bottom = entry + up * size, entry - down * size
        good[i] = 0
        if l[i] <= bottom:
            continue
        if c[i] >= top:
            good[i] = 1
            continue
        for j in range(i + 1, i + HORIZON + 1):
            if l[j] <= bottom:
                break
            if h[j] >= top:
                good[i] = 1
                break
    return good


# on compare les jours où k donne un signal avec les bons jours de la triple barrière
def recall_precision(data, k, truth):
    hit = missed = false_alarm = 0
    for name, df in data.items():
        fire = signals(df, k)[0]
        known = ~np.isnan(truth[name])
        good = known & (truth[name] == 1)
        hit += np.sum(fire & good)
        missed += np.sum(~fire & good)
        false_alarm += np.sum(fire & known & (truth[name] == 0))
    recall, precision = hit / (hit + missed), hit / (hit + false_alarm)
    return {"signal days": hit + false_alarm, "recall %": 100 * recall, "precision %": 100 * precision,
            "F1 %": 200 * recall * precision / (recall + precision)}


# l'affichage

def show(title, table):
    print(f"\n{title}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(table).round(2).to_string())


def main():
    data, first_test_day = portfolio.load_stocks("calibration")
    days = sorted(set().union(*(df.index for df in data.values())))
    start, end = days[0], days[-1]
    print(f"CALIBRATION period {start.date()} to {end.date()} (test period starts {first_test_day.date()}, not used)")

    backtest = {}
    for k in K_VALUES:
        pnl, lots, log, _ = portfolio.backtest(data, k)
        r = res.results(pnl, lots, log, start, end)
        backtest[f"k={k}"] = {x: r[x] for x in ["return %/yr", "sharpe", "max drawdown %", "trades/yr"]}
    show("1. Backtest of the portfolio", backtest)

    show("2. Independent examples for meta-labeling",
         {f"k={k}": independent_examples(data, k) for k in K_VALUES})

    rows = {}
    for up, down in BARRIERS:
        truth = {name: good_days(df, up, down) for name, df in data.items()}
        share = 100 * np.nanmean(np.concatenate(list(truth.values())))
        for k in K_VALUES:
            rows[(f"+{up} / -{down} ATR ({share:.1f}% good days)", f"k={k}")] = recall_precision(data, k, truth)
    show("3. The primary model: recall, precision, F1 (triple barrier, 60 days)", pd.DataFrame(rows).T)


if __name__ == "__main__":
    main()
