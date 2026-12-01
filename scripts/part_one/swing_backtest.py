# ici c'est le moteur du portefeuille des 9 actions, en barres daily : les réglages, la lecture des données, les coûts et le backtest.

# les règles des swings et de la tendance sont dans swing_rules.py (Kaufman chapitre 5 : les swings, Livermore),
# l'entrée de Keltner, le stop, les ajouts et la sortie sont ici dans backtest.
# ce qui change parce qu'on a un portefeuille d'actions (décidé ensemble le 17/11/2026) :
# le capital : un seul compte pour les 9 actions, qui commence avec CAPITAL
# la taille : chaque lot risque 1% de la valeur du compte à son stop (le cash plus les positions à la clôture de la veille).
# on l'a changé le 18/11/2026, avant c'était 1% du capital de départ, qui ne bougeait jamais
# les rendements : le rendement du jour c'est le gain du jour divisé par la valeur du compte la veille, donc les gains sont réinvestis
# et la valeur du compte c'est CAPITAL fois (1 + r1) fois (1 + r2) etc.
# l'exposition : chaque achat est payé avec le cash du compte et le cash ne passe jamais sous 0, donc pas d'emprunt et pas d'intérêts.
# on l'a aussi changé le 18/11/2026, avant le plafond de 1 fois était calculé sur le capital de départ,
# et après les pertes de 2001-2002 ça permettait au compte d'emprunter sans le dire.
# dans le journal on mesure l'exposition par rapport à la vraie valeur du compte (le cash plus les positions)
# la priorité : quand plusieurs actions donnent un signal le même jour, celle qui a le stop le plus proche (en %) achète en premier
# les coûts, par ordre : IBKR Pro Fixed, 0,005 dollar par action, au moins 1 dollar et au plus 1% du montant, plus 1 cent par action de glissement
# les dividendes : on les reçoit à chaque date de détachement pour les actions qu'on avait à la clôture de la veille
# k : on l'a choisi à nouveau sur les actions, en testant k = 3, 4, 5 sur la calibration (les 80% premiers jours)
# la comparaison : le buy and hold des 9 actions à parts égales, dividendes compris, rééquilibré chaque jour

# les prix : les signaux utilisent les prix ajustés (pas de saut le jour d'un split). une position est gardée en "actions ajustées" q,
# sa valeur c'est q fois le prix ajusté, ce qui fait la même chose que le vrai nombre d'actions fois le vrai prix,
# avec le vrai nombre d'actions = q / price_factor

# les mesures (rendement, Sharpe, drawdown, trades) sont dans swing_results.py,
# et le script à lancer pour avoir les tableaux c'est swing_stocks.py
# on lit data/processed/stocks/<ACTION>.csv (construits par scripts/data/build_stocks_daily.py)

import math
from pathlib import Path

import numpy as np
import pandas as pd

from swing_rules import ATR_DAYS, find_swings, find_uptrend

PROJECT = Path(__file__).resolve().parents[2]  # on remonte de 2 dossiers pour arriver à la racine du projet
FOLDER = PROJECT / "data" / "processed" / "stocks"

STOCKS = ["XOM", "GE", "WMT", "KO", "PFE", "C", "CSCO", "T", "DUK"]
CALIBRATION_SHARE = 0.80
CAPITAL = 10_000_000           # la valeur du compte au départ
RISK_PER_LOT = 0.01            # chaque lot perd 1% de la valeur du compte si son stop est touché
MAX_EXPOSURE = 1.0             # les positions font au plus 1 fois la valeur du compte à l'achat (1 = tout le cash, jamais en dessous de 0)
FEE_PER_SHARE = 0.005          # IBKR Pro Fixed, actions américaines
FEE_MIN = 1.00                 # par ordre
FEE_MAX_SHARE = 0.01           # par ordre, 1% du montant
SLIPPAGE_PER_SHARE = 0.01      # 1 cent par action et par ordre
SMALL_FILTER_SHARE = 0.5       # petit filtre p = 0,5 fois le grand filtre P (la moitié de Livermore)
STOP_OFFSET_SHARE = 0.5        # stop = dernier petit creux moins 0,5 fois p
PRIORITY = "closest stop"      # ou "list order" : quel signal achète en premier quand il n'y a pas assez de place
DIVIDENDS = True               # on reçoit les dividendes aux dates de détachement


# lecture des données

# un tableau par action, plus le premier jour du test. avec 'calibration' on coupe chaque action avant ce jour
def load_stocks(period):
    data = {s: pd.read_csv(FOLDER / f"{s}.csv", parse_dates=["date"], index_col="date") for s in STOCKS}
    days = sorted(set().union(*(df.index for df in data.values())))
    first_test_day = days[int(len(days) * CALIBRATION_SHARE)]
    for s, df in data.items():
        if period == "calibration":
            df = df[df.index < first_test_day].copy()
        prev_close = df["close"].shift()
        true_range = np.maximum(df["high"], prev_close) - np.minimum(df["low"], prev_close)
        df["atr_pct"] = true_range.rolling(ATR_DAYS).mean() / df["close"]
        data[s] = df
    return data, first_test_day


# les frais IBKR d'un ordre : 0,005 dollar par action, au moins 1 dollar et au plus 1% du montant
def order_fee(real_shares, real_price):
    return min(max(FEE_PER_SHARE * real_shares, FEE_MIN), FEE_MAX_SHARE * real_shares * real_price)


# le glissement d'un ordre : 1 cent par action
def order_slippage(real_shares):
    return SLIPPAGE_PER_SHARE * real_shares


# le coût total d'un ordre, les frais plus le glissement
def order_cost(real_shares, real_price):
    return order_fee(real_shares, real_price) + order_slippage(real_shares)


# les signaux, une action à la fois

# tout ce dont le portefeuille a besoin pour une action, mis sur le calendrier commun (vide avant le premier jour de l'action)
def signals(df, k, days):
    big = find_swings(df, k)
    small = find_swings(df, k * SMALL_FILTER_SHARE)
    out = pd.DataFrame({
        "open": df["open"], "high": df["high"], "low": df["low"], "close": df["close"],
        "factor": df["price_factor"], "dividend": df["dividend"],
        "uptrend": find_uptrend(df, big),
        "p": small["filter"],
        "small_last_low": small["last_low"],
        "small_going_up": small["going_up"],
        "small_running_low": small["running_low"],
    }, index=df.index)
    out = out.reindex(days)
    out["uptrend"] = out["uptrend"].fillna(False).astype(bool)
    return {col: out[col].values for col in out.columns}


# le backtest

# ici on fait tourner le portefeuille. on renvoie le gain net de chaque jour en dollars, les lots et un journal jour par jour.
# size n'est pas obligatoire, c'est {action: série de multiplicateurs entre 0 et 1, par date}.
# le risque d'un lot acheté ce jour là devient RISK_PER_LOT fois le multiplicateur, et 0 veut dire qu'on saute le signal
# (c'est ce que le méta-labeling utilise)
def backtest(data, k, size=None):
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    sig = {s: signals(data[s], k, days) for s in STOCKS}
    pnl = np.zeros(len(days))
    stop_log = {s: np.full(len(days), np.nan) for s in STOCKS}   # le stop de chaque action à la clôture (prix ajusté)
    value_log = {s: np.zeros(len(days)) for s in STOCKS}         # ce qu'on a dans chaque action, en fois la valeur du compte
    exposure = np.zeros(len(days))       # la valeur de toutes les positions à la clôture, en fois la valeur du compte
    held_stocks = np.zeros(len(days))    # combien d'actions on a à la clôture
    cash_log = np.zeros(len(days))       # le cash du compte à la clôture, en dollars
    account_log = np.zeros(len(days))    # la valeur du compte à la clôture (cash plus positions), en dollars
    fee_log = np.zeros(len(days))        # les frais IBKR payés ce jour là, en dollars
    slippage_log = np.zeros(len(days))   # le glissement payé ce jour là, en dollars
    orders_log = np.zeros(len(days))     # le nombre d'ordres ce jour là (un par lot acheté ou vendu)
    cash = CAPITAL                       # le cash du compte, en dollars
    cash_log[0] = account_log[0] = CAPITAL
    skipped = 0                          # les signaux d'achat refusés parce qu'il n'y avait plus de cash
    lots = {s: [] for s in STOCKS}       # les lots ouverts : {"entry_day", "entry", "q", "net"}
    stop = {s: np.nan for s in STOCKS}
    can_add = {s: False for s in STOCKS}
    done = []

    # le coût d'un ordre, qu'on note aussi dans le journal. on passe par ici seulement quand l'ordre est vraiment passé
    def pay(i, real_shares, real_price):
        fee, slip = order_fee(real_shares, real_price), order_slippage(real_shares)
        fee_log[i] += fee
        slippage_log[i] += slip
        orders_log[i] += 1
        return fee + slip

    # on vend tous les lots d'une action au même prix, chaque lot repart de son prix de référence
    def sell_all(s, i, price, from_prices):
        nonlocal cash
        f = sig[s]["factor"][i]
        for lot, ref in zip(lots[s], from_prices):
            gain = lot["q"] * (price - ref)
            cost = pay(i, lot["q"] / f, price * f)
            cash += lot["q"] * price - cost                   # q fois le prix ajusté = le vrai nombre d'actions fois le vrai prix
            pnl[i] += gain - cost
            lot["net"] += gain - cost
            lot["exit_day"], lot["exit"] = days[i], price * f
            done.append(lot)
        lots[s] = []

    for i in range(1, len(days)):
        # 1. les positions qu'on a depuis hier : dividende, stop, gain du jour
        sold_today = set()
        for s in STOCKS:
            if not lots[s]:
                continue
            x = sig[s]
            div = x["dividend"][i]
            if DIVIDENDS and div > 0:
                for lot in lots[s]:
                    cash += lot["q"] * div
                    pnl[i] += lot["q"] * div
                    lot["net"] += lot["q"] * div
            if x["open"][i] <= stop[s] or x["low"][i] <= stop[s]:
                sell_all(s, i, min(x["open"][i], stop[s]), [x["close"][i - 1]] * len(lots[s]))
                sold_today.add(s)
                continue
            for lot in lots[s]:
                gain = lot["q"] * (x["close"][i] - x["close"][i - 1])
                pnl[i] += gain
                lot["net"] += gain

        # 2. les signaux d'achat du jour, le stop le plus proche passe en premier
        value_held = {s: sum(lot["q"] for lot in lots[s]) * sig[s]["close"][i - 1] if lots[s] else 0.0
                      for s in STOCKS}
        candidates = []
        for s in STOCKS:
            x = sig[s]
            if s in sold_today or np.isnan(x["high"][i]) or np.isnan(x["high"][i - 1]):
                continue                                      # pas de nouvel achat un jour de sortie
            if (lots[s] and not can_add[s]) or not x["uptrend"][i - 1] or x["high"][i] <= x["high"][i - 1]:
                continue
            entry = max(x["open"][i], x["high"][i - 1])
            if lots[s]:
                new_stop = stop[s]
            else:                                             # premier lot, le stop va sous le dernier petit creux
                latest_low = x["small_last_low"][i - 1] if x["small_going_up"][i - 1] else x["small_running_low"][i - 1]
                new_stop = latest_low - STOP_OFFSET_SHARE * x["p"][i - 1]
            if new_stop < entry:
                rank = (entry - new_stop) / entry if PRIORITY == "closest stop" else STOCKS.index(s)
                candidates.append((rank, s, entry, new_stop))

        for _, s, entry, new_stop in sorted(candidates):
            multiplier = 1.0 if size is None else size[s][days[i]]
            if multiplier <= 0:
                continue                                      # le méta-modèle a dit de sauter ce signal
            x = sig[s]
            f = x["factor"][i]
            real_entry = entry * f
            account_before = account_log[i - 1]               # la valeur du compte à la clôture d'hier, on la connaît déjà
            by_risk = math.floor(multiplier * RISK_PER_LOT * account_before / ((entry - new_stop) * f))
            account = cash + sum(value_held.values())         # les positions au prix d'hier (ou au prix d'entrée d'aujourd'hui)
            room = cash - (1 - MAX_EXPOSURE) * account        # ça fait juste le cash quand MAX_EXPOSURE = 1
            by_cash = math.floor(max(room, 0) / (real_entry + FEE_PER_SHARE + SLIPPAGE_PER_SHARE))
            shares = min(by_risk, by_cash)
            while shares > 0 and shares * real_entry + order_cost(shares, real_entry) > room:
                shares -= 1                                   # avec le frais minimum ça peut encore dépasser, donc une action de moins
            if shares < 1:
                skipped += 1                                  # plus de cash pour ce signal
                continue
            q = shares * f
            stop[s], can_add[s] = new_stop, False
            cost = pay(i, shares, real_entry)
            cash -= shares * real_entry + cost
            lots[s].append({"stock": s, "entry_day": days[i], "entry": real_entry, "q": q, "net": -cost,
                            "stop_pct": 100 * (entry - new_stop) / entry, "cut_by_cash": by_cash < by_risk,
                            "value_pct": 100 * shares * real_entry / account_before})
            pnl[i] -= cost
            value_held[s] = sum(lot["q"] for lot in lots[s]) * entry
            if x["low"][i] <= stop[s] and len(lots[s]) == 1:  # stoppé le jour même du premier achat
                sell_all(s, i, stop[s], [entry])
                value_held[s] = 0.0
                continue
            gain = q * (x["close"][i] - entry)
            pnl[i] += gain
            lots[s][-1]["net"] += gain

        # 3. en fin de journée on remonte le stop à chaque nouveau petit creux, et on remplit le journal
        for s in STOCKS:
            x = sig[s]
            if lots[s] and x["small_last_low"][i] != x["small_last_low"][i - 1] and not np.isnan(x["small_last_low"][i]):
                stop[s] = max(stop[s], x["small_last_low"][i] - STOP_OFFSET_SHARE * x["p"][i])
                can_add[s] = True
            if lots[s]:
                stop_log[s][i] = stop[s]
                value_log[s][i] = sum(lot["q"] for lot in lots[s]) * x["close"][i]
        positions = sum(value_log[s][i] for s in STOCKS)
        cash_log[i], account_log[i] = cash, cash + positions
        for s in STOCKS:
            value_log[s][i] /= account_log[i]
        exposure[i] = positions / account_log[i]
        held_stocks[i] = sum(1 for s in STOCKS if lots[s])

    for s in STOCKS:                     # les lots encore ouverts le dernier jour, on les garde sans date de sortie
        for lot in lots[s]:
            done.append({**lot, "exit_day": pd.NaT, "exit": np.nan})
    log = pd.DataFrame({"exposure": exposure, "held_stocks": held_stocks, "cash": cash_log, "account": account_log,
                        "fees": fee_log, "slippage": slippage_log, "orders": orders_log,
                        **{f"stop {s}": stop_log[s] for s in STOCKS},
                        **{f"value {s}": value_log[s] for s in STOCKS}}, index=days)
    return pd.Series(pnl, index=days), pd.DataFrame(done), log, skipped
