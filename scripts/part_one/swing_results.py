# ici on mesure les résultats d'un backtest du portefeuille (swing_backtest.py) : rendement, risque, trades,
# et le buy and hold des 9 actions pour comparer. les rendements sont composés (les gains sont réinvestis).

import numpy as np
import pandas as pd

import swing_backtest as bt


# le gain de chaque jour divisé par la valeur du compte à la clôture de la veille
def daily_returns(pnl, log):
    return pnl / log["account"].shift(1).fillna(bt.CAPITAL)


# le rendement total d'une série de rendements quotidiens, gains réinvestis : (1 + r1) fois (1 + r2) etc. moins 1
def compound(r):
    return (1 + r).prod() - 1


# la plus grosse baisse de la valeur du compte depuis son dernier sommet, en part de ce sommet
def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax().clip(lower=1) - 1).min()


# un trade c'est tous les lots d'une action vendus ensemble par le même stop.
# le résultat est en % de la valeur du compte à la clôture avant son premier achat
def trades_of(lots, log):
    t = lots.groupby(["stock", "exit_day"]).agg(entry_day=("entry_day", "min"), net=("net", "sum"),
                                               lots=("q", "size")).reset_index()
    t["days"] = (t["exit_day"] - t["entry_day"]).dt.days
    account_before = log["account"].shift(1).fillna(bt.CAPITAL)
    t["net_pct"] = 100 * t["net"] / account_before.reindex(t["entry_day"]).values
    return t


# toutes les statistiques entre start et end
def results(pnl, lots, log, start, end):
    r = daily_returns(pnl, log)
    r = r[(r.index >= start) & (r.index <= end)]
    trades = trades_of(lots[(lots["exit_day"] >= start) & (lots["exit_day"] <= end)], log)
    log = log[(log.index >= start) & (log.index <= end)]
    years = (r.index[-1] - r.index[0]).days / 365.25
    lots = lots[(lots["exit_day"] >= start) & (lots["exit_day"] <= end)]
    yearly = 100 * r.groupby(r.index.year).apply(compound)
    return {
        "lots bought/yr": len(lots) / years,
        "lots cut by cash %": 100 * lots["cut_by_cash"].mean(),
        "median stop %": lots["stop_pct"].median(),
        "median lot value %": lots["value_pct"].median(),
        "trades/yr": len(trades) / years,
        "win %": 100 * (trades["net"] > 0).mean(),
        "median days": trades["days"].median(),
        "avg stocks held": log["held_stocks"].mean(),
        "avg exposure x": log["exposure"].mean(),
        "days fully out %": 100 * (log["held_stocks"] == 0).mean(),
        "return %/yr": 100 * ((1 + compound(r)) ** (1 / years) - 1),
        "vol %": 100 * r.std() * np.sqrt(252),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "max drawdown %": 100 * max_drawdown(r),
        "worst trade %": trades["net_pct"].min(),
        "best trade %": trades["net_pct"].max(),
        "worst year %": yearly.min(),
        "w/o best 3 trades %": trades["net_pct"].sum() - trades["net_pct"].nlargest(3).sum(),
        "skew": r.skew(),
        "kurtosis": r.kurt(),
    }


# le détail action par action
def by_stock(lots, log, start, end):
    lots = lots[(lots["exit_day"] >= start) & (lots["exit_day"] <= end)]
    t = trades_of(lots, log)
    return t.groupby("stock").agg(trades=("net", "size"), win_pct=("net", lambda x: 100 * (x > 0).mean()),
                                  median_days=("days", "median"), net_pct_of_account=("net_pct", "sum")).reindex(bt.STOCKS)


# pour comparer : les 9 actions à parts égales (celles qui existent ce jour là), dividendes compris, rééquilibré chaque jour
def buy_and_hold(data, start, end):
    r = pd.DataFrame({s: df["adj_close"].pct_change() for s, df in data.items()}).mean(axis=1)
    r = r[(r.index >= start) & (r.index <= end)].dropna()
    years = (r.index[-1] - r.index[0]).days / 365.25
    return {"return %/yr": 100 * ((1 + compound(r)) ** (1 / years) - 1), "vol %": 100 * r.std() * np.sqrt(252),
            "sharpe": r.mean() / r.std() * np.sqrt(252), "max drawdown %": 100 * max_drawdown(r),
            "worst year %": 100 * r.groupby(r.index.year).apply(compound).min(), "skew": r.skew(), "kurtosis": r.kurt()}
