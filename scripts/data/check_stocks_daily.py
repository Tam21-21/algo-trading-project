# ici on vérifie la qualité du fichier daily des 9 actions (data/raw/stocks/actual_daily.csv).
# on ne fait que regarder, on ne supprime et on ne change rien, le script affiche juste un tableau par vérification.
# pour le lancer : .venv/bin/python scripts/data/check_stocks_daily.py
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
FILE = PROJECT / "data" / "raw" / "stocks" / "actual_daily.csv"
STOCKS = ["XOM", "GE", "WMT", "KO", "PFE", "C", "CSCO", "T", "DUK"]
FIELDS = ["open", "high", "low", "close", "adj_close", "volume", "dividend", "price_factor"]
BIG_MOVE = 0.20          # on liste les jours où la clôture bouge de plus de 20% par rapport à la veille


# le fichier a une colonne par action et par champ, donc on le découpe en un tableau par action
def load():
    wide = pd.read_csv(FILE, parse_dates=["date"]).set_index("date")
    return {s: wide[[f"{s}_{f}" for f in FIELDS]].set_axis(FIELDS, axis=1) for s in STOCKS}, wide.index


# les dates : doublons, ordre, week-ends et trous de plus de 4 jours
def check_dates(index):
    gaps = index.to_series().diff().dt.days
    print("Dates")
    print(f"  rows {len(index)}, from {index[0].date()} to {index[-1].date()}")
    print(f"  repeated dates: {index.duplicated().sum()}, in order: {index.is_monotonic_increasing}, "
          f"Saturdays/Sundays: {(index.dayofweek >= 5).sum()}")
    print(f"  gaps over 4 calendar days: {(gaps > 4).sum()}  "
          f"{[str(d.date()) for d in index[gaps > 4]][:10]}")


# toutes les vérifications d'une action, entre son premier et son dernier jour avec une clôture (ou à partir de start)
def check_stock(df, start=None):
    span = df.loc[df["close"].first_valid_index(): df["close"].last_valid_index()]
    if start:
        span = span.loc[start:]
    o, h, l, c = span["open"], span["high"], span["low"], span["close"]
    move = c.pct_change(fill_method=None)
    ratio = span["adj_close"] / c                     # l'ajustement des dividendes, il doit seulement grandir avec le temps
    factor_change = span["price_factor"].ne(span["price_factor"].shift()) & span["price_factor"].shift().notna()
    return {
        "first day": span.index[0].date(),
        "last day": span.index[-1].date(),
        "days": len(span),
        "missing close": c.isna().sum(),
        "missing open/high/low": int(span[["open", "high", "low"]].isna().any(axis=1).sum()),
        "price <= 0": int((span[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
        "high < open/close": int((h < np.maximum(o, c) - 1e-9).sum()),
        "low > open/close": int((l > np.minimum(o, c) + 1e-9).sum()),
        "volume 0 or empty": int((span["volume"].fillna(0) == 0).sum()),
        "moves > 20%": int((move.abs() > BIG_MOVE).sum()),
        "adj ratio falls": int((ratio.diff() < -1e-6).sum()),
        "factor changes": int(factor_change.sum()),
        "dividends": int((span["dividend"] > 0).sum()),
    }


# on liste les grosses variations pour pouvoir aller vérifier à la main que ce ne sont pas des erreurs
def list_big_moves(data, start="2001-01-01"):
    rows = []
    for name, df in data.items():
        c = df["close"].dropna()
        move = c.pct_change()
        for day in move.index[(move.abs() > BIG_MOVE) & (move.index >= start)]:
            rows.append({"stock": name, "day": day.date(), "move %": round(100 * move[day], 1),
                         "close before": c.shift()[day], "close": c[day]})
    print(f"\nClose-to-close moves over {BIG_MOVE:.0%} since {start}")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "  none")


# price_factor change le jour d'un split ou d'une scission, donc on liste ces jours là avec le ratio
def list_factor_changes(data, start="2001-01-01"):
    rows = []
    for name, df in data.items():
        f = df["price_factor"].dropna()
        changed = f.ne(f.shift()) & f.shift().notna()
        for day in f.index[changed & (f.index >= start)]:
            rows.append({"stock": name, "day": day.date(), "factor before": round(f.shift()[day], 6),
                         "factor after": round(f[day], 6), "ratio": round(f.shift()[day] / f[day], 4)})
    print(f"\nCorporate actions (price_factor changes) since {start}")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    data, index = load()
    check_dates(index)
    # un tableau sur toute la vie de chaque action, et un autre seulement depuis 2001 (la période qu'on utilise)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for title, start in [("from its first to its last day with a close", None), ("since 2001-01-01", "2001-01-01")]:
            table = pd.DataFrame({name: check_stock(df, start) for name, df in data.items()}).T
            print(f"\nPer stock, {title}")
            print(table.to_string())
    # pour les actions qui ont des trous, on dit jusqu'à quand il manque des prix ou du volume
    for name, df in data.items():
        holes = df.index[df["close"].notna() & df[["open", "high", "low"]].isna().any(axis=1)]
        no_volume = df.index[df["close"].notna() & (df["volume"].fillna(0) == 0)]
        if len(holes) or len(no_volume):
            print(f"\n{name}: missing open/high/low last on {holes.max().date() if len(holes) else '-'}, "
                  f"volume 0 or empty from {no_volume.min().date() if len(no_volume) else '-'} "
                  f"to {no_volume.max().date() if len(no_volume) else '-'}")
    list_big_moves(data)
    list_factor_changes(data)


if __name__ == "__main__":
    main()
