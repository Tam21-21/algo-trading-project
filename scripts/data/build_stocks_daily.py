# ici on construit un fichier par action à partir du fichier brut des 9 actions, comme ça les stratégies ont juste à lire un fichier propre par action.

# les règles qu'on a décidées le 17/11/2026 :
# on garde du 2001-01-02 jusqu'au dernier jour du fichier brut (2026-11-10)
# KO commence le 2001-07-30 parce que dans le fichier brut il n'y a pas de prix d'ouverture pour KO avant ce jour là
# on ne remplit rien à la main, un jour est gardé seulement si open, high, low et close existent (on le vérifie plus bas)
# les colonnes :
# open, high, low, close sont les prix ajustés des splits et des scissions, on s'en sert pour les signaux pour ne pas avoir de saut le jour d'un split
# real_open jusqu'à real_close sont les vrais prix du jour, prix ajusté fois price_factor, on s'en sert pour la taille des positions et les gains
# et en plus volume, dividend (sur la même base que les prix ajustés), price_factor et adj_close (qui est en plus ajusté des dividendes)

# on lit data/raw/stocks/actual_daily.csv (une ligne par jour, avec des colonnes XOM_close, GE_close etc.)
# et on écrit data/processed/stocks/<ACTION>.csv (une ligne par jour de bourse)
# pour le lancer : .venv/bin/python scripts/data/build_stocks_daily.py

from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]  # on remonte de 2 dossiers pour arriver à la racine du projet
RAW = PROJECT / "data" / "raw" / "stocks" / "actual_daily.csv"
OUT = PROJECT / "data" / "processed" / "stocks"

STOCKS = ["XOM", "GE", "WMT", "KO", "PFE", "C", "CSCO", "T", "DUK"]
FIRST_DAY = "2001-01-02"
FIRST_DAY_BY_STOCK = {"KO": "2001-07-30"}     # pas de prix d'ouverture dans le fichier brut avant ce jour
PRICES = ["open", "high", "low", "close"]
OTHERS = ["volume", "dividend", "price_factor", "adj_close"]


# on prend les colonnes d'une action à partir de son premier jour, et on ajoute les vrais prix
def build_one(raw, stock):
    df = raw[[f"{stock}_{col}" for col in PRICES + OTHERS]]
    df.columns = PRICES + OTHERS
    df = df.loc[FIRST_DAY_BY_STOCK.get(stock, FIRST_DAY):]
    # s'il manque un seul prix on arrête tout, on préfère une erreur plutôt que d'inventer une valeur
    if df[PRICES].isna().any().any():
        missing = df.index[df[PRICES].isna().any(axis=1)]
        raise ValueError(f"{stock}: missing prices on {len(missing)} days, first {missing[0].date()}")
    for col in PRICES:
        df[f"real_{col}"] = df[col] * df["price_factor"]
    return df[PRICES + [f"real_{col}" for col in PRICES] + OTHERS]


# on fait tourner build_one sur les 9 actions et on écrit un fichier par action
def build():
    raw = pd.read_csv(RAW, parse_dates=["date"], index_col="date")
    OUT.mkdir(parents=True, exist_ok=True)
    for stock in STOCKS:
        df = build_one(raw, stock)
        df.to_csv(OUT / f"{stock}.csv")
        print(f"{stock:5} {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}, "
              f"first real close {df['real_close'].iloc[0]:.2f}, last {df['real_close'].iloc[-1]:.2f}")


if __name__ == "__main__":
    build()
