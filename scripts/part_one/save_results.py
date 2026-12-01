# ici on enregistre les résultats du swing dans streamlit_plot/part_one_results.sqlite,
# pour que la page Swing s'ouvre sans les fichiers de prix (ils ne sont pas dans le dépôt).
# on garde seulement ce que la page affiche : rendements, journal du compte, trades, méta-labeling,
# le prix de clôture et les jours de tendance de chaque action, et le tableau du choix de k.
# pour le lancer, une fois les données construites : .venv/bin/python scripts/part_one/save_results.py

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import analytics as a

FILE = Path(__file__).resolve().parents[2] / "streamlit_plot" / "part_one_results.sqlite"
K_VALUES, BARRIER = (3.0, 4.0, 5.0, 6.0, 7.0), (2, 1)   # les mêmes que sur la page


# chaque tableau ou série du résultat devient une table de la base, son nom c'est son chemin, par exemple "Test/base/log"
def flatten(x, path, tables, values):
    if isinstance(x, dict):
        for key, item in x.items():
            flatten(item, f"{path}/{key}", tables, values)
    elif isinstance(x, (pd.DataFrame, pd.Series)):
        tables[path] = x
    elif isinstance(x, (pd.Timestamp, int, float)):
        values[path] = x
    else:
        raise TypeError(f"{path}: type {type(x).__name__} not handled")


def main():
    tables, values = {}, {}
    for period in ["Calibration", "Test"]:
        out = a.run_stocks(a.STOCK_DEFAULTS, period)
        out.pop("data")                                    # les prix complets ne sont pas enregistrés
        out["base"].pop("skipped")
        out["meta"].pop("skipped")
        flatten(out, period, tables, values)
    for stock in a.ALL_STOCKS:
        tables[f"trend/{stock}"] = trend(stock)
    tables["k_table"] = a.run_choose_k(a.STOCK_DEFAULTS, K_VALUES, *BARRIER)
    for name, (first, last) in a.period_dates().items():
        values[f"dates/{name}/first"], values[f"dates/{name}/last"] = first, last

    FILE.unlink(missing_ok=True)
    catalog = []
    with sqlite3.connect(FILE) as con:
        for name, x in tables.items():
            kind = "series" if isinstance(x, pd.Series) else "frame"
            frame = x.to_frame("value") if kind == "series" else x
            dated_index = isinstance(x.index, pd.DatetimeIndex)
            dated_columns = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
            frame.rename_axis("_index").reset_index().to_sql(name, con, index=False)
            catalog.append({"name": name, "kind": kind, "dated_index": int(dated_index), "dated_columns": ",".join(dated_columns)})
        pd.DataFrame(catalog).to_sql("_catalog", con, index=False)
        pd.DataFrame({"name": list(values), "value": [str(v) for v in values.values()],
                      "kind": [type(v).__name__ for v in values.values()]}).to_sql("_values", con, index=False)
    print(f"{len(tables)} tables and {len(values)} values written to {FILE} ({FILE.stat().st_size / 1e6:.1f} MB)")


# le prix de clôture d'une action et ses jours de tendance haussière (grands swings, k choisi), comme sur la page
def trend(name):
    a.configure_stocks(a.STOCK_DEFAULTS)
    df = a.stocks.load_stocks("full")[0][name]
    up = a.rules.find_uptrend(df, a.rules.find_swings(df, a.STOCK_DEFAULTS["k"]))
    return pd.DataFrame({"close": df["close"], "up": pd.Series(np.asarray(up, dtype=float), index=df.index).fillna(0)})


if __name__ == "__main__":
    main()
