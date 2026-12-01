# ici on lance le swing trading sur les 9 actions et on affiche les tableaux : le résumé de chaque k, le buy and hold, puis le détail par action.
# le moteur est dans swing_backtest.py, les règles des swings dans swing_rules.py et les mesures dans swing_results.py

# pour le lancer :
# .venv/bin/python scripts/part_one/swing_stocks.py               la calibration, avec k = 3, 4, 5
# .venv/bin/python scripts/part_one/swing_stocks.py test K        la période de test avec le k choisi

import sys

import pandas as pd

import swing_backtest as bt
import swing_results as res

K_VALUES = [3, 4, 5]


def show(table):
    with pd.option_context("display.width", 220, "display.max_rows", 60, "display.max_columns", 20):
        print(pd.DataFrame(table).round(2).to_string())


# on lance une période avec un ou plusieurs k et on affiche le tableau global puis le détail par action
def run(period, k_values):
    data, first_test_day = bt.load_stocks("full" if period == "test" else "calibration")
    days = sorted(set().union(*(df.index for df in data.values())))
    start, end = (first_test_day, days[-1]) if period == "test" else (days[0], days[-1])
    print(f"{period.upper()} period {start.date()} to {end.date()}"
          + ("" if period == "test" else f" (test period starts {first_test_day.date()}, not used)") + "\n")
    rows, details = {}, {}
    for k in k_values:
        pnl, lots, log, skipped = bt.backtest(data, k)
        rows[f"k={k:g}"] = {**res.results(pnl, lots, log, start, end), "signals skipped (no cash)": skipped}
        details[k] = res.by_stock(lots, log, start, end)
    rows["buy & hold 9 stocks"] = res.buy_and_hold(data, start, end)
    show(rows)
    for k, table in details.items():
        print(f"\nBy stock, k = {k:g}")
        show(table)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "test":
        run("test", [float(sys.argv[2])])
    else:
        run("calibration", K_VALUES)


if __name__ == "__main__":
    main()
