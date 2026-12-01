"""Deep audit of the AAPL option data: is it complete, clean, and does it obey basic option logic?

Every number is a percentage per year unless said otherwise. "near" = strikes within 10% of the
stock price, the area our strategy trades in.

 A  px_match    days where the option file's stock price is within 1% of the real (unadjusted) close
 B  zero_bid    near quotes with bid = 0 (no buyer shown)
    crossed     quotes with bid > ask (impossible in a clean quote)
 C  below_intr  quotes whose ask is below intrinsic value by more than 5 cents
                (call: stock - strike, put: strike - stock). That would be free money -> bad data.
 D  strike_mono neighbouring strikes in the wrong order by more than the bid/ask gap
                (a higher-strike call must not cost more; a higher-strike put must not cost less)
 E  time_mono   same strike and side: the later expiry costs less than the earlier one by more
                than the bid/ask gap (a longer option must be worth at least as much)
 F  stale       near quotes with identical bid and ask to the day before although the stock moved >2%
 G  no_volume   near quotes with zero volume that day
    step        median distance between neighbouring strikes near the stock price, in dollars
    spread      median (ask - bid) / mid for near quotes with a bid, in %

Run:  .venv/bin/python scripts/data/audit_aapl_options.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "raw" / "marketdata" / "aapl"  # scripts/data/ -> up 2 = project
COLS = ["date", "expiration", "side", "strike", "bid", "ask", "mid", "volume", "underlyingPrice"]

raw_close = pd.read_csv(DATA / "stock_daily_raw.csv").set_index("date")["close"]


def pct(mask):
    return round(100 * float(np.mean(mask)), 2) if len(mask) else np.nan


def bad_order(df, key, value_col, direction):
    """% of neighbouring pairs (sorted by key) where value moves the wrong way by more than the gap.
    direction=-1: value must not go up as key goes up; +1: value must not go down."""
    df = df.sort_values(["date", "side", "expiration" if key == "strike" else "strike", key])
    group = ["date", "side", "expiration" if key == "strike" else "strike"]
    change = df.groupby(group)[value_col].diff()
    gap = (df["ask"] - df["bid"]).clip(lower=0) + df.groupby(group)["ask"].shift().sub(
        df.groupby(group)["bid"].shift()).clip(lower=0)
    wrong = (change * direction < 0) & (change.abs() > gap + 0.05)
    return pct(wrong[change.notna()])


rows = []
for path in sorted(DATA.glob("options_*.csv.gz")):
    year = path.name[8:12]
    d = pd.read_csv(path, usecols=COLS)
    d = d[d["ask"] > 0]
    spot = d["underlyingPrice"]
    near = d[(d["strike"] / spot - 1).abs() <= 0.10]

    # A: option file stock price vs real close
    per_day = d.groupby("date")["underlyingPrice"].median()
    match = (per_day / raw_close.reindex(per_day.index) - 1).abs() <= 0.01

    # C: ask below intrinsic value
    intrinsic = np.where(d["side"] == "call", spot - d["strike"], d["strike"] - spot).clip(min=0)
    below = d["ask"] < intrinsic - 0.05

    # F: stale quotes on near strikes
    n = near.sort_values(["expiration", "side", "strike", "date"]).copy()
    key = ["expiration", "side", "strike"]
    same = (n.groupby(key)["bid"].shift() == n["bid"]) & (n.groupby(key)["ask"].shift() == n["ask"])
    moved = (n.groupby(key)["underlyingPrice"].pct_change().abs() > 0.02)
    has_prev = n.groupby(key)["bid"].shift().notna()

    # strike step near the money
    steps = (near.drop_duplicates(["date", "expiration", "strike"])
             .sort_values(["date", "expiration", "strike"])
             .groupby(["date", "expiration"])["strike"].diff().dropna())

    with_bid = near[near["bid"] > 0]
    rows.append({
        "year": year,
        "px_match": pct(match),
        "zero_bid": pct(near["bid"] == 0),
        "crossed": pct(d["bid"] > d["ask"]),
        "below_intr": pct(below),
        "strike_mono": np.nan if year < "2004" else round(
            (bad_order(d[d.side == "call"], "strike", "mid", -1) + bad_order(d[d.side == "put"], "strike", "mid", +1)) / 2, 2),
        "time_mono": bad_order(d, "expiration", "mid", +1),
        "stale": pct((same & moved)[has_prev & moved]) if (has_prev & moved).any() else np.nan,
        "no_volume": pct(near["volume"] == 0),
        "step": steps.median(),
        "spread": round(100 * ((with_bid["ask"] - with_bid["bid"]) / with_bid["mid"]).median(), 1),
    })
    print(f"{year} done", flush=True)

table = pd.DataFrame(rows).set_index("year")
pd.set_option("display.width", 200)
print()
print(table.to_string())

# Jumps in the real stock price that are not splits (should be rare, each one explainable)
split_days = {"2005-02-28", "2014-06-09", "2020-08-31"}
change = raw_close.pct_change()
jumps = change[(change.abs() > 0.10) & ~change.index.isin(split_days)]
print(f"\nDaily moves over 10% in the real price, splits excluded: {len(jumps)}")
print(jumps.round(3).to_string())
