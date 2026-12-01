"""Quality check of the downloaded AAPL option chains (data/raw/marketdata/aapl/daily).

For each year it reports:
  days         trading days with an option chain / trading days of the stock
  rows         contract quotes
  no_quote     % of quotes with bid or ask missing or zero ask
  crossed      % of quotes where bid > ask (impossible in a clean quote)
  wide_atm     median (ask - bid) / mid of the near-the-money options, in %
  has_3m       % of days with an expiry 60 to 120 days away (book: "preferably three months")
  has_2m       % of days with an expiry 55 days or more away (book: "at least two months")
  oi_ok        % of near-the-money quotes with open interest >= 100 (book liquidity rule)
  px_match     % of days where the option file's stock price is within 1% of the stock close

Run:  .venv/bin/python scripts/data/check_aapl_options.py
"""

import gzip
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "marketdata" / "aapl"  # scripts/data/ -> up 2 = project

stock = pd.read_csv(OUT / "stock_daily.csv").set_index("date")["close"]

rows = []
for path in sorted((OUT / "daily").glob("*.json.gz")):
    with gzip.open(path, "rt") as f:
        body = json.load(f)
    if body.get("s") != "ok":
        continue
    day = path.name[:10]
    d = pd.DataFrame({k: body[k] for k in ["dte", "strike", "bid", "ask", "openInterest", "underlyingPrice"]})
    spot = d["underlyingPrice"].median()
    near = d[(d["strike"] / spot - 1).abs() <= 0.10]          # strikes within 10% of the stock price
    mid = (near["bid"] + near["ask"]) / 2
    rows.append({
        "year": day[:4],
        "date": day,
        "rows": len(d),
        "no_quote": (d["bid"].isna() | d["ask"].isna() | (d["ask"] <= 0)).sum(),
        "crossed": (d["bid"] > d["ask"]).sum(),
        "wide_atm": ((near["ask"] - near["bid"]) / mid)[mid > 0].median() * 100,
        "has_3m": d["dte"].between(60, 120).any(),
        "has_2m": (d["dte"] >= 55).any(),
        "oi_ok": (near["openInterest"] >= 100).mean() * 100 if len(near) else float("nan"),
        "px_match": abs(spot / stock.get(day, float("nan")) - 1) <= 0.01,
    })

per_day = pd.DataFrame(rows)
stock_days = pd.Series(stock.index.str[:4]).value_counts()

summary = per_day.groupby("year").agg(
    days=("date", "count"),
    rows=("rows", "sum"),
    no_quote=("no_quote", "sum"),
    crossed=("crossed", "sum"),
    wide_atm=("wide_atm", "median"),
    has_3m=("has_3m", "mean"),
    has_2m=("has_2m", "mean"),
    oi_ok=("oi_ok", "mean"),
    px_match=("px_match", "mean"),
)
summary["days"] = summary["days"].astype(str) + "/" + summary.index.map(stock_days).astype(str)
summary["no_quote"] = (summary["no_quote"] / summary["rows"] * 100).round(1)
summary["crossed"] = (summary["crossed"] / summary["rows"] * 100).round(2)
for col in ["has_3m", "has_2m", "px_match"]:
    summary[col] = (summary[col] * 100).round(0)
summary[["wide_atm", "oi_ok"]] = summary[["wide_atm", "oi_ok"]].round(1)

pd.set_option("display.width", 200)
print(summary.to_string())
print(f"\nFirst day with options: {per_day['date'].min()}, last: {per_day['date'].max()}")
missing = sorted(set(stock.index[stock.index >= per_day["date"].min()]) - set(per_day["date"]))
print(f"Stock trading days with no option chain since then: {len(missing)}", missing[:15])
