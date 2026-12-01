"""Build the yearly AAPL option files from the raw daily downloads. No API key needed.

Input : data/raw/marketdata/aapl/daily/YYYY-MM-DD.json.gz   (raw API answers, kept in the repo)
Output: data/raw/marketdata/aapl/options_YYYY.csv.gz        one row per contract per day

Run:  .venv/bin/python scripts/data/build_aapl_options.py
"""

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "marketdata" / "aapl"  # scripts/data/ -> up 2 = project
DAILY = OUT / "daily"


def to_date(unix_seconds):
    return datetime.fromtimestamp(unix_seconds, tz=timezone.utc).strftime("%Y-%m-%d")


def build_year_files():
    """Turn the raw daily files into one CSV per year."""
    files = sorted(DAILY.glob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"No raw daily files in {DAILY}")
    by_year = {}
    for path in files:
        with gzip.open(path, "rt") as f:
            body = json.load(f)
        if body.get("s") != "ok":
            continue
        day = path.name[:10]
        df = pd.DataFrame({k: v for k, v in body.items() if isinstance(v, list)})
        df.insert(0, "date", day)
        df["expiration"] = [to_date(t) for t in df["expiration"]]
        by_year.setdefault(day[:4], []).append(df)
    for year, frames in sorted(by_year.items()):
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(OUT / f"options_{year}.csv.gz", index=False)
        print(f"{year}: {out['date'].nunique()} days, {len(out):,} rows")


if __name__ == "__main__":
    build_year_files()
