"""Download every daily AAPL option chain that Marketdata.app has, plus AAPL daily stock bars.

Output (in data/raw/marketdata/aapl/):
  stock_daily.csv            one row per trading day (open, high, low, close, volume)
  daily/YYYY-MM-DD.json.gz   raw API answer for each day (lets us resume if the run stops)
  options_YYYY.csv.gz        all option quotes of one year (built by build_aapl_options.py)
  stock_daily_raw.csv        same as stock_daily.csv but real prices (not adjusted)
  failed_days.txt            days that still failed after retries (empty file = none)

Run:  .venv/bin/python scripts/data/fetch_aapl_options.py
"""

import gzip
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from build_aapl_options import build_year_files

PROJECT = Path(__file__).resolve().parents[2]  # project folder (scripts/data/ -> up 2)
OUT = PROJECT / "data" / "raw" / "marketdata" / "aapl"
DAILY = OUT / "daily"
START = "2000-01-01"
WORKERS = 8          # parallel downloads (the API allows up to 50)
RETRIES = 3


def read_key():
    """Read the Marketdata.app key from .env (line MD=...). Never printed."""
    for line in (PROJECT / ".env").read_text().splitlines():
        if line.strip().startswith("MD="):
            return line.strip()[3:].strip().strip("'\"")
    raise RuntimeError("No line starting with MD= found in .env")


KEY = read_key()


def api_get(path, params):
    """Call the API. Returns (status_code, json_body, credits_used_today)."""
    url = "https://api.marketdata.app/v1/" + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r), r.headers.get("x-api-ratelimit-consumed")
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, (json.loads(body) if body else {}), e.headers.get("x-api-ratelimit-consumed")
    except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as e:
        # Network problem (dropped connection, timeout): code 0 so the caller retries.
        return 0, {"errmsg": f"network error: {e!r}"}, None


def to_date(unix_seconds):
    return datetime.fromtimestamp(unix_seconds, tz=timezone.utc).strftime("%Y-%m-%d")


def fetch_stock_days(adjusted=True):
    """Daily AAPL bars, one request per year (the API allows max 1 year per request).
    adjusted=True : prices adjusted for splits and dividends (API default) -> stock_daily.csv
    adjusted=False: real prices as traded that day                       -> stock_daily_raw.csv"""
    frames = []
    extra = {} if adjusted else {"adjustsplits": "false", "adjustdividends": "false"}
    for year in range(int(START[:4]), datetime.now().year + 1):
        code, body, _ = api_get("stocks/candles/D/AAPL/", {"from": f"{year}-01-01", "to": f"{year}-12-31", **extra})
        if body.get("s") == "ok":
            frames.append(pd.DataFrame({
                "date": [to_date(t) for t in body["t"]],
                "open": body["o"], "high": body["h"], "low": body["l"],
                "close": body["c"], "volume": body["v"],
            }))
        elif body.get("s") != "no_data":
            raise RuntimeError(f"Stock bars {year} failed: HTTP {code} {body.get('errmsg')}")
    stock = pd.concat(frames).drop_duplicates("date").sort_values("date")
    stock.to_csv(OUT / ("stock_daily.csv" if adjusted else "stock_daily_raw.csv"), index=False)
    return list(stock["date"])


def fetch_chain(day):
    """Download the full option chain of one day. Returns (day, result) where result is
    'ok', 'skip' (already on disk), 'no_data', or an error message."""
    path = DAILY / f"{day}.json.gz"
    if path.exists():
        return day, "skip"
    for attempt in range(1, RETRIES + 1):
        code, body, _ = api_get("options/chain/AAPL/", {"date": day, "expiration": "all"})
        status = body.get("s")
        if status in ("ok", "no_data"):
            with gzip.open(path, "wt") as f:
                json.dump(body, f)
            return day, status
        if code in (0, 429, 500, 502, 503, 504):
            time.sleep(5 * attempt)
            continue
        return day, f"HTTP {code}: {body.get('errmsg')}"
    return day, f"HTTP {code} after {RETRIES} tries: {body.get('errmsg')}"


def main():
    DAILY.mkdir(parents=True, exist_ok=True)
    days = fetch_stock_days()
    fetch_stock_days(adjusted=False)
    print(f"Stock bars: {len(days)} trading days, {days[0]} to {days[-1]}")

    counts, failed = {}, []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, (day, result) in enumerate(pool.map(fetch_chain, days), 1):
            kind = result if result in ("ok", "skip", "no_data") else "error"
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "error":
                failed.append(f"{day} {result}")
            if i % 250 == 0:
                print(f"  {i}/{len(days)} days done, {counts}", flush=True)
    print("Option chains:", counts)
    (OUT / "failed_days.txt").write_text("\n".join(failed))

    _, _, used = api_get("stocks/candles/D/AAPL/", {"from": days[-1], "to": days[-1]})
    print("Credits used today so far:", used)
    build_year_files()


if __name__ == "__main__":
    main()
