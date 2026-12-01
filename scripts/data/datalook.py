import sqlite3
from pathlib import Path

import pandas as pd

DB = Path(__file__).resolve().parents[2] / "data" / "raw" / "prof_data" / "market_data.db"  # scripts/data/ -> up 2 = project
if not DB.exists():
    raise FileNotFoundError(f"Database not found: {DB}")
con = sqlite3.connect(DB)
df = pd.read_sql("SELECT * FROM option_quotes", con)

first_date = min(df["market_time"])
last_date = max(df["market_time"])

negative_bid = (df["bid"] == -1).sum()

print (negative_bid)
print(first_date,last_date)