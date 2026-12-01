import pandas as pd
import sqlite3 as sql
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score

DB = Path(__file__).resolve().parents[2] / "data" / "aapl.sqlite"
con = sql.connect(DB)

# second model settings
learn = "train"     # the trades the model learns from
judge = "test1"     # the trades the model judges 
min_gap = 0.05      # the minimum gap of the trades, the one chosen on train (see straddle.py)
inputs = ["gap", "iv_rank", "spread"]

# the trades of the 12day setting with the period they come from
tables = []
for period in dict.fromkeys([learn, judge]):       # each period once, even when learn and judge are the same
    table = pd.read_sql("SELECT * FROM trades_a_" + period + " WHERE min_days = 12 AND min_gap = ?", con, params=[min_gap])  # has the spread
    table["period"] = period
    tables.append(table)
trades = pd.concat(tables, ignore_index=True)

# the two inputs that come from the forecast table
forecast = pd.read_sql("SELECT date, forecast, iv FROM forecast_11 ORDER BY date ASC", con)
forecast["gap"] = forecast["forecast"] / forecast["iv"]                  # forecast over implied volatility
forecast["iv_rank"] = forecast["iv"].rolling(252).rank(pct=True)         # how todays implied volatility compares to the last 252 rows
trades = trades.merge(forecast[["date", "gap", "iv_rank"]], on="date")   # date = the signal day

# the second model, one per exit rule, fitted once on the learn trades, then asked about the judge trades
trades["probability"] = float("nan")
for rule in trades["rule"].unique():
    past = trades[(trades["rule"] == rule) & (trades["period"] == learn)]      # the trades it learns from
    new = trades[(trades["rule"] == rule) & (trades["period"] == judge)]       # the trades it judges
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))   # scale the inputs, then the logistic regression
    model.fit(past[inputs], past["label"])                                     # learn inputs did they make money or no
    trades.loc[new.index, "probability"] = model.predict_proba(new[inputs])[:, 1]   # column 1 = probability of label 1
    print(rule, len(past), past["label"].sum(), model[-1].coef_[0].round(3))

judged = trades[trades["period"] == judge].copy()      # keep only judged trades
judged["yes"] = judged["probability"] > 0.5            # if prob above 0.5 then take the trade

# the account at the end of all trades, starting with 100k, still 10% per trade
def final_account(rows):
    account = 100000
    for t in rows.index:
        budget = 0.1 * account
        price = rows.loc[t, "cost"] * 100              # one straddle in dollars
        number = budget // price                       # whole straddles we can buy
        account = account + number * 100 * rows.loc[t, "profit"]
    return account

# side by side now with the model 2  
lines = []
for rule in judged["rule"].unique():
    rows = judged[judged["rule"] == rule]
    yes = rows[rows["yes"]]          # the trades the model takes
    no = rows[~rows["yes"]]          # the trades the model refuses
    lines.append([rule, len(rows), rows["return"].mean(), final_account(rows),
                  len(yes), yes["return"].mean(), no["return"].mean(), final_account(yes)])
side_by_side = pd.DataFrame(lines, columns=["rule", "all", "mean_all", "account_all", "yes", "mean_yes", "mean_no", "account_yes"])

print(side_by_side.round(4).to_string(index=False))
if judge != learn:      # a model judging the trades it learned from is a dry run, not a result
    judged.to_sql("model_a_" + judge, con, if_exists="replace", index=False) # add them to the sql db
    
scores = []
for rule in judged["rule"].unique():
    rows = judged[judged["rule"] == rule]
    scores.append([rule, rows["label"].mean(), precision_score(rows["label"], rows["yes"]),
                   recall_score(rows["label"], rows["yes"]), roc_auc_score(rows["label"], rows["probability"])])
print(pd.DataFrame(scores, columns=["rule", "winners", "precision", "recall", "auc"]).round(3).to_string(index=False))
