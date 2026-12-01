
import pandas as pd
import sqlite3 as sql
import numpy as np
from pathlib import Path

# define the db and connect it to sql so we can work with it
DB = Path(__file__).resolve().parents[2] / "data" / "aapl.sqlite" # parent 2 cause 3 folders up in repo
con = sql.connect(DB)
#create a prices table
prices = pd.read_sql("SELECT date FROM daily ORDER BY date ASC", con)   # the trading days, the volatility itself comes from the 5 minute prices below


# here we will compute the past realized volatility, we will do it using 5mins intraday bars to capture all daily movements and get a better dialy estimate
five = pd.read_sql("SELECT ts, date, price_adj FROM prices_5min ORDER BY ts ASC", con)  # create the 5 mins table
five["returns"] = (np.log(five["price_adj"] / five["price_adj"].shift(1)))     ## compute returns
five["returns_squared"] = five["returns"] **2     # square the returns
daily_rv = five.groupby("date")["returns_squared"].sum()    # group by day
prices["realized_variance"] = prices["date"].map(daily_rv)   # put this realized variance into the prices table


# now we will compute daily, weekly, monthly volatility from the previous realized variance
prices["daily_vol"] = np.sqrt(prices["realized_variance"] * 252)
prices["weekly_vol"] = np.sqrt(prices["realized_variance"].rolling(5).mean() * 252)  # 5 trading days in a week
prices["monthly_vol"] =np.sqrt(prices["realized_variance"].rolling(22).mean() * 252)  #22 trading days in a month


# for now we have computed the past realized volatility, now we want to forecast
# the target, here we are trying to answer, for each day, what the stock really did during the 11 days from t+1 to t+11 (the day we wait for the buy + the 10 days we would hold the straddle), the same days as the implied volatility  ( basically left part of the equation)
prices["target"] = np.sqrt(prices["realized_variance"].rolling(11).mean().shift(-11) * 252) # shift -11 to move up 11 rows
iv = pd.read_sql("SELECT date, iv FROM iv_11 ORDER BY date ASC" , con)   # bring iv in ( computed in module iv.py), the model does not use it, the signal compares the forecast to it
data = prices.merge(iv, on="date")     # merge iv into prices table + drop missing values

# create new log tables of everything, call it data
data["log_daily"] =np.log(data["daily_vol"]**2) 
data["log_weekly"] = np.log(data["weekly_vol"]**2) 
data["log_monthly"] = np.log(data["monthly_vol"]**2)
data["log_target"]  = np.log(data["target"]**2)    

# we will do the model on one day, then if it works correctly loop it for the res tof the rows
data["const"] = 1  # then weight becomes 1 * weight = weight
data["forecast"] = np.nan
first = data.index[data["date"] >= "2014-01-02"][0]   # the first train day, every row before it is warm up
for t in range(first, len(data)):
    past = data.iloc[:t-10] # .iloc[:n] stops right before row n so here we pick 10 and not 11
    # HAR model in logs (Corsi 2009) : log_target (y) ≈ (x) constant + w1 × log_daily + w2 × log_weekly + w3 × log_monthly
    y = past["log_target"]
    x = past[["const", "log_daily", "log_weekly", "log_monthly"]]
    # now we find the weights ( Beta )
    weights = np.linalg.lstsq(x, y)[0]  # Least squares method
    # then we assign the weights to each variable then write the forecast
    today = data.loc[t, x.columns]
    log_forecast = ((today * weights)).sum()
    # now we want to see just how accurate the model is, we will compute the error
    fit = (x * weights).sum(axis=1)   # axis = 1, so that it adds across each row
    errors = y - fit    # 
    # now that we have everything we want to go from log back to a usable forecasted volatility number. half the log of the variance is the log of the volatility, so the correction is done on the volatility itself, the number we compare to iv
    forecast_vol = np.exp(log_forecast / 2) * np.exp(errors / 2).mean()  # we use the errors themsekves since they dont follow a normal distributiin
    data.loc[t, "forecast"] = forecast_vol    # put the forecast of the day inside the data table

# now compare our forecast with iv, to see if theres a lot of drift or not
train = data[(data["date"] >= "2014-01-02") & (data["date"] <= "2021-12-14")]  # create a new table called train from data and have it show only the train interval


ratio = (train["target"]** 2 ) / (train["forecast"]**2 )  # what happened / forecast
qlike = ratio -np.log(ratio) - 1    # our model score
ratio_iv =(train["target"]** 2 ) / (train["iv"]**2 ) 
qlike_iv = ratio_iv -np.log(ratio_iv) - 1    # iv model score
print("error score on the train years (qlike, lower is better): our forecast", round(qlike.mean(), 4), ", implied volatility", round(qlike_iv.mean(), 4))
print("share of the train days where the forecast is above the implied volatility:", round((train["forecast"] > train["iv"]).mean(), 3))


# add the table to the sql, "target" is a forward looking variable so we need to be careful using it 
table = data[["date", "forecast", "iv", "target", "daily_vol", "weekly_vol", "monthly_vol"]]
table.to_sql("forecast_11", con, if_exists="replace", index=False)
