
import pandas as pd
import sqlite3 as sql
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# define the db and connect it to sql so we can work with it
DB = Path(__file__).resolve().parents[2] / "data" / "aapl.sqlite" 
con = sql.connect(DB)

# settings
period = "train"    # the period we run: train, test1 or test2. its dates and expiry lengths follow from it, just below
use_signal = True   # True = buy only on a signal day, False = buy on every allowed day (the reference, to see what the signal adds)
use_cost_rule = False   # True = enter only when the gap between forecast and iv also covers what the trade costs that day (added after test 1)
use_strap = False       # True = a strap, 2 calls and 1 put, in place of the straddle: a lean to the upside (added after test 1, run with the cost rule)
# for each period: first signal day, last signal day, and the contract expiration lengths we test ( in trading days)
periods = {"train": ("2014-01-02", "2021-12-14", [12, 17, 22, 63]), "test1": ("2022-01-03", "2023-12-13", [12]), "test2": ("2024-01-02", "2026-10-16", [12])}
first_day, last_day, settings = periods[period]
# the minimum gap: we buy only when the forecast is above the implied volatility by at least this share (0.05 = forecast at least 5% higher).
# on train we test four of them, the test periods use the one chosen on train: 5%, chosen after the train results (about what a trade costs, and the best sharpe on train)
min_gaps = {"train": [0, 0.01, 0.03, 0.05], "test1": [0.05], "test2": [0.05]}
gaps = min_gaps[period] if use_signal else [0]    # the reference has no signal, so no gap
if use_cost_rule or use_strap:                    # the two changes are only run on what was chosen on train: 12 days and the 5% gap
    settings, gaps = [12], min_gaps["test1"]
calls, puts = (2, 1) if use_strap else (1, 1)     # what one position holds: a straddle is 1 call and 1 put
fee = 0.65          # broker fee in dollars, per option contract and per order (Interactive Brokers fixed plan, read on 2026-11-30). exchange and regulatory fees are not counted
exit_rules = {"time" : (np.inf, np.inf),"3,1" : (3, 1),"2,1" : (2, 1),"3,2" : (3, 2),"2,2" : (2, 2), "3,none": (3, np.inf), "2,none": (2, np.inf)}
if period == "test2":      # on test 2 we keep the time limit alone: every take profit and stop loss did worse on train
    exit_rules = {"time" : (np.inf, np.inf)}


forecast = pd.read_sql("SELECT date, forecast, iv FROM forecast_11 ORDER BY date ASC", con)

# the signal is forecast > iv * (1 + minimum gap), it is read in the trades loop below since we test several gaps

# the value of what we hold 
def value(quotes, column, calls, puts):
    call = quotes[quotes["side"] == "call"][column].iloc[0]
    put = quotes[quotes["side"] == "put"][column].iloc[0]
    return calls * call + puts * put

# calendar table
calendar= pd.read_sql("SELECT date FROM daily ORDER BY date ASC", con)
calendar["entry_date"] = calendar["date"].shift(-1)
calendar ["exit_date"] = calendar["date"].shift(-11)
forecast = forecast.merge(calendar, on="date")   

# we have some splits in the train years, a 7 to 1 and a 4 to 1, if we trade through them we would have issues since the strike prices arent gonna match, so we will just remove those to simplify things
splits = ["2014-06-09","2020-08-31"]
forecast["splits"] = False
for s in splits:
    forecast["splits"] = forecast["splits"] | ((forecast["entry_date"] < s) & (forecast["exit_date"] >= s))
    
# we enter a trade when the forecast is above the iv, while keeping earnings out, so we first need to find the earnings and the days around. the forecast and the iv cover the 11 days t+1 to t+11, so we keep out the 11 days before the earnings reaction day, this way the reaction day is never inside a trade ( exit date accounts for 11 days through the shift -11)
earnings = pd.read_sql("SELECT reaction_date FROM earnings WHERE quarterly_results = 1  ORDER BY reaction_date ASC", con)
forecast["earnings_block"] = False

for r in earnings["reaction_date"]:
    forecast["earnings_block"] = forecast["earnings_block"] | ((forecast["date"] < r) & (forecast["exit_date"] >= r))

# an allowed day has no split and is not inside the earnings. a candidate for entry is an allowed day with a signal
forecast["allowed"]= ~forecast["splits"] & ~forecast["earnings_block"]
 
# we want to identify what contracts are traded for each row representing a trade, so we will create an options table 
options = pd.read_sql("SELECT date, expiration, side, strike, bid, ask, mid, underlyingPrice, flag FROM options WHERE flag IS NULL OR flag = 'zero_bid'", con)
days = calendar["date"].tolist()
options_by_day = {}  # create a dictionnary of options per day, so that computation is quicker
for day, day_options in options.groupby("date"):
    options_by_day[day] = day_options        # group the options by date inside the dict

#theres many contracts with many expiries, we want to only keep from all the quotes of the buy day, the rows of the one expiry we want. on train we test 4 expiries, on the test periods only the 12 days one
def traded_straddle(day, min_days, options, days):
    contracts = options[(options["date"] == day) & (options["flag"].isna())]  # buy only on clean quotes
    contracts = contracts[contracts ["expiration"] <= days[-1] ]   
    weekday = pd.to_datetime(contracts["expiration"]).dt.dayofweek   # keep only thursday and friday expiries, same as iv.py
    contracts = contracts[weekday >= 3 ]

    # count trading days left, same as iv.py again
    a = np.searchsorted(days, contracts["expiration"], side="right")
    b = np.searchsorted(days, day, side="right")
    contracts["tde"] = a - b
    contracts = contracts[contracts["tde"] >= min_days]  # contracts list becomes all contracts which  
                                                         # match the amount of days which we picked
                                                         # ( we will choose 12, 17, 22, 63)
    if len(contracts) == 0 :    
        return None
    contracts = contracts[ contracts["tde"] == contracts["tde"].min() ]
    
    # second part of the function, we always have a bunch of contracts for a given day so what we want is to basically use the ones which have the strike almost equal to the underlying stock price, so we will need to compute the difference then keep the one thats the smallest
    contracts["distance"] = (contracts["strike"]- contracts["underlyingPrice"]).abs()
    contracts = contracts[ contracts["distance"] == contracts["distance"].min() ] # filter by distance
    contracts = contracts[ contracts["strike"] == contracts["strike"].min() ] # then filter by strike
    
    if len(contracts) != 2 : # if we dont have two columns then theres an error, since there should be 
        return None                                                   # a put and a call value
    return contracts

# we now have the contracts we will buy, one being a call another being a put, we want to now know what is the price at which we will sell at, it has to be the same contract

def sold_straddle(day, expiration, strike, options):
    # matching date, strike and expiration, to identify the exact same contract we bought at entry
    contracts= options[((options["date"] == day) & (options["expiration"] == expiration) & (options["strike"] == strike))]  
    if len(contracts) != 2 : # if we dont have two columns then theres an error, since there should be 
        return None                                      # a put and a call, same as previous function
    return contracts 

# we will now need to compute the volatility, which we will useto know if we hit one of the barriers

# if we cpmpute the ewma for the spot stock prices, we would find that apple moves about 1.6% a day on average, while straddles move about 16%, so we would exit out on every move, so we need to compute the volatility according to the straddle movements
moves = []
for min_days in settings:
    expiration = None      # the straddle we follow
    previous = None        # its value the evening before
    age = 0                # how many evenings we have followed it

    for d in days[days.index("2013-01-02"):]:
        if d not in options_by_day:      # if theres no option quotes that day then we skip it
            continue

        if expiration is not None:       # if we hold a straddle
            quotes = sold_straddle(d, expiration, strike, options_by_day[d])
            age = age + 1
            if quotes is None:           #if we dont have a quote
                previous = None
            else:
                value_now = value(quotes, "mid", calls, puts)
                if previous is not None: # the move of the day
                    moves.append([min_days, d, value_now / previous - 1])
                previous = value_now

        if expiration is None or age >= 10:   # nothing held, or 10 evenings done then we can take a new one
            pick = traded_straddle(d, min_days, options_by_day[d], days)
            if pick is not None:
                expiration = pick["expiration"].iloc[0]
                strike = pick["strike"].iloc[0]
                previous = value(pick, "mid", calls, puts)
                age = 0

moves_table = pd.DataFrame(moves, columns=["min_days", "day", "move"])  # create a new table of these moves

unit = {}     
for min_days in settings:
    rows = moves_table[moves_table["min_days"] == min_days]
    unit[min_days] = rows.set_index("day")["move"].ewm(span=100).std().reindex(days).ffill() # i picked ewma span 100 just like in afml, no specific reason

# the goal of this function is to follow a trade and see when it ends and why
# it also keeps what the straddle was worth at the bid every evening, so the results can see the falls during a trade
def follow_trade(entry_day, exit_day, expiration, strike, cost,target, stop, calls, puts):
    a =  days.index(entry_day)
    b =  days.index(exit_day)
    evenings = []
    for k in range(a + 1, len(days)):
        d = days[k]
        if d > expiration:               # the contract is gone and we never got a quote to sell it
            break
        if d not in options_by_day:
            continue
        quotes = sold_straddle(d, expiration, strike, options_by_day[d])
        if quotes is None:
            continue
        received = value(quotes, "bid", calls, puts)
        evenings.append([d, received])
        gain = received / cost - 1
        if gain >= target:
            return [d, received, "target", evenings]
        if gain <= -stop :
            return [d, received, "stop", evenings]
        if k >= b :                      # the time limit. with no quote on that day we sell on the next day that has one
            return [d, received, "time", evenings]
    return None

versions = []        # every pair of minimum gap and exit rule
for gap in gaps:
    for rule in exit_rules:
        versions.append((gap, rule))

all_trades = []
all_evenings = []
for min_days in settings: # our of the settings we picked
    for gap, rule in versions : # from the minimum gaps and the exit rules we set
        last_exit ="" # start empty
        for t in forecast.index:  # for all rows in the forecast
            date = forecast.loc[t, "date"]   # if we are past the period, exit
            if date < first_day:
                continue
            if date > last_day:
                break
            if not forecast.loc[t, "allowed"]:
                continue
            if use_signal and not forecast.loc[t, "forecast"] > forecast.loc[t, "iv"] * (1 + gap):   # no signal that day
                continue
            entry_day = forecast.loc[t, "entry_date"]
            exit_day = forecast.loc[t, "exit_date"]
            if entry_day < last_exit:                  # the previous trade is still open. we can buy again on the evening it is sold
                continue
            if entry_day not in options_by_day:        # no quotes that day: pass over
                continue
            bought_at = traded_straddle(entry_day, min_days, options_by_day[entry_day], days)
            if bought_at is None:                      # no clean call and put: pass over
                continue
                
            expiration = bought_at["expiration"].iloc[0]
            strike = bought_at["strike"].iloc[0]
            ask = value(bought_at, "ask", calls, puts)
            bid = value(bought_at, "bid", calls, puts)
            spread = (ask - bid) / value(bought_at, "mid", calls, puts)   # gap between ask and bid, kept for the second model
            order_fee = fee * (calls + puts) / 100       # the broker fee of one order, per share like the quotes
            day_cost = spread + 2 * order_fee / ask      # what this trade costs to get in and out, as a share of its price. we see it on the evening we buy
            if use_cost_rule and forecast.loc[t, "forecast"] / forecast.loc[t, "iv"] - 1 <= day_cost:   # we buy only when the gap is strictly higher than the cost
                continue
            cost = ask + order_fee                       # what we really pay: the asks and the fee
            u = unit[min_days][entry_day]
            target = exit_rules[rule][0] * u
            stop = exit_rules[rule][1] * u
            end = follow_trade(entry_day, exit_day, expiration, strike, ask, target, stop, calls, puts)   # the barriers are read on the quotes
            if end is None:                # bought but never a quote to sell it before it expired: not priced, and we say so
                print("NOT PRICED:", min_days, gap, rule, "signal", date, "bought", entry_day, "expiry", expiration, "strike", strike)
                last_exit = exit_day
                continue
            last_exit = end[0]             # the real exit day: the next trade can start from here
            received = end[1] - order_fee  # what we really get: the bids minus the fee
            all_trades.append([min_days, gap, rule, date, entry_day, end[0], expiration, strike, cost, received, end[2], u, spread, 2 * order_fee * 100, calls, puts])
            all_evenings.append([min_days, gap, rule, date, entry_day, bid])      # worth at the bid on the evening we buy
            for d, worth in end[3]:
                all_evenings.append([min_days, gap, rule, date, d, worth])
#create the table out of everything. fee = the broker fee of one straddle in dollars, buy and sell together. cost and received already hold it
trades_a = pd.DataFrame(all_trades, columns=["min_days", "min_gap", "rule", "date", "entry_day", "exit_day", "expiration", "strike", "cost", "received", "reason", "unit", "spread", "fee", "calls", "puts"])
evenings = pd.DataFrame(all_evenings, columns=["min_days", "min_gap", "rule", "date", "day", "worth"])   # one row per trade and per evening: what it was worth at the bid
# add the profit return and the label 
trades_a["profit"] = trades_a["received"] - trades_a["cost"]
trades_a["return"] = trades_a["received"] / trades_a["cost"] - 1
trades_a["label"] = (trades_a["return"] > 0).astype(int)     # 1 when the trade made money, 0 otherwise, here we do it almost the same as afml, our is stricter

# now we redo the account value computing
trades_a["contracts"] = np.nan
trades_a["account"] = np.nan
for min_days in settings:
    for gap, rule in versions:
        account = 100000
        rows = trades_a[(trades_a["min_days"] == min_days) & (trades_a["min_gap"] == gap) & (trades_a["rule"] == rule)]
        for t in rows.index:
            budget = 0.1 * account
            price = trades_a.loc[t, "cost"] * 100          # one straddle in dollars
            number = budget // price                       # whole straddles we can buy. if one costs more than the budget we buy 0, the trade still counts
            account = account + number * 100 * trades_a.loc[t, "profit"]
            trades_a.loc[t, "contracts"] = number
            trades_a.loc[t, "account"] = account

# the summary: one line per version (expiry setting, minimum gap and exit rule)
groups = trades_a.groupby(["min_days", "min_gap", "rule"], sort=False)
summary = groups["return"].agg(["count", "mean", "median", "std"])
summary["winners"] = groups["label"].mean()                    # share of trades that made money
reasons = trades_a.groupby(["min_days", "min_gap", "rule", "reason"], sort=False).size().unstack(fill_value=0)   # how many ended at the target, the stop, the time limit
summary = summary.join(reasons)
summary["account"] = groups["account"].last()                  # the account after the last trade
print(summary.round(4))

# keep the trades in the database, for the second model and the results
name = "trades_a_"                   # the straddle with the signal
if not use_signal:
    name = "reference_a_"            # the straddle on every allowed day
elif use_strap:
    name = "trades_strap_"           # the strap
elif use_cost_rule:
    name = "trades_cost_"            # the straddle with the cost rule
trades_a.to_sql(name + period, con, if_exists="replace", index=False)
evenings.to_sql("daily_" + name + period, con, if_exists="replace", index=False)   # for the max drawdown and the sharpe ratio in results.py

# show the distribution of returns of the 12 days setting with the time limit alone (first minimum gap of the list), so i can get an idea of the skewness and to know if the strategy is behaving as it should
x = trades_a[(trades_a["min_days"] == 12) & (trades_a["min_gap"] == gaps[0]) & (trades_a["rule"] == "time")]["return"]
bins = [-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 10]
x.hist(bins=30)
plt.show()

print(pd.cut(x, bins).value_counts().sort_index())
print(x.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(4))
