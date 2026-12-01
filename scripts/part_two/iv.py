# here we will compute IV, the reason why we have it as its own module is because we have a ton of values and if we put everything in one file it will be slower to compute.

from pathlib import Path
import QuantLib as ql  
import sqlite3 as sql
import pandas as pd
import numpy as np
import math
from scipy.optimize import brentq # brentq tries values until finding the corresponding iv ( not brute force, it has smart guesses around 2 values we imput)

# define the db and connect it to sql so we can work with it
DB = Path(__file__).resolve().parents[2] / "data" / "aapl.sqlite" # parent 2 cause 3 folders up in repo
con = sql.connect(DB)

# reads
## create a list from the dates so we can then count days, 
df = pd.read_sql("SELECT date FROM daily ORDER BY date ASC", con) 
calendar = df["date"].tolist()  

## create the options df from the sql
df = pd.read_sql("SELECT date, expiration, side, strike, bid, ask, mid, dte, underlyingPrice FROM options_clean", con)
options = df

## rates
df = pd.read_sql("SELECT * FROM treasury_yield_curve ORDER BY date ASC", con)
rates = df

## dividends
df = pd.read_sql("SELECT amount_raw, ex_date FROM dividends ORDER BY ex_date ASC", con)
dividends = df


# pick the contract that correspond to the date we want
def pick_contract(day, options, calendar):
    contracts = options[options["date"] == day ] # filter
    contracts = contracts[contracts ["expiration"] <= calendar[-1] ]
    weekday = pd.to_datetime(contracts["expiration"]).dt.dayofweek # since feb 2026 aapl also has options expiring on mon + wed, they are less liquid and are not present in the other years so we keep only the friday expiries, and the thursday ones (weeks where the Friday is a market holiday)
    contracts = contracts[weekday >= 3 ]
    
    
    # dte (days till expiry) in trading days   
    a = np.searchsorted(calendar, contracts["expiration"], side="right")
    b = np.searchsorted(calendar, day, side="right")
    contracts["trading_days"] = a - b
    
    # since we are forecasting 11 days (t+1 to t+11), we want the IV to show values around 11 trading days, so from the contracts found earlier, we will look at the call and put values for all the contracts with around 11 trading days left, we will do min 6 and max 15 so we can have values for everyday 
    td = contracts["trading_days"]
    upper = td[(td >= 11) & (td <= 15)].min()
    lower = td[(td <= 11) & (td >= 6)].max()

    # if we have values over 15 and under 6 only
    if  pd.isna(lower) :
        return None
    if  pd.isna(upper) : 
        return None
    
    test = td.isin([lower, upper])
    contracts = contracts[test]
    
    # at this point we have the contracts we need, we now need to compute the diff between the respective strike and the underlying's price and we then store it in a new column which we can call distance
    contracts["distance"] =(contracts["strike"] - contracts["underlyingPrice"]).abs()
    
    # now we want to keep the contracts which are almost at the money, so we will filter by how distant they are from 0, since distance = 0 means ATM and then keep the contract(s) with the smallest distance.
    atm_distance = contracts.groupby("expiration")["distance"].transform("min")
    contracts = contracts[contracts["distance"] == atm_distance]
    
    # we might get multiple contracts with equal min distance, usually due to differences in strikes, so we will just pick the lowest value one,
    atm_strike = contracts.groupby("expiration")["strike"].transform("min")
    contracts = contracts[contracts["strike"] == atm_strike]
    
    # now we need to remove any bad rows, ones that have missing call or put values
    if len(contracts) != 2 * contracts["expiration"].nunique() :
        return None
    return contracts # the final contracts which are used to compute iv 


# now we need the interest rates, what we want is to have for a given  day, return the 1-month rate to use  
def return_rate(day, rates):
    past = rates[(rates["date"] <= day) & (rates["m1"].notna())] # filter
    rates = past["m1"].iloc[-1] 
    # turn the rate into a usable formula ( they are in percentage and computed in bond rates)
    c = rates / 100 
    d = 2 * np.log(1 + c / 2)
    rates = d
    return rates # final usable rate for a given day 


# dividends, given a day and an expiry, we need to return the dividends whose ex-date falls after the day and at or before the expiry

def return_div(day, expiry, dividends):
    upcoming = dividends [(dividends["ex_date"] > day) & (dividends["ex_date"] <= expiry)] # upcoming dividends
    dividends = upcoming
    return dividends # final usable upcoming dividend amount for a given day 

    
# we have everything we need, we can now compute the implied volatility, what we want here is to have for a given option and its market price, to return the volatility that makes the pricing formula give that respective price. 

def implied_volatility(day, expiry, side, strike, mid, stock, rates, dividends) :
    #quantlib has a different date format, so we need to first adapt to it
    today = ql.Date(day, "%Y-%m-%d")
    end = ql.Date(expiry, "%Y-%m-%d")
    ql.Settings.instance().evaluationDate = today # set the date to today, this is the date it will price according to 
    
    # helpers first
    count = ql.Actual365Fixed() #turn days into years
    vol = ql.SimpleQuote(0.2) # first volatillity guess, simplequote means we will change it later
    
    # define the variables ( market side)
    spot = ql.QuoteHandle(ql.SimpleQuote(stock))  # stock price today
    div_yield = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, count)) # dividend yield
    interest = ql.YieldTermStructureHandle(ql.FlatForward(today, rates, count)) # interest rate
    volatility = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), ql.QuoteHandle(vol), count)) # volatility 

    # group them into the process
    process = ql.BlackScholesMertonProcess(spot, div_yield, interest, volatility)
    
    # option side
    if side == "call": # identify if call or out
        kind = ql.Option.Call
    else:
        kind = ql.Option.Put
           
    payoff = ql.PlainVanillaPayoff(kind, strike) # what it pays
    exercise = ql.AmericanExercise(today, end) # when can it be exercised
    option = ql.VanillaOption(payoff, exercise)
    
    # transform dividends into the correct format, quantlib cant read pandas df
    dates = []
    for d in dividends["ex_date"]:
        dates.append(ql.Date(d, "%Y-%m-%d"))
    amounts = list(dividends["amount_raw"])
    schedule = ql.DividendVector(dates, amounts)
    
    # give us the price respective to the volatility we had picked above
    engine = ql.FdBlackScholesVanillaEngine(process, schedule, 400, 400) # the numbers represent the amount of steps in the search grid
    option.setPricingEngine(engine)

    # we want the volatility whose price equals the market price "mid" so we look for the volatility where "model price minus market price" is zero. 
    def gap(v):  # helper function, if the volatility was v, how far would the model's price be from the market's price?
        vol.setValue(v)
        return option.NPV() - mid
    
    iv = brentq(gap, 0.01, 3.0, xtol=1e-7) #  brentq : given a function, find the input that makes the function return zero. 
    return iv
    
# now given a day, return that day's contracts with the implied volatility of each
def days_volatility(options, calendar, rates, dividends, day):
    contracts = pick_contract(day,options,calendar)  # take the contracts
    if contracts is None :
        return None
    rates = return_rate(day,rates) # take the rates
    
    # collect the volatilities of the usable contracts
    collected_volatitiles = []  
    for index, row in contracts.iterrows():
        row_div = return_div(day, row["expiration"], dividends) 
        row_vol = implied_volatility(day, row["expiration"], row["side"], row["strike"], row["mid"], row["underlyingPrice"], rates, row_div)
        collected_volatitiles.append(row_vol) 

    contracts["iv"] = collected_volatitiles  # create a new iv column inside the contracts table, and have its values be the collected volatilities
    return contracts 
    
# what we want to compute now is, given the day's contracts with their volatilities, return one number, the 11-day implied volatility

def kept_rows( days_volatility):  
    kr = days_volatility.groupby("expiration")[["iv","trading_days","dte"]].mean() 
    # the current iv we have is in yearly figures, we want to showcase specifically the iv for the duration of the forecast
    w = kr["iv"] **2
    days_left = kr["dte"]/365 
    kr["w"] = w * days_left  # add the new corresponding variance as a new column to kr
    
    tde1 =  kr["trading_days"].iloc[0]      #trading days till expiry for the first row
    w1= kr["w"].iloc[0]                        # variance of the first row
    tde2 = kr["trading_days"].iloc[-1]          # same but last row
    w2 = kr["w"].iloc[-1]                           # //
    
    # so now the issue is that we rarely have an expiry at exactly 11 trading days, so what we can do is we can take the one just below and the one just above, and estimate the variance at 11 days on the straight line between them. When one expiry is exactly at 11, it is used alone. 
    if  tde1 == tde2 :
        w11 = w1
    else :
        covered_days = (11 - tde1) / ( tde2 - tde1) # # how many days from the first expiry to 11 /  how many days from the first expiry to the second
        w11 = (w2- w1) * covered_days + w1
    iv11 = math.sqrt((252/11)*w11)
    return iv11


# so far the functions give the figure of one day so here we run them on every day of the data, for each day we take that day's options, compute its 11-day implied volatility and keep it in a list with its date
if __name__ == "__main__":   # so that this part of file is ran only directly 
    results = []
    for day, day_options in options.groupby("date") :
        contracts = days_volatility (day_options, calendar, rates, dividends, day)
        if contracts is None :
            continue   # stop here for this day and move to the next
    
        contracts = kept_rows(contracts)
        iv11 = contracts
        results.append([day,iv11])

    table = pd.DataFrame(results, columns=["date", "iv"])          # the list becomes a table with two named columns
    table.to_sql("iv_11", con, if_exists="replace", index=False)   # add the table to the connected sql file



    