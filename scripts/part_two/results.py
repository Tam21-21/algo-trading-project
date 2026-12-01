import pandas as pd
import sqlite3 as sql
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import gaussian_kde
from sklearn.metrics import precision_score, recall_score, roc_auc_score

DB = Path(__file__).resolve().parents[2] / "data" / "aapl.sqlite"
con = sql.connect(DB)

# settings: first and last signal day of each period (a period with no saved trades yet is skipped)
periods = {"train": ("2014-01-02", "2021-12-14"), "test1": ("2022-01-03", "2023-12-13"), "test2": ("2024-01-02", "2026-10-16")}
start = 100000      # the account at the start of each period
pictured = 12       # the expiry setting shown in the picture
pictured_gap = 0.05 # the minimum gap shown in the picture: the one chosen on train
pictured_line = {"test2": "strap + cost rule"}   # the picture of a period shows the straddle, unless another line is named here (test 2: the best of its four lines)
folder = Path(__file__).resolve().parent     # the pictures are saved beside this file
# what the streamlit page shows is also saved in one small file, so the page runs without the big database
app_file = sql.connect(Path(__file__).resolve().parents[2] / "streamlit_plot" / "part_two_results.sqlite")
pd.read_sql("SELECT date, forecast, iv, target FROM forecast_11 ORDER BY date ASC", con).to_sql("forecast", app_file, if_exists="replace", index=False)

stock = pd.read_sql("SELECT date, close_adj FROM daily ORDER BY date ASC", con)
stock["date"] = pd.to_datetime(stock["date"])
stock = stock.set_index("date")["close_adj"]

rates = pd.read_sql("SELECT date, m1 FROM treasury_yield_curve ORDER BY date ASC", con)
rates["date"] = pd.to_datetime(rates["date"])
cash = rates.set_index("date")["m1"].resample("ME").mean() / 100 / 12                              # what cash earned each month (1-month Treasury rate)
saved = pd.read_sql("SELECT name FROM sqlite_master WHERE type = 'table'", con)["name"].tolist()   # the tables that exist

days = pd.read_sql("SELECT date FROM daily ORDER BY date ASC", con)["date"].tolist()
position = {}
for k in range(len(days)):
    position[days[k]] = k

take_profit = {"time": "none", "3,1": "3x vol", "2,1": "2x vol", "3,2": "3x vol", "2,2": "2x vol", "3,none": "3x vol", "2,none": "2x vol"}

stop_loss = {"time": "none", "3,1": "1x vol", "2,1": "1x vol", "3,2": "2x vol", "2,2": "2x vol", "3,none": "none", "2,none": "none"}

picture_titles = {"time": "no take profit, no stop loss", "3,none": "take profit 3x vol, no stop loss", "2,none": "take profit 2x vol, no stop loss", "3,2": "take profit 3x vol, stop loss 2x vol", "2,2": "take profit 2x vol, stop loss 2x vol", "3,1": "take profit 3x vol, stop loss 1x vol", "2,1": "take profit 2x vol, stop loss 1x vol"}

period_names = {"train": "Train, 2014 to 2021", "test1": "Test 1, 2022 to 2023", "test2": "Test 2, 2024 to 2026"}
loss_color = "#eb6834"
gain_color = "#2a78d6"
ink = "#0b0b0b"
soft = "#52514e"
surface = "#fcfcfb"

print("""

  The strategy buys a call and a put on Apple when our forecasted volatility says Apple will move
  more than the market's implied. Every version sells after 10 trading days at the latest.

  min gap            we buy only when our forecast is above the market's implied volatility by at least this much
                     "-" = no signal at all

  take profit        sell earlier, once the straddle has hit the Take Profit barrier

  stop loss          sell earlier, once the straddle has hit the Stop Loss barrier

  trades taken       "all" = Meta labeling wasnt used to decide if we want to trade
                     "accepted" = trade probability was > 0.5
                     "no signal" = a straddle bought on every allowed day, the signal is ignored
                     (the reference: it shows what the signal adds)
                     "cost rule" = we also ask that the gap is strictly above what the trade costs that day
                     "strap + cost rule" = the same with 2 calls and 1 put, a lean to the upside

  trades             number of trades

  avg gain per trade average gain or loss of one trade, as a share of the price paid for the straddle

  win rate           winning trades / trades

  uptrend            share of the trades during which Apple's price rose, from the evening we buy to the
                     evening we sell (dividends counted)

  downtrend          share of the trades during which it did not rise. uptrend + downtrend = 100%

  avg cost per trade what it costs to get in and out of one trade: the gap between the ask and the bid plus the
                     broker fee, as a share of the price. it is already inside every other number

  pnl                dollars gained or lost over the whole period

  total return       total return over the tested period

  sharpe             return per unit of risk ( here not as accurate since a lot of money sits idle and doesnt earn
                     interest)

  max drawdown       the largest fall of the account from an earlier high

  skew               above 0 = many small losses and a few large gains, typical of a straddle strategy

  kurtosis           3 = a bell curve, higher means theres more extreme trades

  trades a year      how many trades a year

  idle days a year   market days with no positions open

  buy and hold       the same 100,000 dollars put in Apple shares on the first day and left there



  Logistic Regression (model 2):
  
  true positives     trades it accepted that made money

  false positives    trades it accepted that lost money

  false negatives    trades it rejected that made money

  true negatives     trades it rejected that lost money

  precision          of the trades it accepted, the share that made money

  recall             of the trades that made money, the share it accepted
                     
  auc                how well it ranks winning trades above losing ones,
                     0.5 means its random while 1 means perfect 

  
""")

# the measures of one list of trades (one setting, with or without the model)
# evenings = what each trade was worth at the bid every evening it was open, so a fall during a trade is seen
def measures(rows, evenings, months, years, market_days, period_days, key):
    account = start                                                # the account at the start, then after each sale: 10% per trade, whole straddles
    daily = {}                                                     # the account every evening, the open straddle counted at its bid
    for t in rows.index:
        cost = rows.loc[t, "cost"]
        number = (0.1 * account) // (cost * 100)
        for day, worth in evenings[(rows.loc[t, "min_days"], rows.loc[t, "min_gap"], rows.loc[t, "rule"], rows.loc[t, "date"])]:
            daily[day] = account + number * 100 * (worth - cost)
        account = account + number * 100 * rows.loc[t, "profit"]
        daily[rows.loc[t, "exit_day"]] = account                   # sold: the account after the sale
    daily = pd.Series(daily, dtype=float).reindex(period_days).ffill().fillna(start)               # every market day of the period
    value = pd.Series(daily.values, index=pd.to_datetime(daily.index))
    value = value.resample("ME").last().reindex(months).ffill().fillna(start)                      # the account at each month end
    excess = value.pct_change().dropna() - cash.reindex(months[1:])                                # the return of each month, above what cash earned
    curves[key] = daily                                            # kept for the streamlit page
    r = rows["return"]
    held = 0
    for a, b in zip(rows["entry_day"], rows["exit_day"]):
        held = held + position[b] - position[a]
    bought = stock.reindex(pd.to_datetime(rows["entry_day"])).values                               # Apple the evening we buy
    sold = stock.reindex(pd.to_datetime(rows["exit_day"])).values                                  # Apple the evening we sell
    return [len(rows), r.mean(), rows["label"].mean(),
            (sold > bought).mean(),                                # uptrend: share of the trades during which Apple went up
            1 - (sold > bought).mean(),                            # downtrend: the rest, so the two add up to 100%
            (rows["spread"] + rows["fee"] / (rows["cost"] * 100)).mean(),   # cost of one trade: gap between ask and bid + broker fee, as a share of the price
            account, account / start - 1,
            excess.mean() / excess.std() * np.sqrt(12),            # yearly sharpe ratio
            (daily / daily.cummax() - 1).min(),                    # max drawdown: largest fall of the account from a previous high, seen every evening
            r.skew(), r.kurt() + 3,                                # skewness and kurtosis of the trade returns 
            len(rows) / years,                                     # trades a year
            (market_days - held) / years]

columns = ["expiry", "min gap", "exit rule", "model", "trades", "avg gain per trade", "win rate", "uptrend", "downtrend", "avg cost per trade", "account", "total return", "sharpe", "max drawdown", "skew", "kurtosis", "trades a year", "idle days a year"]
heads_1 = ["min", "take", "stop", "trades", "trades", "avg gain", "win rate", "uptrend", "downtrend", "avg cost", "pnl", "total", "sharpe", "max", "skew", "kurtosis", "trades", "idle days"]
heads_2 = ["gap", "profit", "loss", "taken", "", "per trade", "", "", "", "per trade", "", "return", "", "drawdown", "", "", "a year", "a year"]
widths = [4, 6, 6, 17, 6, 9, 8, 7, 9, 9, 8, 7, 6, 8, 5, 8, 6, 9]

# the evenings of each trade: (expiry setting, minimum gap, exit rule, signal day) -> list of (day, worth at the bid)
def by_trade(table):
    out = {}
    for key, rows in table.groupby(["min_days", "min_gap", "rule", "date"], sort=False):
        out[key] = list(zip(rows["day"], rows["worth"]))
    return out

hold_heads_1 = ["", "account", "pnl", "total", "sharpe", "max"]
hold_heads_2 = ["", "at the end", "", "return", "", "drawdown"]
hold_widths = [18, 14, 12, 12, 10, 12]

model_heads_1 = ["take", "stop", "all", "accepted", "true", "false", "rejected", "false", "true", "win rate", "precision", "recall", "auc"]
model_heads_2 = ["profit", "loss", "trades", "trades", "positives", "positives", "trades", "negatives", "negatives", "all trades", "", "", ""]
model_widths = [6, 6, 6, 8, 9, 9, 8, 9, 9, 10, 9, 6, 5]

def show(first, second, sizes, rows):
    for line in [first, second] + rows:
        text = "  "
        for k in range(len(sizes)):
            text = text + str(line[k]).rjust(sizes[k]) + "  "
        print(text.rstrip())
        if line != first:
            print()

for period in periods:
    if "trades_a_" + period not in saved:
        continue
    first_day, last_day = periods[period]
    trades = pd.read_sql("SELECT * FROM trades_a_" + period, con)                                  # every trade: no model
    evenings = by_trade(pd.read_sql("SELECT * FROM daily_trades_a_" + period, con))
    model = None
    if "model_a_" + period in saved:
        judged = pd.read_sql("SELECT * FROM model_a_" + period, con)
        model = judged[judged["yes"] == 1]             # the trades the second model said yes to
    others = []                                        # the other versions, each one shown when its trades are saved
    for label, name in [("no signal", "reference_a_"), ("cost rule", "trades_cost_"), ("strap + cost rule", "trades_strap_")]:
        if name + period in saved:
            others.append([label, pd.read_sql("SELECT * FROM " + name + period, con), by_trade(pd.read_sql("SELECT * FROM daily_" + name + period, con))])
    last_sale = max(last_day, trades["exit_day"].max())                                            # the last trade is sold a few days after the last signal day
    for label, other, other_evenings in others:
        last_sale = max(last_sale, other["exit_day"].max())
    months = pd.date_range(pd.Timestamp(first_day) - pd.offsets.MonthEnd(1), pd.Timestamp(last_sale) + pd.offsets.MonthEnd(0), freq="ME")   # every month end, from the one before the first day
    years = len(months[1:]) / 12
    period_days = []                                                                               # the market days of the period
    for d in days:
        if first_day <= d <= str(months[-1].date()):
            period_days.append(d)
    market_days = len(period_days)

    lines = []
    curves = {}                                        # the account every evening of every line of this period
    for (min_days, min_gap, rule), rows in trades.groupby(["min_days", "min_gap", "rule"], sort=False):
        lines.append([min_days, "{:.0%}".format(min_gap), rule, "all"] + measures(rows, evenings, months, years, market_days, period_days, ("all", min_days, min_gap, rule)))
        if model is not None:
            kept = model[(model["min_days"] == min_days) & (model["min_gap"] == min_gap) & (model["rule"] == rule)]
            if len(kept) > 0:
                lines.append([min_days, "{:.0%}".format(min_gap), rule, "accepted"] + measures(kept, evenings, months, years, market_days, period_days, ("accepted", min_days, min_gap, rule)))
    for label, other, other_evenings in others:
        for (min_days, min_gap, rule), rows in other.groupby(["min_days", "min_gap", "rule"], sort=False):
            shown_gap = "-" if label == "no signal" else "{:.0%}".format(min_gap)                   # the reference has no signal, so no minimum gap
            lines.append([min_days, shown_gap, rule, label] + measures(rows, other_evenings, months, years, market_days, period_days, (label, min_days, min_gap, rule)))
    numbers = pd.DataFrame(lines, columns=columns)
    numbers.insert(numbers.columns.get_loc("account") + 1, "pnl", numbers["account"] - start)
    numbers = numbers.sort_values(["expiry", "sharpe"], ascending=[True, False])

    held = stock[first_day:months[-1]]
    held = start * held / held.iloc[0]
    value = held.resample("ME").last().reindex(months).fillna(start)
    excess = value.pct_change().dropna() - cash.reindex(months[1:])
    hold_account = held.iloc[-1]
    hold_sharpe = excess.mean() / excess.std() * np.sqrt(12)
    hold_fall = (held / held.cummax() - 1).min()

    table = numbers.copy()
    table.insert(2, "take profit", table["exit rule"].map(take_profit))
    table.insert(3, "stop loss", table["exit rule"].map(stop_loss))
    table["avg gain per trade"] = table["avg gain per trade"].map("{:+.1%}".format)
    table["win rate"] = table["win rate"].map("{:.0%}".format)
    table["uptrend"] = table["uptrend"].map("{:.0%}".format)
    table["downtrend"] = table["downtrend"].map("{:.0%}".format)
    table["avg cost per trade"] = table["avg cost per trade"].map("{:.1%}".format)
    table["pnl"] = table["pnl"].map("{:+,.0f}".format)
    table["total return"] = table["total return"].map("{:+.1%}".format)
    table["sharpe"] = table["sharpe"].map("{:+.2f}".format)
    table["max drawdown"] = table["max drawdown"].map("{:.1%}".format)
    table["skew"] = table["skew"].map("{:.2f}".format)
    table["kurtosis"] = table["kurtosis"].map("{:.2f}".format)
    table["trades a year"] = table["trades a year"].map("{:.0f}".format)
    table["idle days a year"] = table["idle days a year"].map("{:.0f}".format)

    print("\n\n" + "=" * 126)
    print("  " + period.upper() + "   signal days " + first_day + " to " + last_day + "   (" + str(round(years, 1)) + " years)   every account starts at " + "{:,}".format(start) + " dollars")
    print("=" * 126)
    for expiry in table["expiry"].unique():
        print("\n\n  STRADDLES WITH AT LEAST " + str(expiry) + " TRADING DAYS LEFT TO EXPIRY\n")
        show(heads_1, heads_2, widths, table[table["expiry"] == expiry].drop(columns=["expiry", "exit rule", "account"]).values.tolist())
    print("\n\n  FOR COMPARISON\n")
    show(hold_heads_1, hold_heads_2, hold_widths, [["buy and hold Apple", "{:,.0f}".format(hold_account), "{:+,.0f}".format(hold_account - start), "{:+.1%}".format(hold_account / start - 1), "{:+.2f}".format(hold_sharpe), "{:.1%}".format(hold_fall)]])

    # for the streamlit page: the numbers of every line, and for the lines of the pictured expiry and gap with the time limit alone, the account every evening and the trades
    numbers.to_sql("summary_" + period, app_file, if_exists="replace", index=False)
    account_lines = {"buy and hold Apple": held.reindex(pd.to_datetime(period_days)).ffill().values}
    trade_lines = []
    sources = [["all", trades], ["accepted", model]] + [[label, other] for label, other, other_evenings in others]
    for label, table_of in sources:
        gap_of = 0 if label == "no signal" else pictured_gap
        if table_of is None or (label, pictured, gap_of, "time") not in curves:
            continue
        account_lines[label] = curves[(label, pictured, gap_of, "time")].values
        rows = table_of[(table_of["min_days"] == pictured) & (table_of["min_gap"] == gap_of) & (table_of["rule"] == "time")]
        trade_lines.append(rows[["date", "entry_day", "exit_day", "expiration", "strike", "cost", "received", "return", "spread", "fee"]].assign(line=label))
    pd.DataFrame(account_lines, index=period_days).rename_axis("date").reset_index().to_sql("accounts_" + period, app_file, if_exists="replace", index=False)
    pd.concat(trade_lines).to_sql("trades_" + period, app_file, if_exists="replace", index=False)

    if model is not None:
        scores = []
        for (min_days, rule), rows in judged.groupby(["min_days", "rule"], sort=False):
            yes = rows[rows["yes"] == 1]
            no = rows[rows["yes"] == 0]
            scores.append([take_profit[rule], stop_loss[rule], len(rows), len(yes), yes["label"].sum(), len(yes) - yes["label"].sum(), len(no), no["label"].sum(), len(no) - no["label"].sum(), "{:.0%}".format(rows["label"].mean()),
                           "{:.0%}".format(precision_score(rows["label"], rows["yes"])), "{:.0%}".format(recall_score(rows["label"], rows["yes"])),
                           "{:.2f}".format(roc_auc_score(rows["label"], rows["probability"]))])
        print("\n\n  Logistic regression (model 2 ):\n")
        show(model_heads_1, model_heads_2, model_widths, scores)
        pd.DataFrame(scores, columns=["take profit", "stop loss", "all trades", "accepted trades", "true positives", "false positives", "rejected trades", "false negatives", "true negatives", "win rate all trades", "precision", "recall", "auc"]).to_sql("model_" + period, app_file, if_exists="replace", index=False)

    # the picture: how the returns of the trades are spread, one panel per exit rule
    pictured_trades = trades                                                                       # the straddle
    for label, other, other_evenings in others:
        if label == pictured_line.get(period):
            pictured_trades = other                                                                # the line named in the settings
    strap_shown = pictured_trades is not trades
    gap_shown = pictured_gap if pictured_gap in pictured_trades["min_gap"].values else pictured_trades["min_gap"].min()   # a test period has only the gap chosen on train
    shown = pictured_trades[(pictured_trades["min_days"] == pictured) & (pictured_trades["min_gap"] == gap_shown)]
    width = 0.1                                                                                    # each bar covers 10 points of return
    edges = np.arange(-1, max(2.6, shown["return"].max()) + width, width)                          # from -100% to the best trade
    middle = edges[:-1] + width / 2
    rules_shown = [rule for rule in picture_titles if rule in shown["rule"].values]                # test 2 only has the time limit
    places = len(rules_shown) + 1                                                                  # one panel per exit rule, and one place for the key
    across = min(4, places)
    down = -(-places // across)
    figure, panels = plt.subplots(down, across, figsize=(max(4.25 * across, 13), 4.1 * down + (1.2 if down == 1 else 0)), sharex=True, sharey=True, facecolor=surface, squeeze=False)
    panels = panels.flatten()
    for k in range(len(rules_shown)):
        rule = rules_shown[k]
        ax = panels[k]
        ax.set_facecolor(surface)
        r = shown[shown["rule"] == rule]["return"]
        share = np.histogram(r, bins=edges)[0] / len(r)                                            # share of the trades in each bar
        ax.bar(middle[middle < 0], share[middle < 0], width=width * 0.88, color=loss_color)        # trades that lost money
        ax.bar(middle[middle > 0], share[middle > 0], width=width * 0.88, color=gain_color)        # trades that made money
        x = np.linspace(-1, edges[-1], 400)
        ax.plot(x, gaussian_kde(r)(x) * width, color=ink, linewidth=1.6)                           # the smoothed shape of the bars
        ax.axvline(0, color="#c9c8c3", linewidth=1)                                                # the line between losers and winners
        ax.axvline(r.mean(), color=ink, linewidth=1.2, linestyle="--")                             # the average return
        ax.set_title(picture_titles[rule], loc="left", fontsize=11.5, color=ink, fontweight="bold", pad=8)
        note = str(len(r)) + " trades\naverage " + "{:+.1%}".format(r.mean()) + "\nmedian " + "{:+.1%}".format(r.median()) + "\nwin rate " + "{:.0%}".format((r > 0).mean()) + "\nbest " + "{:+.0%}".format(r.max()) + "\nworst " + "{:+.0%}".format(r.min())
        ax.text(0.97, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=10, color=soft, linespacing=1.5, bbox=dict(facecolor=surface, edgecolor="none", pad=3))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(-1.05, edges[-1])
        ax.set_xticks([-1, 0, 1, 2])
        ax.tick_params(colors=soft, labelsize=9.5, length=0, labelbottom=True)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c9c8c3")
        ax.set_xlabel("Trade returns", color=soft, fontsize=10)
        if k % across == 0:
            ax.set_ylabel("Percentage of trades", color=soft, fontsize=10)
    for k in range(len(rules_shown), len(panels)):                                                 # the places with no panel
        panels[k].remove()
    key = figure.add_subplot(down, across, places)                                                 # the place after the last panel holds the key
    key.axis("off")
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.text(0.02, 0.92, "How to read a panel", fontsize=11.5, fontweight="bold", color=ink, va="top")
    key.add_patch(plt.Rectangle((0.025, 0.71), 0.05, 0.05, color=loss_color))
    key.text(0.13, 0.735, "trades that lost money", fontsize=10, color=soft, va="center")
    key.add_patch(plt.Rectangle((0.025, 0.60), 0.05, 0.05, color=gain_color))
    key.text(0.13, 0.625, "trades that made money", fontsize=10, color=soft, va="center")
    key.plot([0.025, 0.075], [0.515, 0.515], color=ink, linewidth=1.6)
    key.text(0.13, 0.515, "smoothed shape of the bars", fontsize=10, color=soft, va="center")
    key.plot([0.05, 0.05], [0.38, 0.44], color=ink, linewidth=1.2, linestyle="--")
    key.text(0.13, 0.41, "average return", fontsize=10, color=soft, va="center")
    most = "-100% is the most a strap can lose:\nthe sum of the three premiums." if strap_shown else "-100% is the most a straddle can lose:\nthe sum of both premiums."
    key.text(0.02, 0.27, "Return = money received / money paid - 1,\nbought at the ask, sold at the bid.\n" + most, fontsize=10, color=soft, va="top", linespacing=1.5)
    figure.suptitle(period_names[period] + ": how the returns of the trades are spread", x=0.012, ha="left", fontsize=15, fontweight="bold", color=ink)
    caption = "Straddles with at least " + str(pictured) + " trading days left to expiry, minimum gap " + "{:.0%}".format(gap_shown) + ", every trade taken (no second model). One panel per exit rule."
    if strap_shown:
        caption = "The strap (2 calls and 1 put) with the cost rule, the best of the four lines. At least " + str(pictured) + " trading days left to expiry, minimum gap " + "{:.0%}".format(gap_shown) + "."
    figure.text(0.012, 0.925 if down > 1 else 0.89, caption, fontsize=11, color=soft)
    figure.tight_layout(rect=(0, 0, 1, 0.94 if down > 1 else 0.84), h_pad=2.5, w_pad=1.5)
    figure.savefig(folder / ("results_" + period + ".png"), dpi=120, facecolor=surface)
    plt.close(figure)
