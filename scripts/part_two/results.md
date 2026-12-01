# Results of the straddle strategy

The strategy buys a call and a put on Apple (a straddle) when our forecasted volatility says Apple will move more than the market's implied. Every version sells after 10 trading days at the latest.

## How to read the tables

| Column             | Meaning                                                                                                    |
|:-------------------|:-----------------------------------------------------------------------------------------------------------|
| min gap            | we buy only when our forecast is above the market's implied volatility by at least this much (5% = the forecast is at least 5% higher). "-" = no signal at all |
| take profit        | sell earlier, once the straddle has hit the Take Profit barrier                                            |
| stop loss          | sell earlier, once the straddle has hit the Stop Loss barrier                                              |
| trades taken       | "all" = Meta labeling wasnt used to decide if we want to trade<br>"accepted" = trade probability was > 0.5<br>"no signal" = a straddle bought on every allowed day, the signal is ignored (the reference: it shows what the signal adds)<br>"cost rule" = we also ask that the gap is strictly above what the trade costs that day<br>"strap + cost rule" = the same with 2 calls and 1 put, a lean to the upside |
| trades             | number of trades                                                                                           |
| avg gain per trade | average gain or loss of one trade, as a share of the price paid for the straddle                           |
| win rate           | winning trades / trades                                                                                    |
| uptrend            | share of the trades during which Apple's price rose, from the evening we buy to the evening we sell (dividends counted) |
| downtrend          | share of the trades during which it did not rise. uptrend + downtrend = 100% |
| avg cost per trade | what it costs to get in and out of one trade: the gap between the ask and the bid plus the broker fee, as a share of the price. It is already inside every other number |
| pnl                | dollars gained or lost over the whole period                                                               |
| total return       | total return over the tested period                                                                        |
| sharpe             | return per unit of risk ( here not as accurate since a lot of money sits idle and doesnt earn interest)    |
| max drawdown       | the largest fall of the account from an earlier high                                                       |
| skew               | above 0 = many small losses and a few large gains, typical of a straddle strategy                          |
| kurtosis           | 3 = a bell curve, higher means theres more extreme trades                                                  |
| trades a year      | how many trades a year                                                                                     |
| idle days a year   | market days with no positions open                                                                         |
| buy and hold       | the same 100,000 dollars put in Apple shares on the first day and left there                               |

### Logistic Regression (model 2)

| Column          | Meaning                                                                                        |
|:----------------|:-----------------------------------------------------------------------------------------------|
| true positives  | trades it accepted that made money                                                             |
| false positives | trades it accepted that lost money                                                             |
| false negatives | trades it rejected that made money                                                             |
| true negatives  | trades it rejected that lost money                                                             |
| precision       | of the trades it accepted, the share that made money                                           |
| recall          | of the trades that made money, the share it accepted                                           |
| auc             | how well it ranks winning trades above losing ones, 0.5 means its random while 1 means perfect |


## How the strategy works

| Point | What we do | Why |
|:--|:--|:--|
| Forecast | A HAR model in logs (Corsi 2009): it guesses the volatility of the next days from the volatility of the last day, the last week and the last month, measured on 5 minute prices. It is fitted again every day, on past days only | It is our own opinion, built only from what Apple did |
| What we removed | The first version also gave the model the market's implied volatility as an input. The model then put almost all its weight on it (0.885) and our forecast became a copy of the market's figure (correlation 0.99). The signal was on 74% of the train days | Comparing the market with a copy of itself is not a signal. Without that input the correlation is 0.75 |
| Same days | The forecast and the implied volatility both cover the 11 trading days t+1 to t+11: the day we wait for the buy and the 10 days we hold | The two numbers we compare must talk about the same days |
| Back from logs | The correction is done on the volatility itself, the number we compare | On the train years the forecast averages 25.0%, the implied volatility 25.6% and what really happened 25.5% |
| How good the forecast is | Error score (qlike, lower is better) on the train years: 0.33 for our forecast, 0.21 for the implied volatility | The market's figure forecasts better than we do. We keep our forecast anyway: the strategy is a bet that our disagreement is worth something |
| Signal | We buy when the forecast is above the implied volatility by at least a minimum gap. Four gaps were tested on train: 0%, 1%, 3% and 5% | A trade costs about 4.4% of its price to get in and out, so a small disagreement cannot pay for it |
| Chosen for the tests | The 12 day setting and the 5% gap, both chosen after the train results | They are choices made on train, so the test periods are there to judge them |
| Costs | We buy at the ask and sell at the bid. A broker fee of 0.65 dollar per contract and per order is counted (Interactive Brokers fixed plan), so 2.60 dollars for a straddle bought and sold. Exchange and regulatory fees are not counted | The costs are inside every result, and shown in their own column |
| Max drawdown and sharpe | The account is valued every evening, the open straddle counted at its bid | A fall during a trade is seen, as it is for buy and hold |
| Reference | The same straddle bought on every allowed day, with the signal ignored ("no signal") | It shows what the signal adds |
| No quote on the last day | The trade is sold on the next day that has a quote | It happened on two days of the train years, 2018-10-12 and 2019-09-30, where our data has no usable quote. The trades that ended there were sold one day later. It did not happen on test 1 or test 2 |

## Train: signal days 2014-01-02 to 2021-12-14 (8.0 years), every account starts at 100,000 dollars.

### Straddles with at least 12 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5% | none | none | all | 143 | +2.8% | 44% | 61% | 39% | 4.4% | +25,366 | +25.4% | +0.20 | -36.6% | 1.17 | 4.33 | 18 | 73 |
| 3% | 3x vol | none | all | 159 | +2.3% | 45% | 63% | 37% | 4.5% | +17,410 | +17.4% | +0.16 | -39.3% | 0.64 | 2.71 | 20 | 72 |
| 1% | none | none | all | 150 | +2.2% | 43% | 62% | 38% | 4.3% | +14,721 | +14.7% | +0.15 | -42.0% | 1.30 | 4.76 | 19 | 64 |
| 5% | 3x vol | none | all | 156 | +2.1% | 45% | 63% | 37% | 4.4% | +15,594 | +15.6% | +0.15 | -42.0% | 0.70 | 2.86 | 20 | 74 |
| 3% | none | none | all | 145 | +2.0% | 43% | 61% | 39% | 4.6% | +10,644 | +10.6% | +0.13 | -38.3% | 1.22 | 4.57 | 18 | 70 |
| 0% | none | none | all | 152 | +1.2% | 41% | 62% | 38% | 4.3% | +720 | +0.7% | +0.08 | -37.5% | 1.35 | 4.96 | 19 | 62 |
| 1% | 3x vol | none | all | 161 | +1.0% | 45% | 65% | 35% | 4.3% | -6,279 | -6.3% | +0.00 | -47.2% | 0.69 | 2.89 | 20 | 69 |
| 3% | 2x vol | none | all | 165 | +0.5% | 47% | 62% | 38% | 4.5% | -6,877 | -6.9% | -0.02 | -45.9% | 0.16 | 1.76 | 21 | 72 |
| 0% | 3x vol | none | all | 163 | +0.4% | 44% | 65% | 35% | 4.4% | -12,479 | -12.5% | -0.04 | -45.2% | 0.72 | 2.92 | 20 | 67 |
| 5% | 2x vol | none | all | 159 | +0.2% | 48% | 64% | 36% | 4.5% | -9,047 | -9.0% | -0.04 | -44.2% | 0.12 | 1.68 | 20 | 79 |
| - | 3x vol | none | no signal | 190 | -0.5% | 39% | 63% | 37% | 4.6% | -22,108 | -22.1% | -0.12 | -41.2% | 0.89 | 3.24 | 24 | 31 |
| 1% | 2x vol | none | all | 169 | -0.3% | 46% | 64% | 36% | 4.5% | -19,715 | -19.7% | -0.13 | -51.0% | 0.31 | 2.18 | 21 | 68 |
| 5% | 2x vol | 2x vol | all | 186 | -0.9% | 41% | 65% | 35% | 5.0% | -25,717 | -25.7% | -0.17 | -44.8% | 0.61 | 2.18 | 23 | 78 |
| 0% | 2x vol | none | all | 171 | -0.9% | 46% | 64% | 36% | 4.5% | -27,862 | -27.9% | -0.20 | -50.0% | 0.33 | 2.17 | 21 | 66 |
| - | 2x vol | none | no signal | 199 | -1.6% | 43% | 60% | 40% | 4.8% | -38,824 | -38.8% | -0.30 | -51.0% | 0.37 | 2.04 | 25 | 32 |
| 3% | 2x vol | 2x vol | all | 194 | -1.6% | 41% | 63% | 37% | 4.8% | -37,874 | -37.9% | -0.30 | -52.6% | 0.67 | 2.32 | 24 | 70 |
| 5% | 3x vol | 2x vol | all | 177 | -2.2% | 36% | 62% | 38% | 4.8% | -43,960 | -44.0% | -0.31 | -59.3% | 1.07 | 3.19 | 22 | 75 |
| 3% | 3x vol | 2x vol | all | 183 | -2.6% | 36% | 61% | 39% | 4.7% | -46,820 | -46.8% | -0.33 | -61.8% | 1.07 | 3.17 | 23 | 70 |
| - | none | none | no signal | 180 | -3.3% | 34% | 61% | 39% | 4.8% | -53,578 | -53.6% | -0.43 | -59.9% | 1.72 | 6.54 | 22 | 27 |
| 3% | 2x vol | 1x vol | all | 269 | -2.6% | 29% | 57% | 43% | 4.4% | -54,250 | -54.2% | -0.49 | -61.8% | 1.26 | 3.32 | 34 | 83 |
| 3% | 3x vol | 1x vol | all | 254 | -3.5% | 24% | 55% | 45% | 4.4% | -61,101 | -61.1% | -0.53 | -71.1% | 1.71 | 4.97 | 32 | 80 |
| 1% | 3x vol | 2x vol | all | 185 | -4.4% | 34% | 61% | 39% | 4.7% | -59,882 | -59.9% | -0.53 | -65.2% | 1.11 | 3.27 | 23 | 67 |
| 5% | 2x vol | 1x vol | all | 257 | -2.8% | 29% | 56% | 44% | 4.5% | -55,823 | -55.8% | -0.55 | -59.2% | 1.25 | 3.45 | 32 | 90 |
| 5% | 3x vol | 1x vol | all | 245 | -3.6% | 23% | 55% | 45% | 4.5% | -63,384 | -63.4% | -0.59 | -71.4% | 1.77 | 5.30 | 31 | 84 |
| - | 3x vol | 1x vol | no signal | 317 | -3.3% | 24% | 57% | 43% | 5.0% | -69,263 | -69.3% | -0.61 | -73.2% | 1.83 | 5.63 | 40 | 31 |
| 1% | 2x vol | 2x vol | all | 193 | -4.3% | 37% | 62% | 38% | 5.1% | -59,476 | -59.5% | -0.61 | -65.2% | 0.72 | 2.17 | 24 | 67 |
| 0% | 3x vol | 2x vol | all | 189 | -5.5% | 32% | 61% | 39% | 4.7% | -68,305 | -68.3% | -0.66 | -72.4% | 1.14 | 3.29 | 24 | 64 |
| - | 3x vol | 2x vol | no signal | 216 | -5.2% | 31% | 62% | 38% | 5.2% | -69,607 | -69.6% | -0.72 | -70.6% | 1.18 | 3.54 | 27 | 33 |
| 0% | 2x vol | 2x vol | all | 197 | -5.3% | 36% | 62% | 38% | 5.1% | -67,114 | -67.1% | -0.73 | -70.6% | 0.76 | 2.21 | 25 | 64 |
| - | 2x vol | 2x vol | no signal | 225 | -5.1% | 36% | 60% | 40% | 5.3% | -67,730 | -67.7% | -0.75 | -69.5% | 0.72 | 2.23 | 28 | 34 |
| 0% | 3x vol | 1x vol | all | 275 | -4.6% | 22% | 56% | 44% | 4.7% | -74,319 | -74.3% | -0.78 | -76.8% | 1.81 | 5.37 | 34 | 71 |
| 1% | 3x vol | 1x vol | all | 265 | -5.0% | 22% | 55% | 45% | 4.6% | -74,385 | -74.4% | -0.80 | -77.1% | 1.86 | 5.58 | 33 | 75 |
| - | 2x vol | 1x vol | no signal | 341 | -4.1% | 27% | 58% | 42% | 5.1% | -74,623 | -74.6% | -0.86 | -77.2% | 1.39 | 4.01 | 43 | 31 |
| 1% | 2x vol | 1x vol | all | 284 | -4.6% | 26% | 58% | 42% | 4.7% | -73,880 | -73.9% | -0.89 | -76.0% | 1.42 | 3.85 | 36 | 78 |
| 0% | 2x vol | 1x vol | all | 294 | -5.1% | 25% | 59% | 41% | 4.8% | -77,363 | -77.4% | -0.98 | -79.4% | 1.46 | 3.94 | 37 | 73 |

### Straddles with at least 17 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5% | none | none | all | 143 | -0.1% | 40% | 61% | 39% | 4.5% | -10,746 | -10.7% | -0.07 | -39.0% | 1.38 | 5.08 | 18 | 73 |
| 5% | 3x vol | none | all | 153 | +0.1% | 42% | 61% | 39% | 4.3% | -6,932 | -6.9% | -0.07 | -39.2% | 0.61 | 2.46 | 19 | 77 |
| 3% | 3x vol | none | all | 157 | +0.0% | 41% | 62% | 38% | 4.4% | -9,246 | -9.2% | -0.09 | -39.2% | 0.57 | 2.34 | 20 | 74 |
| 3% | none | none | all | 145 | -0.5% | 38% | 61% | 39% | 4.8% | -14,284 | -14.3% | -0.09 | -39.9% | 1.43 | 5.26 | 18 | 70 |
| 1% | none | none | all | 150 | -0.7% | 39% | 62% | 38% | 4.8% | -17,190 | -17.2% | -0.11 | -45.6% | 1.38 | 5.07 | 19 | 64 |
| 0% | none | none | all | 152 | -1.3% | 38% | 62% | 38% | 4.7% | -24,195 | -24.2% | -0.18 | -42.7% | 1.46 | 5.34 | 19 | 62 |
| 5% | 2x vol | 2x vol | all | 183 | -0.7% | 39% | 61% | 39% | 4.6% | -20,800 | -20.8% | -0.22 | -38.8% | 0.74 | 2.51 | 23 | 79 |
| 5% | 2x vol | none | all | 160 | -1.0% | 44% | 63% | 37% | 4.6% | -20,463 | -20.5% | -0.24 | -45.7% | 0.38 | 2.22 | 20 | 76 |
| 1% | 3x vol | none | all | 161 | -1.4% | 41% | 64% | 36% | 4.4% | -26,075 | -26.1% | -0.29 | -44.3% | 0.63 | 2.59 | 20 | 69 |
| 0% | 3x vol | none | all | 162 | -1.7% | 41% | 64% | 36% | 4.5% | -30,714 | -30.7% | -0.34 | -47.2% | 0.65 | 2.59 | 20 | 68 |
| 3% | 2x vol | none | all | 165 | -1.4% | 43% | 62% | 38% | 4.5% | -27,998 | -28.0% | -0.37 | -50.0% | 0.30 | 1.94 | 21 | 71 |
| 3% | 2x vol | 2x vol | all | 190 | -1.8% | 38% | 60% | 40% | 4.4% | -35,376 | -35.4% | -0.42 | -49.3% | 0.70 | 2.34 | 24 | 72 |
| 1% | 2x vol | none | all | 168 | -2.3% | 42% | 64% | 36% | 4.6% | -36,453 | -36.5% | -0.47 | -55.8% | 0.40 | 2.29 | 21 | 67 |
| - | 3x vol | none | no signal | 189 | -2.3% | 36% | 61% | 39% | 5.1% | -41,038 | -41.0% | -0.48 | -50.7% | 0.85 | 2.96 | 24 | 31 |
| 5% | 3x vol | 2x vol | all | 178 | -2.8% | 34% | 61% | 39% | 4.6% | -42,110 | -42.1% | -0.50 | -55.8% | 1.02 | 2.81 | 22 | 76 |
| 0% | 2x vol | none | all | 170 | -2.7% | 42% | 64% | 36% | 4.9% | -41,694 | -41.7% | -0.54 | -56.7% | 0.44 | 2.24 | 21 | 65 |
| 3% | 3x vol | 2x vol | all | 182 | -3.2% | 33% | 60% | 40% | 4.8% | -45,423 | -45.4% | -0.54 | -58.2% | 1.03 | 2.79 | 23 | 73 |
| - | 2x vol | none | no signal | 197 | -2.9% | 40% | 61% | 39% | 5.1% | -45,561 | -45.6% | -0.55 | -52.5% | 0.57 | 2.46 | 25 | 33 |
| 3% | 2x vol | 1x vol | all | 278 | -2.3% | 26% | 56% | 44% | 4.4% | -49,544 | -49.5% | -0.59 | -56.9% | 1.46 | 4.14 | 35 | 86 |
| 5% | 2x vol | 1x vol | all | 266 | -2.6% | 26% | 56% | 44% | 4.3% | -51,094 | -51.1% | -0.64 | -55.7% | 1.54 | 4.41 | 33 | 92 |
| - | none | none | no signal | 180 | -4.6% | 31% | 61% | 39% | 5.7% | -57,042 | -57.0% | -0.66 | -61.4% | 1.95 | 7.92 | 22 | 27 |
| 1% | 2x vol | 2x vol | all | 192 | -3.9% | 36% | 60% | 40% | 4.4% | -55,200 | -55.2% | -0.82 | -63.3% | 0.69 | 2.14 | 24 | 69 |
| - | 3x vol | 2x vol | no signal | 220 | -4.6% | 32% | 60% | 40% | 5.9% | -64,434 | -64.4% | -0.84 | -68.0% | 1.08 | 3.11 | 28 | 33 |
| 1% | 3x vol | 2x vol | all | 186 | -5.0% | 32% | 60% | 40% | 4.8% | -59,833 | -59.8% | -0.85 | -66.5% | 1.03 | 2.76 | 23 | 70 |
| 5% | 3x vol | 1x vol | all | 257 | -4.0% | 20% | 54% | 46% | 4.3% | -64,713 | -64.7% | -0.93 | -68.5% | 1.81 | 4.98 | 32 | 89 |
| 3% | 3x vol | 1x vol | all | 268 | -4.2% | 20% | 54% | 46% | 4.5% | -66,614 | -66.6% | -0.93 | -70.3% | 1.81 | 5.04 | 34 | 84 |
| 0% | 3x vol | 2x vol | all | 190 | -5.7% | 32% | 61% | 39% | 4.9% | -65,002 | -65.0% | -0.95 | -70.5% | 1.07 | 2.83 | 24 | 66 |
| 0% | 2x vol | 2x vol | all | 196 | -4.6% | 35% | 61% | 39% | 4.5% | -61,182 | -61.2% | -0.95 | -68.5% | 0.73 | 2.18 | 24 | 66 |
| 1% | 2x vol | 1x vol | all | 294 | -3.9% | 24% | 57% | 43% | 4.8% | -68,870 | -68.9% | -1.01 | -70.3% | 1.57 | 4.65 | 37 | 81 |
| 0% | 2x vol | 1x vol | all | 304 | -4.2% | 23% | 58% | 42% | 5.1% | -71,161 | -71.2% | -1.07 | -72.3% | 1.60 | 4.70 | 38 | 77 |
| - | 2x vol | 2x vol | no signal | 229 | -5.4% | 33% | 62% | 38% | 5.5% | -68,983 | -69.0% | -1.11 | -70.8% | 0.78 | 2.27 | 29 | 33 |
| - | 3x vol | 1x vol | no signal | 357 | -5.0% | 20% | 58% | 42% | 6.0% | -80,267 | -80.3% | -1.16 | -82.5% | 1.78 | 5.03 | 45 | 36 |
| 0% | 3x vol | 1x vol | all | 294 | -5.5% | 19% | 55% | 45% | 5.2% | -76,260 | -76.3% | -1.19 | -77.5% | 1.96 | 5.70 | 37 | 76 |
| 1% | 3x vol | 1x vol | all | 283 | -5.6% | 18% | 54% | 46% | 4.8% | -77,010 | -77.0% | -1.22 | -78.2% | 2.00 | 5.93 | 35 | 80 |
| - | 2x vol | 1x vol | no signal | 376 | -5.1% | 23% | 59% | 41% | 5.8% | -80,381 | -80.4% | -1.26 | -82.5% | 1.54 | 4.49 | 47 | 38 |

### Straddles with at least 22 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5% | none | none | all | 143 | -1.8% | 37% | 61% | 39% | 4.2% | -24,513 | -24.5% | -0.27 | -37.2% | 1.39 | 5.23 | 18 | 73 |
| 1% | none | none | all | 150 | -1.7% | 39% | 62% | 38% | 4.5% | -25,640 | -25.6% | -0.28 | -41.2% | 1.37 | 5.09 | 19 | 64 |
| 3% | none | none | all | 145 | -2.0% | 36% | 61% | 39% | 4.6% | -28,788 | -28.8% | -0.35 | -38.4% | 1.42 | 5.37 | 18 | 70 |
| 0% | none | none | all | 152 | -2.2% | 37% | 62% | 38% | 4.4% | -32,875 | -32.9% | -0.38 | -41.2% | 1.44 | 5.31 | 19 | 62 |
| 3% | 2x vol | none | all | 164 | -1.6% | 42% | 62% | 38% | 4.5% | -27,409 | -27.4% | -0.43 | -40.3% | 0.39 | 2.30 | 20 | 72 |
| 5% | 2x vol | none | all | 158 | -1.8% | 42% | 63% | 37% | 4.4% | -28,032 | -28.0% | -0.44 | -37.4% | 0.42 | 2.37 | 20 | 79 |
| 5% | 3x vol | none | all | 152 | -2.2% | 39% | 63% | 37% | 4.1% | -29,970 | -30.0% | -0.49 | -36.5% | 0.76 | 2.84 | 19 | 76 |
| 3% | 3x vol | none | all | 156 | -2.1% | 38% | 63% | 37% | 4.3% | -30,702 | -30.7% | -0.50 | -37.3% | 0.72 | 2.81 | 20 | 72 |
| 1% | 2x vol | none | all | 168 | -2.5% | 43% | 64% | 36% | 4.5% | -36,211 | -36.2% | -0.58 | -44.1% | 0.40 | 2.35 | 21 | 67 |
| 1% | 3x vol | none | all | 160 | -2.9% | 40% | 66% | 34% | 4.3% | -38,050 | -38.0% | -0.64 | -43.7% | 0.74 | 2.86 | 20 | 68 |
| 0% | 2x vol | none | all | 170 | -2.8% | 43% | 64% | 36% | 4.5% | -39,960 | -40.0% | -0.64 | -46.9% | 0.40 | 2.31 | 21 | 65 |
| 0% | 3x vol | none | all | 161 | -3.2% | 39% | 66% | 34% | 4.2% | -39,878 | -39.9% | -0.66 | -45.4% | 0.76 | 2.90 | 20 | 66 |
| - | none | none | no signal | 180 | -4.6% | 31% | 61% | 39% | 5.0% | -55,476 | -55.5% | -0.83 | -59.3% | 2.16 | 9.53 | 22 | 27 |
| 5% | 3x vol | 2x vol | all | 182 | -5.0% | 31% | 59% | 41% | 4.6% | -58,139 | -58.1% | -0.93 | -60.5% | 1.04 | 3.10 | 23 | 83 |
| 5% | 2x vol | 2x vol | all | 190 | -4.7% | 33% | 61% | 39% | 4.7% | -57,416 | -57.4% | -0.94 | -58.2% | 0.85 | 2.73 | 24 | 83 |
| - | 3x vol | none | no signal | 188 | -3.7% | 37% | 63% | 37% | 4.9% | -50,069 | -50.1% | -0.95 | -53.5% | 0.86 | 2.96 | 24 | 31 |
| - | 2x vol | none | no signal | 196 | -3.8% | 39% | 62% | 38% | 5.1% | -52,820 | -52.8% | -0.95 | -55.8% | 0.52 | 2.35 | 24 | 33 |
| 3% | 3x vol | 2x vol | all | 188 | -5.3% | 30% | 60% | 40% | 4.6% | -62,545 | -62.5% | -1.09 | -63.7% | 1.06 | 3.12 | 24 | 75 |
| 3% | 2x vol | 2x vol | all | 198 | -5.1% | 31% | 61% | 39% | 4.7% | -63,490 | -63.5% | -1.13 | -64.5% | 0.89 | 2.74 | 25 | 75 |
| 0% | 3x vol | 2x vol | all | 197 | -6.7% | 28% | 59% | 41% | 5.3% | -71,329 | -71.3% | -1.29 | -72.1% | 1.10 | 3.29 | 25 | 66 |
| 1% | 3x vol | 2x vol | all | 194 | -6.6% | 29% | 60% | 40% | 5.2% | -71,333 | -71.3% | -1.34 | -72.1% | 1.09 | 3.21 | 24 | 70 |
| - | 3x vol | 2x vol | no signal | 230 | -6.4% | 28% | 61% | 39% | 5.6% | -73,839 | -73.8% | -1.50 | -74.2% | 1.15 | 3.28 | 29 | 31 |
| 1% | 2x vol | 2x vol | all | 206 | -6.9% | 30% | 62% | 38% | 5.3% | -73,672 | -73.7% | -1.51 | -74.4% | 0.93 | 2.73 | 26 | 70 |
| 0% | 2x vol | 2x vol | all | 210 | -7.0% | 30% | 61% | 39% | 5.4% | -74,912 | -74.9% | -1.52 | -75.6% | 0.94 | 2.77 | 26 | 64 |
| 5% | 2x vol | 1x vol | all | 288 | -5.4% | 22% | 55% | 45% | 4.7% | -75,607 | -75.6% | -1.54 | -76.1% | 1.37 | 4.38 | 36 | 91 |
| - | 2x vol | 2x vol | no signal | 243 | -6.8% | 30% | 62% | 38% | 5.9% | -74,007 | -74.0% | -1.59 | -74.4% | 0.93 | 2.67 | 30 | 32 |
| 5% | 3x vol | 1x vol | all | 269 | -6.2% | 18% | 56% | 44% | 4.6% | -78,119 | -78.1% | -1.63 | -78.6% | 1.85 | 6.22 | 34 | 90 |
| 3% | 2x vol | 1x vol | all | 309 | -5.7% | 21% | 54% | 46% | 4.8% | -78,353 | -78.4% | -1.66 | -78.8% | 1.42 | 4.54 | 39 | 82 |
| 3% | 3x vol | 1x vol | all | 285 | -6.5% | 17% | 55% | 45% | 4.8% | -80,478 | -80.5% | -1.73 | -80.9% | 1.92 | 6.57 | 36 | 84 |
| 1% | 2x vol | 1x vol | all | 323 | -5.9% | 21% | 56% | 44% | 5.3% | -80,749 | -80.7% | -1.77 | -81.1% | 1.41 | 4.35 | 40 | 79 |
| 1% | 3x vol | 1x vol | all | 296 | -6.7% | 17% | 57% | 43% | 5.3% | -81,524 | -81.5% | -1.82 | -81.9% | 1.99 | 6.76 | 37 | 80 |
| 0% | 2x vol | 1x vol | all | 334 | -6.1% | 20% | 57% | 43% | 5.4% | -82,278 | -82.3% | -1.83 | -82.6% | 1.47 | 4.47 | 42 | 75 |
| - | 3x vol | 1x vol | no signal | 389 | -6.8% | 17% | 56% | 44% | 6.4% | -87,405 | -87.4% | -1.98 | -88.1% | 2.05 | 6.61 | 49 | 31 |
| 0% | 3x vol | 1x vol | all | 306 | -7.2% | 16% | 58% | 42% | 5.4% | -83,269 | -83.3% | -1.99 | -83.6% | 2.07 | 7.21 | 38 | 77 |
| - | 2x vol | 1x vol | no signal | 415 | -6.2% | 20% | 55% | 45% | 6.3% | -87,171 | -87.2% | -2.04 | -87.4% | 1.57 | 4.63 | 52 | 30 |

### Straddles with at least 63 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1% | none | none | all | 150 | -1.4% | 36% | 62% | 38% | 2.5% | -18,370 | -18.4% | -0.65 | -24.9% | 1.27 | 4.88 | 19 | 64 |
| 0% | none | none | all | 152 | -1.5% | 35% | 62% | 38% | 2.4% | -19,123 | -19.1% | -0.67 | -23.8% | 1.39 | 5.27 | 19 | 62 |
| 3% | none | none | all | 145 | -1.6% | 35% | 61% | 39% | 2.6% | -20,143 | -20.1% | -0.76 | -24.0% | 1.25 | 5.04 | 18 | 70 |
| 5% | none | none | all | 143 | -1.7% | 34% | 61% | 39% | 2.5% | -20,375 | -20.4% | -0.78 | -24.1% | 1.30 | 5.05 | 18 | 73 |
| 1% | 3x vol | none | all | 164 | -1.5% | 37% | 65% | 35% | 2.6% | -21,427 | -21.4% | -0.85 | -24.8% | 0.88 | 3.75 | 20 | 65 |
| 0% | 3x vol | none | all | 165 | -1.5% | 38% | 65% | 35% | 2.6% | -21,689 | -21.7% | -0.86 | -24.3% | 0.93 | 3.86 | 21 | 64 |
| 3% | 3x vol | none | all | 157 | -1.5% | 36% | 64% | 36% | 2.6% | -20,808 | -20.8% | -0.88 | -22.8% | 0.91 | 3.86 | 20 | 71 |
| 3% | 2x vol | none | all | 162 | -1.7% | 38% | 64% | 36% | 2.5% | -22,251 | -22.3% | -1.03 | -24.3% | 0.40 | 2.29 | 20 | 72 |
| 5% | 3x vol | none | all | 152 | -1.9% | 34% | 64% | 36% | 2.5% | -23,040 | -23.0% | -1.04 | -25.0% | 0.98 | 4.12 | 19 | 75 |
| 1% | 2x vol | none | all | 169 | -1.8% | 38% | 65% | 35% | 2.6% | -24,542 | -24.5% | -1.09 | -26.6% | 0.42 | 2.47 | 21 | 68 |
| 0% | 2x vol | none | all | 170 | -1.7% | 39% | 65% | 35% | 2.5% | -24,657 | -24.7% | -1.10 | -26.7% | 0.47 | 2.48 | 21 | 66 |
| 5% | 2x vol | none | all | 157 | -2.0% | 37% | 64% | 36% | 2.5% | -24,688 | -24.7% | -1.18 | -26.7% | 0.36 | 2.12 | 20 | 78 |
| 3% | 3x vol | 2x vol | all | 194 | -2.2% | 34% | 61% | 39% | 2.6% | -31,727 | -31.7% | -1.20 | -33.3% | 1.23 | 4.49 | 24 | 76 |
| 1% | 3x vol | 2x vol | all | 202 | -2.4% | 33% | 63% | 37% | 2.7% | -35,030 | -35.0% | -1.27 | -36.9% | 1.29 | 4.57 | 25 | 70 |
| 5% | 3x vol | 2x vol | all | 185 | -2.3% | 33% | 62% | 38% | 2.6% | -31,285 | -31.3% | -1.29 | -33.2% | 1.30 | 4.81 | 23 | 81 |
| 0% | 3x vol | 2x vol | all | 205 | -2.5% | 32% | 63% | 37% | 2.7% | -36,323 | -36.3% | -1.33 | -37.9% | 1.32 | 4.66 | 26 | 68 |
| 3% | 2x vol | 2x vol | all | 202 | -2.4% | 35% | 59% | 41% | 2.5% | -33,006 | -33.0% | -1.34 | -34.9% | 0.74 | 2.40 | 25 | 78 |
| - | 3x vol | none | no signal | 193 | -2.5% | 34% | 63% | 37% | 2.8% | -34,440 | -34.4% | -1.38 | -36.0% | 0.73 | 3.54 | 24 | 29 |
| - | none | none | no signal | 180 | -3.0% | 30% | 61% | 39% | 2.9% | -36,928 | -36.9% | -1.39 | -38.7% | 1.81 | 9.50 | 22 | 27 |
| 5% | 2x vol | 2x vol | all | 192 | -2.4% | 34% | 61% | 39% | 2.5% | -32,431 | -32.4% | -1.40 | -34.3% | 0.74 | 2.28 | 24 | 84 |
| 1% | 2x vol | 2x vol | all | 211 | -2.7% | 33% | 61% | 39% | 2.6% | -40,528 | -40.5% | -1.65 | -42.1% | 0.86 | 2.78 | 26 | 72 |
| - | 2x vol | none | no signal | 197 | -2.7% | 36% | 63% | 37% | 2.8% | -37,328 | -37.3% | -1.65 | -38.5% | 0.42 | 2.36 | 25 | 32 |
| 0% | 2x vol | 2x vol | all | 216 | -2.7% | 33% | 62% | 38% | 2.7% | -41,525 | -41.5% | -1.71 | -43.1% | 0.86 | 2.75 | 27 | 69 |
| 1% | 3x vol | 1x vol | all | 340 | -2.2% | 19% | 58% | 42% | 2.6% | -49,115 | -49.1% | -1.83 | -49.7% | 2.12 | 7.58 | 42 | 78 |
| 3% | 3x vol | 1x vol | all | 323 | -2.1% | 20% | 58% | 42% | 2.5% | -45,746 | -45.7% | -1.84 | -46.3% | 2.15 | 7.71 | 40 | 84 |
| 5% | 3x vol | 1x vol | all | 309 | -2.1% | 19% | 57% | 43% | 2.4% | -45,142 | -45.1% | -1.85 | -45.3% | 2.15 | 7.69 | 39 | 90 |
| 0% | 3x vol | 1x vol | all | 351 | -2.4% | 19% | 59% | 41% | 2.7% | -52,366 | -52.4% | -2.06 | -52.7% | 2.15 | 7.75 | 44 | 72 |
| 5% | 2x vol | 1x vol | all | 314 | -2.3% | 20% | 58% | 42% | 2.4% | -47,702 | -47.7% | -2.07 | -47.9% | 1.78 | 5.71 | 39 | 96 |
| - | 3x vol | 1x vol | no signal | 451 | -2.9% | 17% | 59% | 41% | 3.2% | -62,935 | -62.9% | -2.11 | -63.3% | 1.91 | 7.25 | 56 | 34 |
| - | 3x vol | 2x vol | no signal | 253 | -3.5% | 29% | 61% | 39% | 3.4% | -52,948 | -52.9% | -2.11 | -53.9% | 1.27 | 4.53 | 32 | 32 |
| 3% | 2x vol | 1x vol | all | 331 | -2.3% | 20% | 58% | 42% | 2.5% | -49,465 | -49.5% | -2.13 | -50.1% | 1.84 | 6.11 | 41 | 88 |
| - | 2x vol | 2x vol | no signal | 266 | -3.4% | 32% | 61% | 39% | 3.4% | -53,100 | -53.1% | -2.22 | -53.7% | 0.88 | 2.77 | 33 | 34 |
| 1% | 2x vol | 1x vol | all | 348 | -2.4% | 20% | 59% | 41% | 2.6% | -52,404 | -52.4% | -2.23 | -52.7% | 1.80 | 5.96 | 44 | 84 |
| 0% | 2x vol | 1x vol | all | 363 | -2.5% | 20% | 60% | 40% | 2.7% | -54,156 | -54.2% | -2.28 | -54.5% | 1.80 | 5.98 | 45 | 78 |
| - | 2x vol | 1x vol | no signal | 467 | -2.8% | 19% | 58% | 42% | 3.2% | -65,025 | -65.0% | -2.49 | -65.5% | 1.52 | 5.05 | 58 | 38 |

### For comparison

|  | account at the end | pnl | total return | sharpe | max drawdown |
|:--|--:|--:|--:|--:|--:|
| buy and hold Apple | 1,013,725 | +913,725 | +913.7% | +1.18 | -38.5% |

### Results train

#### returns distribution ( train )

![How the returns of the trades are spread on the 8 train years](results_train.png)

We will focus on the strategy with no horizontal barriers, on the 12 day setting and with the 5% minimum gap, while keeping the others in mind. The signal is built on a forecast of the next days, so selling earlier isnt necessarily better, for testing purposes we have decided to leave the barriers in to show the differences in performance.

The first thing to look at is what the signal adds. If we buy the same straddle on every allowed day without looking at the signal, the average trade loses 3.3% and the account ends at 46,422 dollars. With the signal the average trade is positive for every minimum gap we tested, +1.2% with no gap, +2.2% with 1%, +2.0% with 3% and +2.8% with 5%. So on the train years our forecast does seem to pick better days than buying blindly. The four gaps are close to each other and the number of trades barely changes, from 152 to 143, since we only hold one straddle at a time. We keep the 5% gap for the tests because a trade costs about 4.4% of its price to get in and out, so a smaller disagreement with the market could not even pay for the trade, and it is also the gap with the best Sharpe on train.

By looking at the distribution of returns and the previous tables, we can see that it behaves as a straddle should, we lose often but losses are somewhat controlled, the worst trade lost 69% of the premium, while gains are fewer but uncapped, with the best one being a +193% return. This strategy is like buying insurance, where we accept losing a reasonable amount often but get a big payout when we get it right, the average loss is -34% of the premium while the average win is +50%.

The kurtosis of 4.33 is above the 3 of a normal distribution. This means the extreme trades are rare but bigger and more frequent than a bell curve would give. The positive skew of 1.17 tells us they sit on the gain side. This shows in the gap between the average and the median. The average trade gains 2.8% while the median trade loses 14%. So the typical trade loses money and the average is only positive because of a few very large winners. The 3 best trades out of 143 bring in twice the total profit of the strategy. Without them the average trade loses 0.9%. With a result that depends on so few trades, we cannot tell this average apart from luck.

The other panels show what the horizontal barriers do to this shape. A take profit cuts the big winners early. The right tail disappears and the kurtosis falls to 2.86 which is below a bell curve. A stop loss piles the losses into one tall bar just under zero. With a stop loss at 1x vol about 7 trades out of 10 end there. The trades then last about 5 days in place of 10 so we make almost twice as many of them, 245 and 257 in place of 143, and we pay the bid ask spread almost twice as often. Every version with a stop loss loses money, and the time limit alone is the best version.

The costs are the weak point. Getting in and out of a trade costs 4.4% of its price on average, which is more than the 2.8% the average trade gains. The costs are already inside every number we show, but it means that a small change in the spread is enough to turn the result negative.

The uptrend column shows that Apple rose during 61% of our trades. It is the same 61% for the trades with no signal, so our signal does not choose the direction, it only says that Apple should move. The 61% is simply how often Apple went up over 10 days in these years.

The longer expiries do worse. With the same 5% gap and the time limit alone the average trade loses 0.1% with 17 days, 1.8% with 22 days and 1.7% with 63 days. This is why we only keep the contracts with about 12 days left till expiry for the tests.

Compared to simply buying Apple shares and holding them the strategy does very bad on these years. Our best version ends at 125,366 dollars while buy and hold ends at 1,013,725 dollars. The two are not the same kind of bet since buy and hold wins when Apple goes up and the straddle wins when Apple moves a lot in either direction. Apple went up almost ten times over this period so a strategy that does not bet on the direction could not realistically perform as well.

In this part we have tested the strategy on the training interval to see if theres anything we can adjust before the first test period, and we have decided to train a secondary model on those trades. The logistic regression model learns from those same train years and will be fed the same signals on the test period, for which it will output a probability of that signal generating a winning trade, if the probability is above 0.5, we will enter using 10% of the account at the time of the signal.

The model will have three inputs, all known on the day we buy. The first is our forecast divided by the implied volatility which tells how far above the market our forecast is. The second is where the implied volatility stands compared to its last 252 values. A low value means options are cheap compared to the past year. The third is the bid ask spread of the straddle on the day we buy as a share of its value which is the cost we pay to enter.

We kept only three inputs because the model has few trades to learn from. Each exit rule has between 143 and 257 train trades and every extra input needs more trades before its effect can be told apart from noise. The model uses the default settings of scikit-learn. The inputs are put on the same scale first. Winning trades are less common than losing ones so we use balanced class weights as the book recommends ( advances in financial machine learning).

## Test 1: signal days 2022-01-03 to 2023-12-13 (2.0 years), every account starts at 100,000 dollars.

### Straddles with at least 12 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5% | 3x vol | none | all | 34 | +4.5% | 47% | 47% | 53% | 7.2% | +12,386 | +12.4% | +0.23 | -28.8% | 0.23 | 1.64 | 17 | 92 |
| - | none | none | no signal | 46 | +3.1% | 39% | 52% | 48% | 5.5% | +8,186 | +8.2% | +0.12 | -33.4% | 1.22 | 3.79 | 23 | 20 |
| 5% | none | none | accepted | 14 | +8.2% | 43% | 64% | 36% | 2.8% | +8,686 | +8.7% | +0.12 | -20.2% | 0.89 | 2.57 | 7 | 180 |
| 5% | none | none | all | 31 | +3.2% | 42% | 52% | 48% | 7.0% | +6,999 | +7.0% | +0.08 | -35.2% | 0.89 | 2.78 | 16 | 96 |
| 5% | 2x vol | none | all | 37 | +1.6% | 46% | 57% | 43% | 6.2% | +3,759 | +3.8% | -0.03 | -28.5% | 0.38 | 1.97 | 18 | 95 |
| 5% | 2x vol | none | accepted | 14 | +2.9% | 50% | 57% | 43% | 2.9% | +2,666 | +2.7% | -0.12 | -21.7% | 0.40 | 2.06 | 7 | 192 |
| 5% | 3x vol | none | accepted | 12 | +2.7% | 50% | 33% | 67% | 2.9% | +1,798 | +1.8% | -0.19 | -18.8% | 0.16 | 1.24 | 6 | 192 |
| - | 3x vol | none | no signal | 48 | +0.0% | 50% | 52% | 48% | 6.4% | -3,884 | -3.9% | -0.23 | -31.2% | 0.22 | 1.82 | 24 | 20 |
| 5% | 3x vol | 2x vol | all | 43 | -0.2% | 40% | 47% | 53% | 7.6% | -3,623 | -3.6% | -0.26 | -36.2% | 0.74 | 2.15 | 22 | 84 |
| 5% | 2x vol | 2x vol | all | 43 | -0.3% | 42% | 49% | 51% | 6.6% | -4,151 | -4.2% | -0.30 | -34.3% | 0.50 | 1.66 | 22 | 88 |
| - | 2x vol | 2x vol | no signal | 55 | -2.0% | 42% | 45% | 55% | 4.9% | -12,692 | -12.7% | -0.50 | -38.9% | 0.50 | 1.88 | 28 | 30 |
| - | 2x vol | none | no signal | 52 | -3.2% | 42% | 58% | 42% | 5.5% | -18,100 | -18.1% | -0.71 | -35.7% | 0.50 | 2.14 | 26 | 22 |
| - | 3x vol | 2x vol | no signal | 53 | -4.5% | 38% | 43% | 57% | 6.0% | -23,091 | -23.1% | -0.81 | -43.2% | 0.88 | 2.58 | 26 | 34 |
| 5% | 3x vol | 1x vol | accepted | 15 | -6.1% | 20% | 60% | 40% | 3.0% | -8,778 | -8.8% | -1.05 | -17.1% | 2.32 | 8.43 | 8 | 218 |
| 5% | 3x vol | 2x vol | accepted | 8 | -6.1% | 38% | 38% | 62% | 3.5% | -5,240 | -5.2% | -1.24 | -10.8% | 0.80 | 1.62 | 4 | 220 |
| 5% | 2x vol | 2x vol | accepted | 15 | -6.6% | 40% | 60% | 40% | 3.4% | -9,687 | -9.7% | -1.25 | -18.8% | 0.46 | 1.47 | 8 | 196 |
| 5% | 2x vol | 1x vol | accepted | 23 | -6.0% | 26% | 52% | 48% | 2.7% | -13,050 | -13.0% | -1.65 | -19.7% | 1.10 | 2.39 | 12 | 193 |
| - | 3x vol | 1x vol | no signal | 82 | -6.0% | 24% | 48% | 52% | 6.6% | -40,010 | -40.0% | -1.68 | -50.2% | 1.56 | 4.30 | 41 | 28 |
| - | 2x vol | 1x vol | no signal | 91 | -5.3% | 26% | 49% | 51% | 6.3% | -38,496 | -38.5% | -1.88 | -43.8% | 1.12 | 2.54 | 46 | 28 |
| 5% | 3x vol | 1x vol | all | 59 | -9.2% | 19% | 49% | 51% | 6.9% | -40,956 | -41.0% | -2.15 | -50.8% | 1.97 | 6.24 | 30 | 102 |
| 5% | 2x vol | 1x vol | all | 60 | -8.6% | 22% | 48% | 52% | 6.4% | -39,450 | -39.4% | -2.46 | -44.6% | 1.40 | 3.48 | 30 | 104 |

### For comparison

|  | account at the end | pnl | total return | sharpe | max drawdown |
|:--|--:|--:|--:|--:|--:|
| buy and hold Apple | 106,989 | +6,989 | +7.0% | +0.14 | -30.9% |

### Logistic regression (model 2)

| take profit | stop loss | all trades | accepted trades | true positives | false positives | rejected trades | false negatives | true negatives | win rate all trades | precision | recall | auc |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| none | none | 31 | 14 | 6 | 8 | 17 | 7 | 10 | 42% | 43% | 46% | 0.51 |
| 3x vol | 1x vol | 59 | 15 | 3 | 12 | 44 | 8 | 36 | 19% | 20% | 27% | 0.50 |
| 2x vol | 1x vol | 60 | 23 | 6 | 17 | 37 | 7 | 30 | 22% | 26% | 46% | 0.56 |
| 3x vol | 2x vol | 43 | 8 | 3 | 5 | 35 | 14 | 21 | 40% | 38% | 18% | 0.45 |
| 2x vol | 2x vol | 43 | 15 | 6 | 9 | 28 | 12 | 16 | 42% | 40% | 33% | 0.55 |
| 3x vol | none | 34 | 12 | 6 | 6 | 22 | 10 | 12 | 47% | 50% | 38% | 0.53 |
| 2x vol | none | 37 | 14 | 7 | 7 | 23 | 10 | 13 | 46% | 50% | 41% | 0.59 |

### Results Test 1 
#### returns distribution ( test 1 )

![How the returns of the trades are spread, test 1](results_test1.png)

The distribution on test 1 has the same shape as on the train years. The win rate is 42% against 44% on train. The median trade loses 21% against 14% on train and the skew is still positive at 0.89. The best trade gains 129% and the worst loses 57%. The average trade gains 3.2% but once again a few trades carry it. The 3 best trades out of 31 bring in four times the total profit of the strategy, without them the average trade loses 7.8%. With only 31 trades this average cannot be told apart from luck.

What changes compared to train is what the signal adds. Buying the straddle on every allowed day gives 46 trades with an average gain of 3.1% and an account of 108,186 dollars, while our signal gives 31 trades with an average gain of 3.2% and an account of 106,999 dollars. So on test 1 the signal does not do better than buying blindly, the advantage we saw on train did not carry over.

The costs went up. A trade now costs 7.0% of its price to get in and out against 4.4% on train, which is more than twice what the average trade gains. Our 5% minimum gap was chosen to cover a cost of about 4.4%, so on these years it was not enough anymore.

The horizontal barriers lead almost to the same conclusion as before. Every version with a stop loss does worse than the time limit alone. With a stop loss at 1x vol we make 59 and 60 trades in place of 31, the average trade loses about 9% and the account loses 40%. One version does a little better than the time limit alone, the take profit at 3x vol with no stop loss, with an average gain of 4.5% over 34 trades. With so few trades we do not read anything into it.

Apple rose during 52% of our trades, and during 52% of the trades with no signal. So over these two years the direction was a coin toss, and Apple even lost 0.8% on average during our trades.

Buy and hold looks very different on this period. Apple fell 28% in 2022 and gained 49% in 2023 so it ended only 7% higher with dividends. Buy and hold ends at 106,989 dollars with a Sharpe of 0.14 while our time limit version ends at 106,999 dollars with a Sharpe of 0.08. Both figures are weak and they depend a lot on the start date so we do not read this as the strategy matching buy and hold.

The second model does not help, the details are further down. With the time limit alone it accepted 14 of the 31 trades and 6 of them were winners. Among the 17 trades it rejected 7 were winners. Its precision is 43% which is about the 42% win rate of taking every trade. The AUC of the seven models sits between 0.45 and 0.59 where 0.5 is a coin toss, meaning the model is practically useless. The account ends at 108,686 dollars with the model against 106,999 without it, a difference that comes from 14 trades.

Overall the strategy keeps the same shape on the test years, many small losses and a few large gains that carry the average. It does not show an edge that can be told apart from luck, the signal does not beat buying blindly on these years and the second model adds nothing. This matches what we found on the forecast itself which does not beat the implied volatility of the market.

#### The second model in detail

The idea of the second model comes from Advances in Financial Machine Learning (López de Prado, chapter 3) where it is called meta labeling. A first rule decides when to trade, here our signal, and a second model looks at each of those trades and decides if we take it or not. It does not create new trades, it can only refuse some.

How it was trained :

| Point | What we did |
|:--|:--|
| What it learns from | the trades of the train years, 12 day setting and 5% minimum gap. Each trade is labeled 1 if it made money and 0 if it did not |
| One model per exit rule | seven models, since the same signal gives different trades and different winners with each exit rule |
| Inputs | three, all known on the day we buy : our forecast divided by the implied volatility, where the implied volatility stands compared to its last 252 values, and the bid ask spread of the straddle as a share of its value |
| Model | a logistic regression with the default settings of scikit-learn. The inputs are put on the same scale first. Balanced class weights, since winning trades are less common than losing ones |
| Decision | the model gives a probability that the trade wins. Above 0.5 we take the trade with the usual 10% of the account, below we do not |
| How it is judged | it is fitted once on the train trades and then only asked about the test 1 trades, which it did not learn from |

The book uses a random forest in its exercises and a bet size that depends on the probability. We kept a logistic regression and a fixed size because we have few trades and wanted something we can read.

What it learned on train. The weights are on the scaled inputs, a positive weight means that a higher value of the input makes the model more confident in the trade :

| take profit | stop loss | train trades | winners | forecast / implied volatility | implied volatility rank | bid ask spread |
|:--|:--|--:|--:|--:|--:|--:|
| none | none | 143 | 63 | +0.13 | -0.08 | -0.34 |
| 3x vol | 1x vol | 245 | 56 | +0.34 | +0.00 | -1.02 |
| 2x vol | 1x vol | 257 | 74 | +0.17 | +0.03 | -0.89 |
| 3x vol | 2x vol | 177 | 63 | +0.35 | -0.04 | -0.17 |
| 2x vol | 2x vol | 186 | 77 | +0.17 | +0.03 | -0.25 |
| 3x vol | none | 156 | 70 | +0.34 | -0.10 | -0.46 |
| 2x vol | none | 159 | 76 | +0.27 | -0.05 | -0.47 |

The seven models tell the same story. A wider bid ask spread makes them less confident, a bigger gap between our forecast and the market makes them more confident, and the level of the implied volatility counts for almost nothing.

What it did on test 1 :

| take profit | stop loss | all trades | accepted trades | avg gain of the accepted | avg gain of the rejected | account, all trades | account, accepted only |
|:--|:--|--:|--:|--:|--:|--:|--:|
| none | none | 31 | 14 | +8.2% | -1.0% | 106,999 | 108,686 |
| 3x vol | 1x vol | 59 | 15 | -6.2% | -10.3% | 59,044 | 91,222 |
| 2x vol | 1x vol | 60 | 23 | -6.0% | -10.3% | 60,550 | 86,950 |
| 3x vol | 2x vol | 43 | 8 | -6.1% | +1.1% | 96,377 | 94,760 |
| 2x vol | 2x vol | 43 | 15 | -6.6% | +3.1% | 95,849 | 90,313 |
| 3x vol | none | 34 | 12 | +2.7% | +5.5% | 112,386 | 101,798 |
| 2x vol | none | 37 | 14 | +2.9% | +0.8% | 103,759 | 102,666 |

Why we drop it. A model that knows something should accept winners more often than chance. Ours does not. Its precision is about equal to the win rate of taking every trade in the seven versions, for example 43% against 42% with the time limit alone, and its AUC sits between 0.45 and 0.59 where 0.5 is a coin toss. In three versions out of seven the trades it rejected did better than the trades it accepted. Where the account ends higher with the model on a losing version, like 91,222 dollars against 59,044 with the stop loss at 1x vol, it is because the model takes 15 trades in place of 59 and so loses less often, not because it picks better trades. And with the time limit alone the better result comes from 14 trades, which is too few to mean anything. So the second model adds nothing and we do not use it on test 2.

The next part is Test 2. After looking at test 1 we want to change two things, and test 2 will be there to judge them.

The first change is about the costs. On test 1 we realised that a fixed gap of 5% is sometimes not enough, since the cost of a trade went up to 7%. The cost is something we can see on the evening we buy, it is the gap between the ask and the bid of the straddle plus the broker fee. So the new rule is to enter only when our forecast is above the implied volatility by at least 5% and also by strictly more than the cost of that day. If the trade cannot pay for itself we do not take it.

The second change is about the direction. A straddle doesnt care about the direction the underlying is moving in, only its volatility. But over the long term Apple has been rising, like the american stock market as a whole, so what if we lean on that? Rather than one call and one put we would buy two calls and one put, which is known as a Strap. It gains more when the big move is up, and it still gains when Apple falls a lot since we keep the put. So we still bet on volatility and we stay protected on the downside, we just bet that the move is more likely to be up.

We also remove what did not work. Every take profit and every stop loss did worse than the time limit alone on the train years, and every stop loss did worse again on test 1, so on test 2 we only keep the time limit. One version did a little better than the time limit on test 1, the take profit at 3x vol with no stop loss, but the choice is made on train where the time limit was the best, so we drop it too. The second model is dropped for the reasons given above.

On test 2 we will show four lines side by side, the straddle as it was tested on test 1, the same straddle bought with no signal, the straddle with the cost rule, and the strap with the cost rule, so the effect of each change can be seen.

The shortcomings of this idea are mainly :
1) the strap is a bet on the direction and our signal says nothing about the direction. Apple rose during 61% of our trades on train and 52% on test 1, which is about what any 10 days gave, so the lean comes only from the long term argument
2) the long term rise is small over 10 days, Apple moved +1.0% on average during a train trade and -0.8% during a test 1 trade
3) the strap loses more than the straddle when Apple falls slowly, like in 2022
4) we could get a good result just because Apple keeps going up, so the edge we find might be straight up luck
5) both changes come after looking at test 1, so only test 2 can judge them
6) we only have a few years to test it, so results arent going to be significant, as we wont be having enough trades to judge correctly, we also are only testing it on one stock, so we arent capturing different market structures
7) the cost rule uses the spread on the day we buy as a guess of the spread on the day we sell

We will run the two changes on the train and test 1 years first, only to make sure that the code works as intended, then apply the final code to test 2, the final years of our data, to see the out of sample results.

## Test 2: signal days 2024-01-02 to 2026-10-16 (2.8 years), every account starts at 100,000 dollars.

### Straddles with at least 12 trading days left to expiry

| min gap | take profit | stop loss | trades taken | trades | avg gain per trade | win rate | uptrend | downtrend | avg cost per trade | pnl | total return | sharpe | max drawdown | skew | kurtosis | trades a year | idle days a year |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5% | none | none | strap + cost rule | 53 | +6.4% | 47% | 57% | 43% | 4.9% | +21,032 | +21.0% | +0.21 | -30.5% | 0.87 | 2.63 | 19 | 64 |
| 5% | none | none | all | 55 | +1.5% | 33% | 56% | 44% | 5.6% | -240 | -0.2% | -0.05 | -35.7% | 2.09 | 9.41 | 19 | 57 |
| - | none | none | no signal | 66 | +1.5% | 32% | 53% | 47% | 5.7% | +3,109 | +3.1% | -0.07 | -32.3% | 1.30 | 4.47 | 23 | 18 |
| 5% | none | none | cost rule | 54 | +0.9% | 30% | 56% | 44% | 5.0% | -3,840 | -3.8% | -0.12 | -35.9% | 1.99 | 8.47 | 19 | 60 |

### For comparison

|  | account at the end | pnl | total return | sharpe | max drawdown |
|:--|--:|--:|--:|--:|--:|
| buy and hold Apple | 187,908 | +87,908 | +87.9% | +0.97 | -33.4% |

### Results Test 2
#### returns distribution ( test 2 )

![How the returns of the strap trades are spread, test 2](results_test2.png)

The picture shows the strap with the cost rule, which is the best of the four lines of test 2, the three others are in the table above.

On test 2 we only kept the time limit, so every trade is sold after 10 trading days. The last signal day that could be traded is 2026-10-12, since after that our data has no contract with enough days left.

The strap is the only version that ends clearly positive. With the cost rule it makes 53 trades, the average trade gains 6.4%, the win rate is 47% and the account ends at 121,032 dollars with a Sharpe of 0.21 and a max drawdown of -30.5%.

Its distribution does not look like the one of the straddle anymore. We do not have many small losses and a few huge gains, we have two groups. On the left a tall group of losses around -50%, 17 trades out of 53 lose more than 40% of the premium. On the right a second group of gains around +100%, 10 trades gain more than 80%. The median trade loses only 5.5%, the best trade gains 162% and the worst loses 72%. The skew falls to 0.87 and the kurtosis to 2.63 which is below a bell curve, so there are fewer extreme trades than with the straddle, the result is spread over more trades. The average win is +61% of the premium and the average loss is -43%, so when the strap is wrong it loses more than the straddle did.

These two groups are the direction of Apple. Apple rose during 30 of the 53 trades, and on those the strap gains 34% on average and wins 7 times out of 10. Apple fell during the 23 others, and on those the strap loses 30% on average and wins less than 2 times out of 10. So the strap is a bet on the direction, it wins when Apple goes up and loses when it goes down, the put only saves it when the fall is large.

We have to be honest about where the gain comes from. Apple gained 88% over the period, buy and hold ends at 187,908 dollars with a Sharpe of 0.97. The strap leans to the upside, Apple went up, so the strap gained. Our signal has nothing to do with it, it is the long term argument that paid on these years, and simply holding the shares paid much more. The strap also depends on a few trades, without its 3 best trades the average trade loses 1.9%.

The straddle keeps the same shape as on train and test 1, many small losses and a few large gains. The win rate is 33%, the median trade loses 12%, the worst trade loses 68% and the best one gains 265%. The skew of 2.09 and the kurtosis of 9.41 are the highest of the three periods. The average trade gains 1.5% but the account ends at 99,760 dollars, a loss of 240 dollars, with a Sharpe of -0.05. Once again a few trades carry everything, the 3 best trades out of 55 bring in 57,352 dollars while the whole period ends slightly negative, without them the average trade loses 8.5%. And unlike the strap it does not care about the direction, the average trade gains 1.8% when Apple rose and 1.1% when it fell.

The signal adds nothing on these years either. Buying the same straddle on every allowed day gives 66 trades with the same average gain of 1.5% and an account of 103,109 dollars. So the advantage of the signal that we saw on train did not show on test 1 and did not show on test 2. This matches what we found on the forecast itself, which does not beat the implied volatility of the market.

The cost rule changes almost nothing. It removes one trade out of 55, the average trade gains 0.9% and the account ends at 96,160 dollars. When our forecast is at least 5% above the market it is usually far above, so the cost is almost always covered already. The costs themselves stay high, 5.6% of the price per trade without the rule and 5.0% with it, more than three times what the average trade gains.

None of these averages can be told apart from luck. The t statistic is 0.19 for the straddle and 0.72 for the strap, where 2 is the usual bar.

### Conclusion

The strategy is coherent, we buy a straddle when our own forecast of the volatility is above what the market prices by more than what the trade costs, and we tested each piece against something, the signal against buying blindly, the second model against taking every trade, and the whole thing against buy and hold.

What stays the same over the three periods is the distribution of the returns. The straddle always behaves like insurance that we buy, most trades lose a little, the median trade loses 14% on train, 21% on test 1 and 12% on test 2, and a few trades gain a lot, the best ones gain 193%, 129% and 265%. The skew is positive in the three periods and the average is only positive because of these few winners, in each period the 3 best trades bring in more than the whole profit. This is the part of the strategy that we can count on, since it comes from what a straddle is and not from our signal.

What does not stay the same is the average. The signal looked useful on the train years, where buying with it gained 2.8% per trade against a loss of 3.3% without it, and it did not confirm on test 1 or on test 2 where both give the same result. The second model had no skill, every stop loss made things worse since it cuts the trade before the rare big gain can happen, and the costs of trading options eat more than the average gain in the three periods. So the strategy does not work as a way to make money, and with so few trades none of its averages can be told apart from luck.

The strap changes the distribution more than it changes the strategy. It replaces the many small losses and few big gains by two groups, gains when Apple rises and losses when it falls. It ended positive on test 2 because Apple rose 88% on these years, which is a bet on the direction and not what our volatility signal is about, and holding the shares gained much more.

What we would do next is test it on many stocks to get enough trades, look for cheaper ways to trade the same idea since the bid ask spread is the main problem, and work on the forecast itself, since a forecast that does not beat the implied volatility cannot give a signal that beats the market.
