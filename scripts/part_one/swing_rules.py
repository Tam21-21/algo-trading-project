# ici ce sont les règles du livre qu'on applique à chaque action : les swings et la tendance.
# d'où viennent les idées : Kaufman, Trading Systems and Methods, chapitre 5 (docs/strategies/SwingTrading.md),
# les règles des swings et le système de Livermore (deux filtres et la tendance).

# l'agitation du marché c'est l'ATR, la moyenne du true range sur ATR_DAYS jours, en % du prix
# on applique les règles des swings deux fois : une fois avec le grand filtre P (les grands swings) et une fois avec le petit p (les petits)
# la tendance est haussière quand le dernier grand sommet est plus haut que le précédent et que le dernier grand creux est aussi plus haut que le précédent
# elle s'arrête quand le prix passe sous le dernier grand creux de plus de P / 2

import numpy as np
import pandas as pd

ATR_DAYS = 20                  # à peu près un mois de bourse (c'est une convention, on peut le changer)


# les swings (Kaufman, chapitre 5)

# ici on applique les règles des swings de Kaufman avec un filtre de k fois ATR fois le prix, mis à jour chaque jour.
# le filtre utilisé le jour i vient du jour i-1, comme ça on n'utilise jamais une info qu'on n'avait pas encore.
# on regarde d'abord si le swing continue, et seulement après s'il se retourne.
# pour chaque jour on renvoie ce qu'on sait à la clôture :
# filter, le filtre pour le lendemain
# last_low et prev_low, les deux derniers creux confirmés
# last_high et prev_high, les deux derniers sommets confirmés
# going_up, vrai si le swing en cours monte
# running_low, le plus bas du swing baissier en cours (le repli qui est en train de se faire)
def find_swings(df, k):
    high, low, close, atr = df["high"].values, df["low"].values, df["close"].values, df["atr_pct"].values
    n = len(df)
    out = {c: np.full(n, np.nan) for c in
           ["filter", "last_high", "prev_high", "last_low", "prev_low", "going_up", "running_low"]}
    highs, lows = [], []
    start = ATR_DAYS + 1
    going_up, cur_high, cur_low = True, high[start], low[start]

    for i in range(start + 1, n):
        filt = k * atr[i - 1] * close[i - 1]
        if going_up:
            if high[i] > cur_high:                 # le swing haussier continue
                cur_high = high[i]
            if cur_high - low[i] > filt:           # il se retourne, donc le sommet est confirmé
                highs.append(cur_high)
                going_up, cur_low = False, low[i]
        else:
            if low[i] < cur_low:                   # le swing baissier continue
                cur_low = low[i]
            if high[i] - cur_low > filt:           # il se retourne, donc le creux est confirmé
                lows.append(cur_low)
                going_up, cur_high = True, high[i]

        out["filter"][i] = k * atr[i] * close[i]
        out["going_up"][i] = going_up
        out["running_low"][i] = cur_low
        out["last_high"][i] = highs[-1] if highs else np.nan
        out["prev_high"][i] = highs[-2] if len(highs) > 1 else np.nan
        out["last_low"][i] = lows[-1] if lows else np.nan
        out["prev_low"][i] = lows[-2] if len(lows) > 1 else np.nan
    return pd.DataFrame(out, index=df.index)


# la tendance haussière de Livermore, telle qu'on la connaît à chaque clôture, à partir des grands swings
def find_uptrend(df, big):
    low = df["low"].values
    last_h, prev_h = big["last_high"].values, big["prev_high"].values
    last_l, prev_l = big["last_low"].values, big["prev_low"].values
    filt = big["filter"].values
    uptrend = np.zeros(len(df), dtype=bool)
    state = False
    for i in range(1, len(df)):
        if state and low[i] < last_l[i - 1] - filt[i - 1] / 2:     # la tendance est cassée
            state = False
        new_point = (last_h[i] != last_h[i - 1]) or (last_l[i] != last_l[i - 1])
        if new_point and not np.isnan(prev_h[i]) and not np.isnan(prev_l[i]):
            if last_h[i] > prev_h[i] and last_l[i] > prev_l[i]:      # sommet plus haut et creux plus haut
                state = True
            elif last_h[i] < prev_h[i] and last_l[i] < prev_l[i]:    # sommet plus bas et creux plus bas
                state = False
        uptrend[i] = state
    return uptrend
