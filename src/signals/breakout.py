from __future__ import annotations
import pandas as pd
from ..data.features import rolling_high, rolling_low, rolling_mean

def signal(df: pd.DataFrame, lookback: int, vol_lookback: int, vol_mult: float) -> str:
    if len(df) < max(lookback, vol_lookback) + 5:
        return "FLAT"

    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    hh = rolling_high(h.shift(1), lookback)
    ll = rolling_low(l.shift(1), lookback)
    vavg = rolling_mean(v.shift(1), vol_lookback)

    if pd.isna(hh.iloc[-1]) or pd.isna(ll.iloc[-1]) or pd.isna(vavg.iloc[-1]):
        return "FLAT"

    vol_ok = v.iloc[-1] > (vavg.iloc[-1] * vol_mult)

    if c.iloc[-1] > hh.iloc[-1] and vol_ok:
        return "LONG"
    if c.iloc[-1] < ll.iloc[-1] and vol_ok:
        return "SHORT"
    return "FLAT"
