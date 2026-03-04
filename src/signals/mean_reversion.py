from __future__ import annotations
import pandas as pd
from ..data.features import vwap, rsi

def signal(df: pd.DataFrame, vwap_lookback: int, rsi_period: int, ob: float, os: float, dev_threshold: float) -> str:
    if len(df) < max(vwap_lookback, rsi_period) + 5:
        return "FLAT"
    c = df["close"]
    vw = vwap(df, vwap_lookback)
    r = rsi(c, rsi_period)

    if pd.isna(vw.iloc[-1]) or pd.isna(r.iloc[-1]):
        return "FLAT"

    dev = (c.iloc[-1] - vw.iloc[-1]) / vw.iloc[-1]

    # Mean reversion: si trop haut + RSI overbought => SHORT ; trop bas + RSI oversold => LONG
    if dev > dev_threshold and r.iloc[-1] >= ob:
        return "SHORT"
    if dev < -dev_threshold and r.iloc[-1] <= os:
        return "LONG"
    return "FLAT"
