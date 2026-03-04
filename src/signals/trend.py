from __future__ import annotations
import pandas as pd
from ..data.features import ema, atr

def signal(df: pd.DataFrame, fast: int, slow: int, atr_period: int, atr_filter_mult: float) -> str:
    if len(df) < max(fast, slow, atr_period) + 5:
        return "FLAT"

    c = df["close"]
    e_fast = ema(c, fast)
    e_slow = ema(c, slow)
    a = atr(df, atr_period)

    # Filtre volatilité: ATR/price vs median
    vol = (a / c).dropna()
    if len(vol) < 50:
        return "FLAT"
    if (vol.iloc[-1] < atr_filter_mult * vol.median()):
        return "FLAT"

    # Crossover
    if e_fast.iloc[-2] <= e_slow.iloc[-2] and e_fast.iloc[-1] > e_slow.iloc[-1]:
        return "LONG"
    if e_fast.iloc[-2] >= e_slow.iloc[-2] and e_fast.iloc[-1] < e_slow.iloc[-1]:
        return "SHORT"
    return "FLAT"
