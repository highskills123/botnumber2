from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from ..data.features import atr

@dataclass
class RiskPlan:
    side: str              # LONG/SHORT
    entry: float
    stop: float
    take: float
    qty: float
    risk_amount: float

def build_risk_plan(
    df: pd.DataFrame,
    side: str,
    capital: float,
    risk_per_trade: float,
    atr_period: int,
    stop_mult: float,
    tp_mult: float,
    min_notional: float,
) -> RiskPlan | None:
    if side not in ("LONG", "SHORT"):
        return None
    if len(df) < atr_period + 5:
        return None

    price = float(df["close"].iloc[-1])
    a = float(atr(df, atr_period).iloc[-1])
    if a <= 0 or price <= 0:
        return None

    risk_amount = capital * risk_per_trade
    stop_dist = a * stop_mult
    tp_dist = a * tp_mult

    if side == "LONG":
        stop = price - stop_dist
        take = price + tp_dist
        per_unit_risk = price - stop
    else:
        stop = price + stop_dist
        take = price - tp_dist
        per_unit_risk = stop - price

    if per_unit_risk <= 0:
        return None

    qty = risk_amount / per_unit_risk

    # En spot, SHORT peut être paper-only; on laisse passer (executor gère).
    notional = qty * price
    if notional < min_notional:
        return None

    return RiskPlan(side=side, entry=price, stop=stop, take=take, qty=qty, risk_amount=risk_amount)
