from __future__ import annotations
import os
import csv
import math
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd

@dataclass
class Stats:
    trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    expectancy: float
    pnl_total: float
    max_drawdown: float

class TradeJournal:
    def __init__(self, trades_csv: str, stats_csv: str, rolling_window: int, halt_if_expectancy_below: float, halt_min_trades: int):
        self.trades_csv = trades_csv
        self.stats_csv = stats_csv
        self.rolling_window = rolling_window
        self.halt_if_expectancy_below = halt_if_expectancy_below
        self.halt_min_trades = halt_min_trades

        os.makedirs(os.path.dirname(trades_csv), exist_ok=True)
        os.makedirs(os.path.dirname(stats_csv), exist_ok=True)

        if not os.path.exists(self.trades_csv):
            with open(self.trades_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["ts_open","ts_close","side","entry","exit","qty","gross_pnl","fees","slippage","net_pnl","reason"])

    def record(self, trade: Dict[str, Any], fee_rate: float, slippage_bps: float):
        entry = float(trade["entry"])
        exitp = float(trade["exit"])
        qty = float(trade["qty"])
        side = trade["side"]

        gross = (exitp - entry) * qty if side == "LONG" else (entry - exitp) * qty

        # fees approx on notional entry+exit
        notional_entry = abs(entry * qty)
        notional_exit = abs(exitp * qty)
        fees = fee_rate * (notional_entry + notional_exit)

        # slippage as bps on both legs
        slip = (slippage_bps / 10000.0) * (notional_entry + notional_exit)

        net = gross - fees - slip

        with open(self.trades_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                trade["opened_at"], trade["closed_at"], side,
                entry, exitp, qty, gross, fees, slip, net, trade["reason"]
            ])

    def _df(self) -> pd.DataFrame:
        return pd.read_csv(self.trades_csv)

    def stats(self) -> Stats:
        df = self._df()
        if len(df) == 0:
            return Stats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        pnl = df["net_pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]

        win_rate = float(len(wins) / len(df))
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
        loss_rate = 1.0 - win_rate
        expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)

        equity = pnl.cumsum()
        peak = equity.cummax()
        dd = (peak - equity)
        max_dd = float(dd.max()) if len(dd) else 0.0

        return Stats(
            trades=len(df),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            expectancy=expectancy,
            pnl_total=float(pnl.sum()),
            max_drawdown=max_dd
        )

    def rolling_stats(self) -> Stats:
        df = self._df()
        if len(df) == 0:
            return Stats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        df = df.tail(self.rolling_window)
        pnl = df["net_pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]

        win_rate = float(len(wins) / len(df))
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
        loss_rate = 1.0 - win_rate
        expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)

        equity = pnl.cumsum()
        peak = equity.cummax()
        dd = (peak - equity)
        max_dd = float(dd.max()) if len(dd) else 0.0

        return Stats(
            trades=len(df),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            expectancy=expectancy,
            pnl_total=float(pnl.sum()),
            max_drawdown=max_dd
        )

    def should_halt(self) -> Tuple[bool, str]:
        rs = self.rolling_stats()
        if rs.trades < self.halt_min_trades:
            return False, "not-enough-trades"
        if rs.expectancy < self.halt_if_expectancy_below:
            return True, f"rolling-expectancy<{self.halt_if_expectancy_below}"
        return False, "ok"
