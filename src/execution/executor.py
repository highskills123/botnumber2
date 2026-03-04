from __future__ import annotations
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Dict, Any

@dataclass
class Position:
    side: str        # LONG/SHORT
    entry: float
    stop: float
    take: float
    qty: float
    opened_at: float

class Executor:
    def __init__(self, ex, cfg: Dict[str, Any]):
        self.ex = ex
        self.cfg = cfg
        self.live = bool(cfg["bot"]["live"])
        self.symbol = cfg["bot"]["symbol"]

        self.max_trades = int(cfg["execution"]["max_trades_per_day"])
        self.cooldown = int(cfg["execution"]["cooldown_seconds"])
        self.kill_dd = float(cfg["execution"]["kill_switch_drawdown_pct"])

        self._last_trade_ts = 0.0
        self._trade_count_day = 0
        self._day_key = self._today_key()

        self.position: Optional[Position] = None

    def _today_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _roll_day(self):
        k = self._today_key()
        if k != self._day_key:
            self._day_key = k
            self._trade_count_day = 0

    def can_trade(self) -> bool:
        self._roll_day()
        if self._trade_count_day >= self.max_trades:
            return False
        if time.time() - self._last_trade_ts < self.cooldown:
            return False
        return True

    def open_position(self, side: str, entry: float, stop: float, take: float, qty: float) -> bool:
        if self.position is not None:
            return False
        if not self.can_trade():
            return False

        # live mode: place market order (simplifié)
        if self.live:
            # Spot short impossible sans margin; future ok selon exchange/options
            order_side = "buy" if side == "LONG" else "sell"
            self.ex.create_market_order(self.symbol, order_side, qty)

        self.position = Position(side=side, entry=entry, stop=stop, take=take, qty=qty, opened_at=time.time())
        self._last_trade_ts = time.time()
        self._trade_count_day += 1
        return True

    def check_exit(self, last_price: float) -> Optional[Dict[str, Any]]:
        """
        Retourne un dict de clôture si stop/tp touché.
        """
        if self.position is None:
            return None
        p = self.position

        hit_stop = False
        hit_take = False

        if p.side == "LONG":
            hit_stop = last_price <= p.stop
            hit_take = last_price >= p.take
        else:
            hit_stop = last_price >= p.stop
            hit_take = last_price <= p.take

        if not (hit_stop or hit_take):
            return None

        reason = "STOP" if hit_stop else "TAKE"
        exit_price = p.stop if hit_stop else p.take

        if self.live:
            # close with market in opposite direction
            order_side = "sell" if p.side == "LONG" else "buy"
            self.ex.create_market_order(self.symbol, order_side, p.qty)

        out = {
            "side": p.side,
            "entry": p.entry,
            "exit": float(exit_price),
            "qty": p.qty,
            "reason": reason,
            "opened_at": p.opened_at,
            "closed_at": time.time(),
        }
        self.position = None
        return out
