from __future__ import annotations
import time
from typing import Dict, Any, Optional

from .config import load_yaml, load_secrets
from .data.fetcher import make_exchange, fetch_ohlcv_df

from .signals import trend as sig_trend
from .signals import mean_reversion as sig_mr
from .signals import breakout as sig_bo

from .risk.engine import build_risk_plan
from .execution.executor import Executor
from .journal.tracker import TradeJournal
from .ml.regime import RegimeModel

def choose_signal(cfg: Dict[str, Any], df) -> tuple[str, str]:
    """
    Retourne (signal, source) où signal in LONG/SHORT/FLAT.
    """
    sigs = []

    if cfg["signals"]["trend"]["enabled"]:
        s = sig_trend.signal(
            df,
            fast=cfg["signals"]["trend"]["fast_ema"],
            slow=cfg["signals"]["trend"]["slow_ema"],
            atr_period=cfg["risk"]["atr_period"],
            atr_filter_mult=cfg["signals"]["trend"]["atr_filter_mult"],
        )
        if s != "FLAT":
            sigs.append((s, "trend"))

    if cfg["signals"]["mean_reversion"]["enabled"]:
        s = sig_mr.signal(
            df,
            vwap_lookback=cfg["signals"]["mean_reversion"]["vwap_lookback"],
            rsi_period=cfg["signals"]["mean_reversion"]["rsi_period"],
            ob=cfg["signals"]["mean_reversion"]["rsi_overbought"],
            os=cfg["signals"]["mean_reversion"]["rsi_oversold"],
            dev_threshold=cfg["signals"]["mean_reversion"]["dev_threshold"],
        )
        if s != "FLAT":
            sigs.append((s, "mean_reversion"))

    if cfg["signals"]["breakout"]["enabled"]:
        s = sig_bo.signal(
            df,
            lookback=cfg["signals"]["breakout"]["lookback"],
            vol_lookback=cfg["signals"]["breakout"]["volume_lookback"],
            vol_mult=cfg["signals"]["breakout"]["volume_mult"],
        )
        if s != "FLAT":
            sigs.append((s, "breakout"))

    # Choix simple: priorité breakout > trend > meanrev (modifiable)
    priority = {"breakout": 0, "trend": 1, "mean_reversion": 2}
    sigs.sort(key=lambda x: priority.get(x[1], 99))
    return sigs[0] if sigs else ("FLAT", "none")

def apply_ml_veto(cfg: Dict[str, Any], regime: str, signal: str, source: str) -> tuple[bool, str]:
    if not cfg["ml"]["enabled"]:
        return True, "ml-disabled"
    if regime not in ("trend", "range"):
        return True, "ml-unknown"

    if source == "trend" and cfg["ml"].get("veto_in_range_for_trend", True) and regime == "range":
        return False, "veto:trend-signal-in-range"
    if source == "mean_reversion" and cfg["ml"].get("veto_in_trend_for_meanrev", True) and regime == "trend":
        return False, "veto:meanrev-signal-in-trend"
    return True, "ok"

def run(config_path: str = "config.yaml"):
    cfg = load_yaml(config_path)
    secrets = load_secrets()

    ex = make_exchange(cfg, secrets.api_key, secrets.api_secret)

    symbol = cfg["bot"]["symbol"]
    timeframe = cfg["bot"]["timeframe"]
    limit = int(cfg["bot"]["ohlcv_limit"])
    capital = float(cfg["bot"]["starting_capital"])

    executor = Executor(ex, cfg)
    journal = TradeJournal(
        trades_csv=cfg["journal"]["trades_csv"],
        stats_csv=cfg["journal"]["stats_csv"],
        rolling_window=int(cfg["journal"]["rolling_window"]),
        halt_if_expectancy_below=float(cfg["journal"]["halt_if_expectancy_below"]),
        halt_min_trades=int(cfg["journal"]["halt_min_trades"]),
    )

    # ML regime
    rm = RegimeModel(cfg["ml"]["model_path"])
    have_model = rm.load()
    df_seed = fetch_ohlcv_df(ex, symbol, timeframe, limit)

    if cfg["ml"]["enabled"] and (not have_model) and cfg["ml"].get("train_if_missing", True):
        if len(df_seed) >= int(cfg["ml"]["min_samples"]):
            rm.train(df_seed)
            rm.load()

    print(f"[bot] start symbol={symbol} tf={timeframe} live={cfg['bot']['live']} sandbox={cfg['bot']['sandbox']}")

    while True:
        df = fetch_ohlcv_df(ex, symbol, timeframe, limit)
        last_price = float(df["close"].iloc[-1])

        # 1) check exit
        closed = executor.check_exit(last_price)
        if closed:
            journal.record(
                closed,
                fee_rate=float(cfg["execution"]["fee_rate"]),
                slippage_bps=float(cfg["execution"]["slippage_bps"]),
            )
            s_all = journal.stats()
            s_roll = journal.rolling_stats()
            print(f"[close] {closed['reason']} net recorded | totalPnL={s_all.pnl_total:.2f} rollExp={s_roll.expectancy:.4f}")

            # kill switch drawdown
            if s_all.pnl_total < 0:
                # approx drawdown using max_drawdown in currency; compare to starting capital
                if (s_all.max_drawdown / max(1e-9, float(cfg["bot"]["starting_capital"]))) >= float(cfg["execution"]["kill_switch_drawdown_pct"]):
                    print("[HALT] kill-switch drawdown reached")
                    break

        # 2) halt logic via rolling expectancy
        halt, reason = journal.should_halt()
        if halt:
            print(f"[HALT] {reason} -> switch to paper / stop loop")
            break

        # 3) if no open position, evaluate entry
        if executor.position is None:
            signal, source = choose_signal(cfg, df)
            if signal != "FLAT" and executor.can_trade():
                regime = "unknown"
                if cfg["ml"]["enabled"] and rm.model is not None:
                    regime = rm.predict_regime(df)

                ok, veto_reason = apply_ml_veto(cfg, regime, signal, source)
                if not ok:
                    print(f"[veto] regime={regime} signal={signal} source={source} => {veto_reason}")
                else:
                    rp = build_risk_plan(
                        df=df,
                        side=signal,
                        capital=capital,
                        risk_per_trade=float(cfg["risk"]["risk_per_trade"]),
                        atr_period=int(cfg["risk"]["atr_period"]),
                        stop_mult=float(cfg["risk"]["stop_atr_mult"]),
                        tp_mult=float(cfg["risk"]["tp_atr_mult"]),
                        min_notional=float(cfg["risk"]["min_notional"]),
                    )
                    if rp:
                        opened = executor.open_position(
                            side=rp.side,
                            entry=rp.entry,
                            stop=rp.stop,
                            take=rp.take,
                            qty=rp.qty,
                        )
                        if opened:
                            print(f"[open] {rp.side} src={source} regime={regime} entry={rp.entry:.2f} stop={rp.stop:.2f} take={rp.take:.2f} qty={rp.qty:.6f}")
                    else:
                        print("[skip] risk plan invalid (min_notional/atr)")

        # sleep roughly one candle fraction (simple)
        time.sleep(10)

if __name__ == "__main__":
    run()
