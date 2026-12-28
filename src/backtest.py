from __future__ import annotations

import argparse

import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

from src.data import load_ohlcv
from src.schemas import RiskConfig


def _sma(values: pd.Series, window: int) -> pd.Series:
    return pd.Series(values).rolling(window).mean()


class SmaCrossBaseline(Strategy):
    fast_window = 20
    slow_window = 50

    def init(self) -> None:
        self.fast = self.I(_sma, self.data.Close, self.fast_window)
        self.slow = self.I(_sma, self.data.Close, self.slow_window)

    def next(self) -> None:
        if crossover(self.fast, self.slow):
            if not self.position:
                self.buy()
        elif crossover(self.slow, self.fast):
            if self.position:
                self.position.close()


def run_baseline_backtest(
    ticker: str = "AAPL",
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    cash: float = 100_000.0,
    risk_config: RiskConfig | None = None,
) -> dict:
    cfg = risk_config or RiskConfig()
    bars = load_ohlcv(ticker=ticker, start=start, end=end)

    friction_rate = (cfg.commission_bps + cfg.slippage_bps) / 10_000.0

    bt = Backtest(
        bars,
        SmaCrossBaseline,
        cash=cash,
        commission=friction_rate,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = bt.run()
    return {
        "ticker": ticker.upper(),
        "return_pct": float(stats["Return [%]"]),
        "buy_hold_return_pct": float(stats["Buy & Hold Return [%]"]),
        "sharpe": float(stats["Sharpe Ratio"]) if pd.notna(stats["Sharpe Ratio"]) else 0.0,
        "max_drawdown_pct": float(stats["Max. Drawdown [%]"]),
        "trades": int(stats["# Trades"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic baseline backtest")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()

    result = run_baseline_backtest(ticker=args.ticker, start=args.start, end=args.end)
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
