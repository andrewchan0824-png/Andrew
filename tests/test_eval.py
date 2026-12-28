from __future__ import annotations

import pandas as pd

from src.eval import _annualized_sharpe, _max_drawdown_pct, run_walk_forward
from src.schemas import SignalOutput


def _synthetic_bars(n: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    closes = [100.0 + i for i in range(n)]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 1.0 for c in closes],
            "Low": [c - 1.0 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * n,
        },
        index=dates,
    )


def test_walk_forward_enforces_no_lookahead() -> None:
    bars = _synthetic_bars(80)
    seen_max_dates = []

    def spy_decider(ticker: str, history: pd.DataFrame) -> SignalOutput:
        seen_max_dates.append(history.index.max())
        return SignalOutput(
            ticker=ticker,
            action="BUY",
            confidence=0.80,
            proposed_weight=0.10,
            rationale_summary="Always buy synthetic uptrend.",
            citations=["snapshot:latest_close"],
            estimated_cost_usd=0.0,
        )

    summary, records = run_walk_forward(
        ticker="TEST",
        bars=bars,
        decider=spy_decider,
        decider_name="spy",
        warmup=60,
        horizon=5,
        cost_bps=10.0,
    )

    assert len(records) == len(seen_max_dates)
    for rec, max_dt in zip(records, seen_max_dates):
        assert str(max_dt)[:10] == rec.date
    assert summary.total_return_pct > 0.0
    assert summary.coverage == 1.0
    assert summary.hit_rate == 1.0


def test_metric_helpers() -> None:
    assert _max_drawdown_pct([1.0, 1.2, 0.9, 1.1]) == -25.0
    assert _annualized_sharpe([0.01], horizon=5) == 0.0
    assert _annualized_sharpe([0.01, 0.01, 0.01], horizon=5) == 0.0
    assert _annualized_sharpe([0.01, 0.02, 0.03], horizon=5) > 0.0
