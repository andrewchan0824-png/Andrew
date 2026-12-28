from __future__ import annotations

import argparse
import json
from typing import Any

from src.agent import _post_chat_completion, generate_signal
from src.data import load_ohlcv
from src.risk import evaluate_risk
from src.schemas import RiskConfig


def run_agent_pipeline(
    ticker: str = "AAPL",
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    current_portfolio_weight: float = 0.0,
    current_drawdown: float = 0.0,
    risk_config: RiskConfig | None = None,
    transport: Any = None,
) -> dict:
    bars = load_ohlcv(ticker=ticker, start=start, end=end)
    active_transport = transport if transport is not None else _post_chat_completion
    signal = generate_signal(ticker=ticker, bars=bars, transport=active_transport)

    cfg = risk_config or RiskConfig()
    decision = evaluate_risk(
        signal=signal,
        current_portfolio_weight=current_portfolio_weight,
        current_drawdown=current_drawdown,
        config=cfg,
    )

    return {
        "signal": signal.model_dump(mode="json"),
        "risk_decision": decision.model_dump(mode="json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run risk-gated LLM agent pipeline")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--current-weight", type=float, default=0.0)
    parser.add_argument("--current-drawdown", type=float, default=0.0)
    args = parser.parse_args()

    result = run_agent_pipeline(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        current_portfolio_weight=args.current_weight,
        current_drawdown=args.current_drawdown,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
