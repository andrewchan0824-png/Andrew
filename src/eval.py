from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from src.agent import generate_signal
from src.data import load_ohlcv
from src.risk import RiskConfig, evaluate_risk
from src.schemas import RiskDecision, SignalOutput

DeciderFn = Callable[[str, pd.DataFrame], SignalOutput]


@dataclass
class StepRecord:
    date: str
    action: str
    weight: float
    forward_return_pct: float
    net_return_pct: float
    cost_usd: float


@dataclass
class EvalSummary:
    ticker: str
    decider: str
    steps: int
    coverage: float
    hit_rate: Optional[float]
    total_return_pct: float
    buy_and_hold_pct: float
    sharpe_annualized: float
    max_drawdown_pct: float
    total_llm_cost_usd: float


def _max_drawdown_pct(equity_curve: List[float]) -> float:
    peak = equity_curve[0]
    max_dd = 0.0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (val - peak) / peak if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd
    return round(max_dd * 100.0, 2)


def _annualized_sharpe(step_returns: List[float], horizon: int) -> float:
    if len(step_returns) < 2:
        return 0.0
    mean = sum(step_returns) / len(step_returns)
    var = sum((r - mean) ** 2 for r in step_returns) / (len(step_returns) - 1)
    std = math.sqrt(var)
    if std == 0.0:
        return 0.0
    periods_per_year = 252.0 / max(horizon, 1)
    return round((mean / std) * math.sqrt(periods_per_year), 2)


def sma_baseline_decider(ticker: str, history: pd.DataFrame) -> SignalOutput:
    close = history["Close"].astype(float)
    sma20 = float(close.tail(20).mean())
    sma50 = float(close.tail(50).mean())
    action = "BUY" if sma20 > sma50 else "HOLD"
    return SignalOutput(
        ticker=ticker,
        action=action,
        confidence=0.75 if action == "BUY" else 0.50,
        proposed_weight=0.10 if action == "BUY" else 0.0,
        rationale_summary="SMA20 > SMA50 baseline" if action == "BUY" else "SMA20 <= SMA50 baseline",
        citations=["snapshot:sma_20", "snapshot:sma_50"],
        estimated_cost_usd=0.0,
    )


def run_walk_forward(
    ticker: str,
    bars: pd.DataFrame,
    decider: DeciderFn,
    decider_name: str,
    warmup: int = 60,
    horizon: int = 5,
    cost_bps: float = 10.0,
    max_steps: Optional[int] = None,
    risk_config: Optional[RiskConfig] = None,
) -> tuple[EvalSummary, List[StepRecord]]:
    if len(bars) <= warmup + horizon:
        raise ValueError(f"Not enough bars ({len(bars)}) for warmup={warmup}, horizon={horizon}")

    records: List[StepRecord] = []
    equity = 1.0
    peak_equity = 1.0
    equity_curve = [1.0]
    step_returns: List[float] = []
    prev_weight = 0.0
    active_hits = 0
    active_trades = 0
    total_cost = 0.0

    indices = list(range(warmup, len(bars) - horizon, horizon))
    if max_steps is not None:
        indices = indices[:max_steps]

    for t in indices:
        history = bars.iloc[: t + 1].copy()
        entry_close = float(bars.iloc[t]["Close"])
        exit_close = float(bars.iloc[t + horizon]["Close"])
        fwd_ret = (exit_close - entry_close) / entry_close

        signal = decider(ticker, history)
        total_cost += signal.estimated_cost_usd

        drawdown = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        decision: RiskDecision = evaluate_risk(
            signal=signal,
            current_portfolio_weight=prev_weight,
            current_drawdown=abs(drawdown),
            config=risk_config or RiskConfig(),
        )

        weight = decision.approved_weight if decision.approved_action == "BUY" else 0.0
        turnover = abs(weight - prev_weight)
        tx_cost = turnover * (cost_bps / 10_000.0)
        net_ret = weight * fwd_ret - tx_cost

        equity *= 1.0 + net_ret
        peak_equity = max(peak_equity, equity)
        equity_curve.append(equity)
        step_returns.append(net_ret)

        if decision.approved_action != "HOLD":
            active_trades += 1
            if fwd_ret > 0:
                active_hits += 1

        prev_weight = weight
        records.append(
            StepRecord(
                date=str(bars.index[t])[:10],
                action=decision.approved_action,
                weight=round(weight, 4),
                forward_return_pct=round(fwd_ret * 100.0, 2),
                net_return_pct=round(net_ret * 100.0, 2),
                cost_usd=round(signal.estimated_cost_usd, 6),
            )
        )

    start_close = float(bars.iloc[indices[0]]["Close"])
    end_close = float(bars.iloc[indices[-1] + horizon]["Close"])
    bh_pct = ((end_close - start_close) / start_close) * 100.0

    summary = EvalSummary(
        ticker=ticker,
        decider=decider_name,
        steps=len(records),
        coverage=round(active_trades / len(records), 2) if records else 0.0,
        hit_rate=round(active_hits / active_trades, 2) if active_trades > 0 else None,
        total_return_pct=round((equity - 1.0) * 100.0, 2),
        buy_and_hold_pct=round(bh_pct, 2),
        sharpe_annualized=_annualized_sharpe(step_returns, horizon),
        max_drawdown_pct=_max_drawdown_pct(equity_curve),
        total_llm_cost_usd=round(total_cost, 6),
    )
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward evaluation for quant-agent-engine")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-12-28")
    parser.add_argument("--decider", choices=["sma", "agent"], default="sma")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save", action="store_true", help="Write results JSON to eval_results/")
    args = parser.parse_args()

    bars = load_ohlcv(args.ticker, args.start, args.end)
    decider_fn: DeciderFn = (
        sma_baseline_decider if args.decider == "sma" else lambda t, h: generate_signal(t, h)
    )
    summary, records = run_walk_forward(
        ticker=args.ticker,
        bars=bars,
        decider=decider_fn,
        decider_name=args.decider,
        warmup=args.warmup,
        horizon=args.horizon,
        cost_bps=args.cost_bps,
        max_steps=args.max_steps,
    )
    payload = {"summary": asdict(summary), "steps": [asdict(r) for r in records]}
    print(json.dumps(payload["summary"], indent=2))

    if args.save:
        out_dir = Path("eval_results")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{args.ticker.lower()}_{args.decider}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
