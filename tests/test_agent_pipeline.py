from __future__ import annotations

import json
import pandas as pd

from src.agent import generate_signal
from src.pipeline import run_agent_pipeline
from src.schemas import RiskConfig, SignalAction


def _sample_bars(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    close = [100.0 + i * 0.5 for i in range(n)]
    return pd.DataFrame(
        {
            "Open": close,
            "High": [c + 1.0 for c in close],
            "Low": [c - 1.0 for c in close],
            "Close": close,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )


def test_generate_signal_valid_deepseek_payload(monkeypatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    bars = _sample_bars()

    def fake_transport(payload: dict, api_key: str, base_url: str) -> dict:
        assert base_url == "https://api.deepseek.com"
        assert payload["model"] == "deepseek-flash"
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "ticker": "AAPL",
                                "action": "BUY",
                                "confidence": 0.82,
                                "proposed_weight": 0.15,
                                "rationale_summary": "Close above 20d and 50d SMA.",
                                "citations": ["snapshot:Close", "snapshot:sma_50"],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 250, "completion_tokens": 60},
        }

    sig = generate_signal("AAPL", bars, api_key="test-key", transport=fake_transport)
    assert sig.action == SignalAction.BUY
    assert sig.confidence == 0.82
    assert sig.proposed_weight == 0.15
    assert sig.estimated_cost_usd > 0


def test_generate_signal_falls_back_to_hold_on_invalid_schema() -> None:
    bars = _sample_bars()

    def bad_transport(payload: dict, api_key: str, base_url: str) -> dict:
        return {"choices": [{"message": {"content": '{"action":"SHORT_EVERYTHING"}'}}]}

    sig = generate_signal("AAPL", bars, api_key="test-key", transport=bad_transport)
    assert sig.action == SignalAction.HOLD
    assert sig.confidence == 0.0
    assert sig.proposed_weight == 0.0


def test_pipeline_blocks_buy_during_drawdown_kill_switch(monkeypatch) -> None:
    bars = _sample_bars()
    monkeypatch.setattr("src.pipeline.load_ohlcv", lambda ticker, start, end: bars)
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def fake_transport(payload: dict, api_key: str, base_url: str) -> dict:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "ticker": "AAPL",
                                "action": "BUY",
                                "confidence": 0.9,
                                "proposed_weight": 0.15,
                                "rationale_summary": "Strong uptrend.",
                                "citations": ["snapshot:Close"],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }


    result = run_agent_pipeline(
        ticker="AAPL",
        current_portfolio_weight=0.0,
        current_drawdown=0.30,  # exceeds 15% kill switch
        risk_config=RiskConfig(),
        transport=fake_transport,
    )
    assert result["signal"]["action"] == "BUY"
    assert result["risk_decision"]["status"] == "BLOCKED"
    assert result["risk_decision"]["approved_weight"] == 0.0
