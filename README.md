# quant-agent-engine

Hybrid quantitative research and risk-gated execution prototype combining cached OHLCV market data, friction-adjusted baseline backtesting, schema-validated LLM signal generation, and a deterministic risk gate.

## Architecture
- `src/schemas.py` — Data contracts for OHLCV bars, `SignalOutput`, and risk decisions.
- `src/data.py` — Cached OHLCV ingestion pipeline (`data_cache/`, excluded from Git).
- `src/backtest.py` — Friction-adjusted baseline backtest engine.
- `src/agent.py` — Snapshot builder, OpenAI-compatible chat client, Pydantic validation, `MODEL_RATES_PER_1M`, and safe `HOLD` fallback.
- `src/risk.py` — Deterministic risk gate enforcing drawdown kill switches, exposure caps, and confidence thresholds.
- `src/pipeline.py` — CLI orchestrating `load_ohlcv()` -> `generate_signal()` -> `evaluate_risk()`.
- `tests/` — Offline unit tests (`tests/test_risk.py`, `tests/test_agent_pipeline.py`) isolated from live shell env vars.

## Setup & Usage
1. Create `.venv`, install `requirements.txt`, and copy `.env.example` to `.env`.
2. Set `LLM_API_KEY`, `LLM_BASE_URL` (e.g., `https://generativelanguage.googleapis.com/v1beta/openai/` or `https://api.deepseek.com`), and `LLM_MODEL` (e.g., `gemini-3.5-flash`).
3. Run offline tests: `pytest -v`
4. Run live pipeline: `python -m src.pipeline --ticker AAPL`

## Verified Sample Output (`gemini-3.5-flash`, `max_tokens=1500`)
- Signal: `HOLD` (`confidence: 0.65`, `proposed_weight: 0.03`, `estimated_cost_usd: 0.0018135`) with snapshot citations (`latest_close`, `sma_20`, `sma_50`, `return_20d_pct`, `return_60d_pct`).
- Risk decision: `APPROVED` (`approved_action: "HOLD"`, `approved_weight: 0.0`).
