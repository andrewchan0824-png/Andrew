from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

import pandas as pd
from pydantic import ValidationError

from src.schemas import SignalAction, SignalOutput

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

# Official per-1M token pricing (USD) as of Dec 2026; used for rough audit logging.
MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-flash": (0.30, 1.20),
    "gemini-3.5-flash": (1.50, 9.00),
    "deepseek-v4-pro": (1.32, 3.96),
}


def build_market_snapshot(ticker: str, bars: pd.DataFrame) -> dict[str, Any]:
    close = bars["Close"].astype(float)
    sma_20 = float(close.rolling(20).mean().iloc[-1])
    sma_50 = float(close.rolling(50).mean().iloc[-1])
    latest_close = float(close.iloc[-1])
    ret_20d = float((latest_close / close.iloc[-21] - 1.0) * 100.0) if len(close) > 21 else 0.0
    ret_60d = float((latest_close / close.iloc[-61] - 1.0) * 100.0) if len(close) > 61 else 0.0

    return {
        "ticker": ticker.upper(),
        "as_of": str(bars.index[-1].date()),
        "bars_count": int(len(bars)),
        "latest_close": round(latest_close, 4),
        "sma_20": round(sma_20, 4) if pd.notna(sma_20) else None,
        "sma_50": round(sma_50, 4) if pd.notna(sma_50) else None,
        "return_20d_pct": round(ret_20d, 2),
        "return_60d_pct": round(ret_60d, 2),
    }


def _estimate_cost_usd(model: str, usage: dict[str, Any]) -> float:
    prompt_tokens = float(usage.get("prompt_tokens") or 0)
    completion_tokens = float(usage.get("completion_tokens") or 0)
    in_rate, out_rate = MODEL_RATES_PER_1M.get(model, MODEL_RATES_PER_1M[DEFAULT_MODEL])
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 8)


def _fallback_hold(ticker: str, reason: str, model: str) -> SignalOutput:
    return SignalOutput(
        ticker=ticker.upper(),
        action=SignalAction.HOLD,
        confidence=0.0,
        proposed_weight=0.0,
        rationale_summary=f"Fallback HOLD ({model}): {reason}"[:500],
        citations=[],
        estimated_cost_usd=0.0,
    )


def _post_chat_completion(
    payload: dict[str, Any],
    api_key: str,
    base_url: str,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_signal(
    ticker: str,
    bars: pd.DataFrame,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    max_tokens: int = 1500,
    transport: Any = _post_chat_completion,
) -> SignalOutput:
    resolved_key = (api_key if api_key is not None else os.getenv("LLM_API_KEY", "")).strip()
    resolved_base = (base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).strip()
    resolved_model = (model or os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()

    if not resolved_key:
        return _fallback_hold(ticker, "missing LLM_API_KEY", resolved_model)

    snapshot = build_market_snapshot(ticker, bars)
    system_prompt = (
        "You are a disciplined quantitative research assistant. "
        "Respond ONLY with a single valid JSON object matching this schema: "
        '{"ticker": "AAPL", "action": "BUY|SELL|HOLD", "confidence": 0.0-1.0, '
        '"proposed_weight": 0.0-1.0, "rationale_summary": "concise reason", '
        '"citations": ["snapshot:Close"]}. '
        "Do not invent external news or prices not present in the snapshot."
    )
    payload = {
        "model": resolved_model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(snapshot)},
        ],
    }

    try:
        raw_resp = transport(payload, resolved_key, resolved_base)
        content = raw_resp["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        usage = raw_resp.get("usage") or {}
        cost = _estimate_cost_usd(resolved_model, usage)

        parsed.setdefault("ticker", ticker.upper())
        parsed["estimated_cost_usd"] = cost
        return SignalOutput.model_validate(parsed)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError, ValidationError) as exc:
        return _fallback_hold(ticker, f"{type(exc).__name__}: {exc}", resolved_model)
