from __future__ import annotations

import json
import os
from datetime import date, timedelta

import streamlit as st
from openai import OpenAI

from src.agent import generate_signal
from src.data import load_ohlcv
from src.risk import RiskConfig, evaluate_risk

SYSTEM_PROMPT = (
    "You are quant-agent-engine, a quantitative research assistant. "
    "Answer general finance and investing questions clearly and concisely. "
    "Whenever a user asks about a specific stock or ETF, call the `analyze_ticker` tool "
    "to get live OHLCV-based signals and deterministic risk-gate decisions before answering. "
    "Always remind users briefly that outputs are research-only and not financial advice "
    "when giving trade-related views."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_ticker",
            "description": (
                "Fetch recent OHLCV data for a stock/ETF ticker, run the hybrid quant agent "
                "signal generator, and pass the proposal through the deterministic risk gate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Ticker symbol supported by Yahoo Finance, e.g. AAPL, NVDA, SPY, 0700.HK",
                    }
                },
                "required": ["ticker"],
            },
        },
    }
]


def analyze_ticker(ticker: str) -> str:
    symbol = ticker.upper().strip()
    end_d = date.today().isoformat()
    start_d = (date.today() - timedelta(days=180)).isoformat()
    bars = load_ohlcv(symbol, start_d, end_d)
    sig = generate_signal(symbol, bars)
    decision = evaluate_risk(
        signal=sig,
        current_portfolio_weight=0.0,
        current_drawdown=0.0,
        config=RiskConfig(),
    )
    return json.dumps(
        {
            "ticker": symbol,
            "approved_action": decision.approved_action,
            "approved_weight": decision.approved_weight,
            "risk_status": decision.status,
            "risk_reasons": decision.reasons,
            "agent_action": sig.action,
            "confidence": sig.confidence,
            "proposed_weight": sig.proposed_weight,
            "rationale_summary": sig.rationale_summary,
            "citations": sig.citations,
            "estimated_cost_usd": sig.estimated_cost_usd,
        }
    )


def get_client() -> tuple[OpenAI, str]:
    api_key = os.environ.get("LLM_API_KEY", "")
    base_url = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash")
    if not api_key:
        raise ValueError("LLM_API_KEY is not set.")
    return OpenAI(api_key=api_key, base_url=base_url), model


def chat_with_tools(history: list[dict[str, str]]) -> str:
    client, model = get_client()
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=1500,
    )
    msg = resp.choices[0].message

    if not msg.tool_calls:
        return msg.content or ""

    messages.append(msg.model_dump(exclude_none=True))
    for call in msg.tool_calls:
        if call.function.name == "analyze_ticker":
            args = json.loads(call.function.arguments or "{}")
            ticker = args.get("ticker", "")
            try:
                result = analyze_ticker(ticker)
            except Exception as exc:
                result = json.dumps({"ticker": ticker, "error": str(exc)})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    final_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1500,
    )
    return final_resp.choices[0].message.content or ""


st.set_page_config(page_title="quant-agent-engine", page_icon="📈")
st.title("quant-agent-engine")
st.caption("Open-ended research chatbot backed by live OHLCV signals and a deterministic risk gate. Not financial advice.")

try:
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything — e.g. 'Should I buy AAPL or NVDA?' or 'Explain Sharpe ratio'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = chat_with_tools(st.session_state.messages)
            except Exception as exc:
                reply = f"Error: `{exc}`"
            st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
