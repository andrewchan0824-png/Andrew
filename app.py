from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st
import yfinance as yf
from openai import OpenAI

from src.agent import generate_signal
from src.data import load_ohlcv
from src.risk import RiskConfig, evaluate_risk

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
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticker_news",
            "description": "Fetch recent news headlines for a stock or ETF ticker via Yahoo Finance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Ticker symbol, e.g. AAPL, NVDA, SPY, 0700.HK",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max number of headlines to return (default 5).",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for breaking market news, earnings dates, macro events, "
                "or current facts outside OHLCV price bars."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


def build_system_prompt() -> str:
    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M %Z")
    now_est = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")
    return (
        "You are quant-agent-engine, a quantitative research assistant. "
        f"Current runtime: {now_hkt} | US Eastern: {now_est}. "
        "Rules: "
        "(1) Never guess current prices, earnings, dates, or breaking news from memory; call tools. "
        "(2) For stock/ETF signals or risk-gate checks, call `analyze_ticker`. "
        "(3) For ticker-specific headlines, call `get_ticker_news`. "
        "(4) For macro news, filings, or current web facts, call `web_search`. "
        "(5) Never state your model name, version, or training cutoff unless explicitly returned by a tool. "
        "(6) Keep trade-related research disclaimers brief and grounded in tool output."
    )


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
            "as_of_date": end_d,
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


def get_ticker_news(ticker: str, limit: int = 5) -> str:
    symbol = ticker.upper().strip()
    items = yf.Ticker(symbol).news or []
    headlines = []
    for item in items[: max(1, min(limit, 10))]:
        content = item.get("content", item) if isinstance(item, dict) else {}
        provider = content.get("provider") or {}
        canonical = content.get("canonicalUrl") or {}
        headlines.append(
            {
                "title": content.get("title"),
                "publisher": provider.get("displayName") if isinstance(provider, dict) else None,
                "pubDate": content.get("pubDate"),
                "url": canonical.get("url") if isinstance(canonical, dict) else None,
            }
        )
    return json.dumps({"ticker": symbol, "headlines": headlines})


def web_search(query: str) -> str:
    api_key = os.environ.get("LLM_API_KEY", "")
    if not api_key:
        return json.dumps({"error": "LLM_API_KEY is not set."})
    try:
        from google import genai
    except ImportError:
        return json.dumps({"error": "google-genai package is not installed."})

    client = genai.Client(api_key=api_key)
    model = os.environ.get("GROUNDING_MODEL", "gemini-2.5-flash")
    interaction = client.interactions.create(
        model=model,
        input=query,
        tools=[{"type": "google_search"}],
    )
    output_text = getattr(interaction, "output_text", None) or str(interaction)
    return json.dumps({"query": query, "result": output_text})


def get_client() -> tuple[OpenAI, str]:
    api_key = os.environ.get("LLM_API_KEY", "")
    base_url = os.environ.get(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    model = os.environ.get("LLM_MODEL", "gemini-2.5-flash")
    if not api_key:
        raise ValueError("LLM_API_KEY is not set.")
    return OpenAI(api_key=api_key, base_url=base_url), model


def chat_with_tools(history: list[dict[str, str]]) -> tuple[str, list[dict]]:
    client, model = get_client()
    messages: list[dict] = [{"role": "system", "content": build_system_prompt()}] + history
    traces: list[dict] = []

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=1500,
    )
    msg = resp.choices[0].message

    if not msg.tool_calls:
        return msg.content or "", traces

    messages.append(msg.model_dump(exclude_none=True))
    for call in msg.tool_calls:
        name = call.function.name
        args = json.loads(call.function.arguments or "{}")
        try:
            if name == "analyze_ticker":
                result = analyze_ticker(args.get("ticker", ""))
            elif name == "get_ticker_news":
                result = get_ticker_news(args.get("ticker", ""), int(args.get("limit", 5)))
            elif name == "web_search":
                result = web_search(args.get("query", ""))
            else:
                result = json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            result = json.dumps({"tool": name, "error": str(exc)})

        traces.append({"tool": name, "args": args, "output": result})
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            }
        )

    # Fast path: if only web_search ran, return its grounded answer directly (saves a full LLM round-trip)
    if len(traces) == 1 and traces[0]["tool"] == "web_search":
        try:
            payload = json.loads(traces[0]["output"])
            if payload.get("result"):
                return str(payload["result"]), traces
        except Exception:
            pass

    final_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1500,
    )
    content = (final_resp.choices[0].message.content or "").strip()
    if not content:
        # Fallback so the UI never renders a blank bubble after a tool call
        content = "\n\n".join(
            f"**{t['tool']}**: {t['output']}" for t in traces
        )
    return content, traces


st.set_page_config(page_title="quant-agent-engine", page_icon="📈")
st.title("quant-agent-engine")
st.caption(
    "Open-ended research chatbot backed by live OHLCV signals, news/search tools, "
    "and a deterministic risk gate. Not financial advice."
)

try:
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "GROUNDING_MODEL"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("traces"):
            with st.expander("Tool trace"):
                st.json(msg["traces"])

if prompt := st.chat_input("Ask anything — e.g. 'Latest NVDA news & signal' or 'Explain Sharpe ratio'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            traces: list[dict] = []
            try:
                reply, traces = chat_with_tools(
                    [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
                )
            except Exception as exc:
                reply = f"Error: `{exc}`"
            st.markdown(reply)
            if traces:
                with st.expander("Tool trace"):
                    st.json(traces)
    st.session_state.messages.append({"role": "assistant", "content": reply, "traces": traces})
