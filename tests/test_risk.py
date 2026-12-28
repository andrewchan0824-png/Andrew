from src.risk import evaluate_risk
from src.schemas import RiskConfig, SignalAction, SignalOutput


def test_drawdown_kill_switch_blocks_buy():
    cfg = RiskConfig(max_drawdown_kill_switch=0.15)
    sig = SignalOutput(
        ticker="AAPL",
        action=SignalAction.BUY,
        confidence=0.95,
        proposed_weight=0.50,
        rationale_summary="Strong momentum",
    )
    decision = evaluate_risk(sig, current_portfolio_weight=0.10, current_drawdown=0.16, config=cfg)
    assert decision.status == "BLOCKED"
    assert decision.approved_action == SignalAction.SELL
    assert decision.approved_weight == 0.0


def test_position_cap_clamps_oversized_llm_proposal():
    cfg = RiskConfig(max_position_weight=0.20, max_gross_exposure=1.0)
    sig = SignalOutput(
        ticker="MSFT",
        action=SignalAction.BUY,
        confidence=0.80,
        proposed_weight=0.75,
        rationale_summary="Earnings beat",
    )
    decision = evaluate_risk(sig, current_portfolio_weight=0.0, current_drawdown=0.02, config=cfg)
    assert decision.status == "CLAMPED"
    assert decision.approved_weight == 0.20


def test_low_confidence_buy_is_blocked():
    cfg = RiskConfig(min_confidence_for_entry=0.60)
    sig = SignalOutput(
        ticker="NVDA",
        action=SignalAction.BUY,
        confidence=0.40,
        proposed_weight=0.15,
        rationale_summary="Weak thesis",
    )
    decision = evaluate_risk(sig, current_portfolio_weight=0.0, current_drawdown=0.0, config=cfg)
    assert decision.status == "BLOCKED"
    assert decision.approved_action == SignalAction.HOLD


def test_gross_exposure_cap_blocks_additional_buy():
    cfg = RiskConfig(max_position_weight=0.25, max_gross_exposure=1.0)
    sig = SignalOutput(
        ticker="AMZN",
        action=SignalAction.BUY,
        confidence=0.90,
        proposed_weight=0.20,
        rationale_summary="Breakout",
    )
    decision = evaluate_risk(sig, current_portfolio_weight=1.0, current_drawdown=0.01, config=cfg)
    assert decision.status == "BLOCKED"
    assert decision.approved_action == SignalAction.HOLD
