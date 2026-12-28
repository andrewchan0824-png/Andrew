from __future__ import annotations

from src.schemas import RiskConfig, RiskDecision, SignalAction, SignalOutput


def evaluate_risk(
    signal: SignalOutput,
    current_portfolio_weight: float,
    current_drawdown: float,
    config: RiskConfig,
) -> RiskDecision:
    reasons: list[str] = []

    if current_drawdown >= config.max_drawdown_kill_switch:
        return RiskDecision(
            approved_action=SignalAction.SELL if current_portfolio_weight > 0 else SignalAction.HOLD,
            approved_weight=0.0,
            status="BLOCKED",
            reasons=[
                f"Drawdown {current_drawdown:.2%} hit kill-switch {config.max_drawdown_kill_switch:.2%}"
            ],
        )

    if signal.action == SignalAction.SELL:
        return RiskDecision(
            approved_action=SignalAction.SELL,
            approved_weight=0.0,
            status="APPROVED",
            reasons=["Exit/reduce signal approved"],
        )

    if signal.action == SignalAction.HOLD:
        return RiskDecision(
            approved_action=SignalAction.HOLD,
            approved_weight=max(0.0, min(current_portfolio_weight, config.max_position_weight)),
            status="APPROVED",
            reasons=["Holding existing exposure"],
        )

    if signal.confidence < config.min_confidence_for_entry:
        return RiskDecision(
            approved_action=SignalAction.HOLD,
            approved_weight=max(0.0, min(current_portfolio_weight, config.max_position_weight)),
            status="BLOCKED",
            reasons=[
                f"Confidence {signal.confidence:.2f} below threshold {config.min_confidence_for_entry:.2f}"
            ],
        )

    target_weight = min(signal.proposed_weight, config.max_position_weight)
    max_additional_allowed = max(0.0, config.max_gross_exposure - current_portfolio_weight)
    final_weight = min(target_weight, max_additional_allowed)

    if final_weight <= 0.0:
        return RiskDecision(
            approved_action=SignalAction.HOLD,
            approved_weight=current_portfolio_weight,
            status="BLOCKED",
            reasons=["Gross exposure cap reached"],
        )

    status = "APPROVED" if final_weight == signal.proposed_weight else "CLAMPED"
    if status == "CLAMPED":
        reasons.append(
            f"Weight clamped from {signal.proposed_weight:.2%} to {final_weight:.2%}"
        )
    else:
        reasons.append("Within position and gross exposure limits")

    return RiskDecision(
        approved_action=SignalAction.BUY,
        approved_weight=final_weight,
        status=status,
        reasons=reasons,
    )
