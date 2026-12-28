from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class SignalAction(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


class PriceBar(BaseModel):
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)


class SignalOutput(BaseModel):
    ticker: str = Field(min_length=1, max_length=12)
    action: SignalAction
    confidence: float = Field(ge=0.0, le=1.0)
    proposed_weight: float = Field(ge=0.0, le=1.0)
    rationale_summary: str = Field(min_length=1, max_length=500)
    citations: list[str] = Field(default_factory=list)
    estimated_cost_usd: float = Field(ge=0.0, default=0.0)


class RiskConfig(BaseModel):
    max_position_weight: float = Field(gt=0.0, le=1.0, default=0.20)
    max_gross_exposure: float = Field(gt=0.0, le=1.5, default=1.00)
    max_drawdown_kill_switch: float = Field(gt=0.0, le=1.0, default=0.15)
    min_confidence_for_entry: float = Field(ge=0.0, le=1.0, default=0.60)
    commission_bps: float = Field(ge=0.0, default=5.0)
    slippage_bps: float = Field(ge=0.0, default=5.0)


class RiskDecision(BaseModel):
    approved_action: SignalAction
    approved_weight: float = Field(ge=0.0, le=1.0)
    status: Literal["APPROVED", "CLAMPED", "BLOCKED"]
    reasons: list[str] = Field(default_factory=list)
