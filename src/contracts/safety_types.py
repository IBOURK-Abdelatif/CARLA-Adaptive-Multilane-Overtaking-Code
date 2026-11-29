"""Safety-supervision result contracts."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from .decision_types import TacticalDecision

class SafetyDisposition(str, Enum):
    APPROVE = "APPROVE"
    APPROVE_WITH_LIMIT = "APPROVE_WITH_LIMIT"
    DELAY = "DELAY"
    VETO = "VETO"
    EMERGENCY_BRAKE = "EMERGENCY_BRAKE"

@dataclass(frozen=True)
class SafetyResult:
    disposition: SafetyDisposition
    decision: TacticalDecision
    reason: str
    speed_limit_mps: float | None = None
