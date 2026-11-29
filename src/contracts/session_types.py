"""Persistent maneuver-session data, without transition logic."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class SessionStatus(str, Enum):
    INACTIVE = "INACTIVE"
    ACTIVE = "ACTIVE"
    RETURNING = "RETURNING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"

@dataclass(frozen=True)
class OvertakingSession:
    session_id: str
    status: SessionStatus
    opened_timestamp_s: float
    home_lane_rank: int
    current_target_lane_rank: int | None = None
    target_vehicle_id: int | None = None
