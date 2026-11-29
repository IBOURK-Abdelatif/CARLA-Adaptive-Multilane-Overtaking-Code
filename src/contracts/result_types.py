"""Reproducible episode-result contracts."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class EpisodeOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    ENVIRONMENT_INVALID = "ENVIRONMENT_INVALID"
    SETUP_FAILURE = "SETUP_FAILURE"
    TIMEOUT = "TIMEOUT"

@dataclass(frozen=True)
class EpisodeResult:
    run_id: str
    git_commit: str
    configuration_hash: str
    map_name: str
    route_id: str
    seed: int
    weather_profile: str
    traffic_profile: str
    outcome: EpisodeOutcome
    failure_layer: str | None
    failure_reason: str | None
    artifact_paths: tuple[str, ...]
