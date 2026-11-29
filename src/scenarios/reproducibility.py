"""Deterministic seed helpers for Phase 4."""
from __future__ import annotations

import hashlib
import random

from contracts import ScenarioSeedBundle


def derive_sub_seed(master_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{int(master_seed)}::{str(label)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def build_seed_bundle(master_seed: int) -> ScenarioSeedBundle:
    return ScenarioSeedBundle(
        master_scenario_seed=int(master_seed),
        route_seed=derive_sub_seed(master_seed, "route"),
        corridor_seed=derive_sub_seed(master_seed, "corridor"),
        controlled_actor_seed=derive_sub_seed(master_seed, "controlled_actor"),
        background_traffic_seed=derive_sub_seed(master_seed, "background_traffic"),
        vehicle_blueprint_seed=derive_sub_seed(master_seed, "vehicle_blueprint"),
        weather_seed=derive_sub_seed(master_seed, "weather"),
        retry_seed=derive_sub_seed(master_seed, "retry"),
    )


def rng_from_seed(seed: int) -> random.Random:
    return random.Random(int(seed))
