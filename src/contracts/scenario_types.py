"""Scenario-generation contracts for Phase 4."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .routing_types import RouteDifficulty, RouteUsageCategory, TransformSpec


class ScenarioActorCategory(str, Enum):
    CONTROLLED = "CONTROLLED"
    BACKGROUND = "BACKGROUND"


class ControlledActorRole(str, Enum):
    EGO = "EGO"
    LEAD = "LEAD"
    PASSING_LANE_FRONT = "PASSING_LANE_FRONT"
    PASSING_LANE_REAR = "PASSING_LANE_REAR"
    TARGET_LANE_FRONT = "TARGET_LANE_FRONT"
    TARGET_LANE_REAR = "TARGET_LANE_REAR"


class ActorMotionProfile(str, Enum):
    STATIONARY = "STATIONARY"
    CONSTANT_SLOW = "CONSTANT_SLOW"
    CONSTANT_MODERATE = "CONSTANT_MODERATE"
    GENTLE_DECELERATION = "GENTLE_DECELERATION"
    GENTLE_ACCELERATION = "GENTLE_ACCELERATION"
    VARIABLE_BOUNDED = "VARIABLE_BOUNDED"


class PassingLaneState(str, Enum):
    PASSING_LANE_EMPTY = "PASSING_LANE_EMPTY"
    PASSING_LANE_FRONT_ONLY = "PASSING_LANE_FRONT_ONLY"
    PASSING_LANE_REAR_ONLY = "PASSING_LANE_REAR_ONLY"
    PASSING_LANE_FRONT_AND_REAR = "PASSING_LANE_FRONT_AND_REAR"


class ScenarioLevel(str, Enum):
    FIXED_REGRESSION = "FIXED_REGRESSION"
    CONSTRAINED_RANDOM_DEVELOPMENT = "CONSTRAINED_RANDOM_DEVELOPMENT"
    UNSEEN_RANDOM_EVALUATION = "UNSEEN_RANDOM_EVALUATION"


class ScenarioResultState(str, Enum):
    SCENARIO_VALID = "SCENARIO_VALID"
    ENVIRONMENT_INVALID = "ENVIRONMENT_INVALID"
    SCENARIO_RUNTIME_ERROR = "SCENARIO_RUNTIME_ERROR"


class ScenarioInvalidReason(str, Enum):
    ROUTE_LOAD_FAILED = "ROUTE_LOAD_FAILED"
    CORRIDOR_NOT_FOUND = "CORRIDOR_NOT_FOUND"
    EGO_SPAWN_FAILED = "EGO_SPAWN_FAILED"
    LEAD_SPAWN_FAILED = "LEAD_SPAWN_FAILED"
    LEAD_NOT_AHEAD = "LEAD_NOT_AHEAD"
    LEAD_WRONG_DIRECTION = "LEAD_WRONG_DIRECTION"
    LEAD_NOT_MOVING = "LEAD_NOT_MOVING"
    LEAD_STUCK = "LEAD_STUCK"
    INSUFFICIENT_ROUTE_DISTANCE = "INSUFFICIENT_ROUTE_DISTANCE"
    INVALID_PASSING_LANE = "INVALID_PASSING_LANE"
    INVALID_FRONT_GAP = "INVALID_FRONT_GAP"
    INVALID_REAR_GAP = "INVALID_REAR_GAP"
    INVALID_CLOSING_SPEED = "INVALID_CLOSING_SPEED"
    ACTOR_OVERLAP = "ACTOR_OVERLAP"
    BACKGROUND_TRAFFIC_UNHEALTHY = "BACKGROUND_TRAFFIC_UNHEALTHY"
    CONTROLLED_ACTOR_BLOCKED = "CONTROLLED_ACTOR_BLOCKED"
    PHYSICALLY_IMPOSSIBLE_SETUP = "PHYSICALLY_IMPOSSIBLE_SETUP"
    SCENARIO_REPRODUCIBILITY_FAILURE = "SCENARIO_REPRODUCIBILITY_FAILURE"


@dataclass(frozen=True)
class ScalarRange:
    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        if float(self.max_value) < float(self.min_value):
            raise ValueError("max_value must be >= min_value.")


@dataclass(frozen=True)
class SpeedRangeKmh:
    min_kmh: float
    max_kmh: float

    def __post_init__(self) -> None:
        if float(self.min_kmh) < 0.0:
            raise ValueError("min_kmh must be non-negative.")
        if float(self.max_kmh) < float(self.min_kmh):
            raise ValueError("max_kmh must be >= min_kmh.")


@dataclass(frozen=True)
class GapRangeM:
    min_m: float
    max_m: float

    def __post_init__(self) -> None:
        if float(self.min_m) < 0.0:
            raise ValueError("min_m must be non-negative.")
        if float(self.max_m) < float(self.min_m):
            raise ValueError("max_m must be >= min_m.")


@dataclass(frozen=True)
class ScenarioSeedBundle:
    master_scenario_seed: int
    route_seed: int
    corridor_seed: int
    controlled_actor_seed: int
    background_traffic_seed: int
    vehicle_blueprint_seed: int
    weather_seed: int
    retry_seed: int


@dataclass(frozen=True)
class ActorSpawnSpec:
    transform: TransformSpec
    route_distance_m: float
    road_id: int | None
    section_id: int | None
    lane_id: int | None
    base_lane_rank: int | None
    target_lane_rank: int | None
    route_sample_index: int | None = None
    route_distance_remaining_m: float | None = None

    def __post_init__(self) -> None:
        if float(self.route_distance_m) < 0.0:
            raise ValueError("route_distance_m must be non-negative.")


@dataclass(frozen=True)
class ScenarioActorSpec:
    actor_category: ScenarioActorCategory
    role: ControlledActorRole
    blueprint_id: str | None
    color: str | None
    spawn_spec: ActorSpawnSpec
    motion_profile: ActorMotionProfile
    initial_speed_kmh: float
    speed_range_kmh: SpeedRangeKmh
    desired_speed_kmh: float | None = None
    same_direction: bool = True
    actor_label: str | None = None
    profile_parameters: dict[str, float] | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if float(self.initial_speed_kmh) < 0.0:
            raise ValueError("initial_speed_kmh must be non-negative.")
        if self.desired_speed_kmh is not None and float(self.desired_speed_kmh) < 0.0:
            raise ValueError("desired_speed_kmh must be non-negative when provided.")


@dataclass(frozen=True)
class FixedScenarioRequest:
    scenario_id: str
    route_id: str
    weather_category: str
    background_profile: str
    lead_motion_profile: ActorMotionProfile
    passing_lane_state: PassingLaneState
    master_seed: int
    ego_desired_speed_kmh: float
    lead_initial_speed_kmh: float
    initial_ego_lead_gap_m: float
    corridor_index: int | None = None
    passing_lane_front_gap_m: float | None = None
    passing_lane_rear_gap_m: float | None = None
    rear_closing_speed_mps: float | None = None
    target_route_vehicle_count: int | None = None
    ego_blueprint_id: str | None = None
    lead_blueprint_id: str | None = None
    ego_color: str | None = None
    lead_color: str | None = None


@dataclass(frozen=True)
class ScenarioRandomizationConfig:
    route_ids: tuple[str, ...] = ()
    allowed_difficulties: tuple[RouteDifficulty, ...] = ()
    allowed_usage_categories: tuple[RouteUsageCategory, ...] = ()
    weather_categories: tuple[str, ...] = ("CLEAR", "CLOUDY", "WET", "RAIN")
    background_profiles: tuple[str, ...] = ("ZERO", "LIGHT", "MEDIUM", "DENSE")
    passing_lane_states: tuple[PassingLaneState, ...] = (
        PassingLaneState.PASSING_LANE_EMPTY,
        PassingLaneState.PASSING_LANE_FRONT_ONLY,
        PassingLaneState.PASSING_LANE_REAR_ONLY,
        PassingLaneState.PASSING_LANE_FRONT_AND_REAR,
    )
    lead_motion_profiles: tuple[ActorMotionProfile, ...] = (
        ActorMotionProfile.CONSTANT_SLOW,
        ActorMotionProfile.CONSTANT_MODERATE,
        ActorMotionProfile.GENTLE_DECELERATION,
        ActorMotionProfile.GENTLE_ACCELERATION,
        ActorMotionProfile.VARIABLE_BOUNDED,
    )
    target_route_vehicle_counts: tuple[int, ...] = (0, 10, 20, 32)
    master_seed_values: tuple[int, ...] = ()
    ego_desired_speed_range_kmh: SpeedRangeKmh = SpeedRangeKmh(40.0, 80.0)
    lead_speed_range_kmh: SpeedRangeKmh = SpeedRangeKmh(25.0, 65.0)
    initial_ego_lead_gap_range_m: GapRangeM = GapRangeM(20.0, 50.0)
    passing_lane_front_gap_range_m: GapRangeM = GapRangeM(20.0, 70.0)
    passing_lane_rear_gap_range_m: GapRangeM = GapRangeM(15.0, 60.0)
    rear_closing_speed_range_mps: ScalarRange = ScalarRange(0.0, 8.0)
    actor_blueprints: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_level: ScenarioLevel
    route_bank_path: str
    map_name: str
    requested_episode_count: int
    max_retry_count: int
    fixed_delta_seconds: float
    warmup_seconds: float
    observation_seconds: float
    artifact_root: str
    spectator_mode: str
    route_sampling_interval_m: float
    corridor_half_width_m: float
    spawn_start_offset_m: float
    spawn_end_offset_m: float
    protected_ego_radius_m: float
    minimum_longitudinal_spacing_m: float | None
    weather_visibility_warning_threshold: float
    validation_thresholds: dict[str, float]
    randomization: ScenarioRandomizationConfig
    fixed_requests: tuple[FixedScenarioRequest, ...] = ()

    def __post_init__(self) -> None:
        if int(self.requested_episode_count) <= 0:
            raise ValueError("requested_episode_count must be positive.")
        if int(self.max_retry_count) <= 0:
            raise ValueError("max_retry_count must be positive.")
        if float(self.fixed_delta_seconds) <= 0.0:
            raise ValueError("fixed_delta_seconds must be positive.")
        if float(self.warmup_seconds) < 0.0:
            raise ValueError("warmup_seconds must be non-negative.")
        if float(self.observation_seconds) <= 0.0:
            raise ValueError("observation_seconds must be positive.")
        if float(self.route_sampling_interval_m) <= 0.0:
            raise ValueError("route_sampling_interval_m must be positive.")
        if float(self.corridor_half_width_m) <= 0.0:
            raise ValueError("corridor_half_width_m must be positive.")
        if float(self.spawn_start_offset_m) < 0.0:
            raise ValueError("spawn_start_offset_m must be non-negative.")
        if float(self.spawn_end_offset_m) < 0.0:
            raise ValueError("spawn_end_offset_m must be non-negative.")
        if float(self.protected_ego_radius_m) <= 0.0:
            raise ValueError("protected_ego_radius_m must be positive.")
        if self.minimum_longitudinal_spacing_m is not None and float(self.minimum_longitudinal_spacing_m) < 0.0:
            raise ValueError("minimum_longitudinal_spacing_m must be non-negative when provided.")


@dataclass(frozen=True)
class ScenarioValidationCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ScenarioValidationResult:
    status: ScenarioResultState
    primary_invalid_reason: ScenarioInvalidReason | None
    secondary_invalid_reasons: tuple[ScenarioInvalidReason, ...]
    checks: tuple[ScenarioValidationCheck, ...]
    notes: tuple[str, ...] = ()


def _legacy_seed_bundle(master_seed: int) -> ScenarioSeedBundle:
    seed = int(master_seed)
    return ScenarioSeedBundle(
        master_scenario_seed=seed,
        route_seed=seed,
        corridor_seed=seed,
        controlled_actor_seed=seed,
        background_traffic_seed=seed,
        vehicle_blueprint_seed=seed,
        weather_seed=seed,
        retry_seed=seed,
    )


def _legacy_spawn_spec() -> ActorSpawnSpec:
    return ActorSpawnSpec(
        transform=TransformSpec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        route_distance_m=0.0,
        road_id=None,
        section_id=None,
        lane_id=None,
        base_lane_rank=0,
        target_lane_rank=0,
    )


def _legacy_actor(
    *,
    role: ControlledActorRole,
    motion_profile: ActorMotionProfile,
    initial_speed_kmh: float,
    desired_speed_kmh: float | None,
    actor_label: str,
) -> ScenarioActorSpec:
    speed_ceiling = max(float(initial_speed_kmh), float(desired_speed_kmh or 0.0), 0.0)
    return ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=role,
        blueprint_id=None,
        color=None,
        spawn_spec=_legacy_spawn_spec(),
        motion_profile=motion_profile,
        initial_speed_kmh=float(initial_speed_kmh),
        speed_range_kmh=SpeedRangeKmh(0.0, speed_ceiling),
        desired_speed_kmh=None if desired_speed_kmh is None else float(desired_speed_kmh),
        actor_label=actor_label,
        notes=("legacy_phase0_placeholder",),
    )


@dataclass(frozen=True, init=False)
class ScenarioDefinition:
    scenario_id: str
    scenario_level: ScenarioLevel
    map_name: str
    route_bank_path: str
    route_id: str
    manual_route_difficulty: RouteDifficulty
    usage_category: RouteUsageCategory | None
    corridor_id: str
    corridor_index: int
    corridor_start_distance_m: float
    corridor_end_distance_m: float
    corridor_length_m: float
    master_seed: int
    sub_seeds: ScenarioSeedBundle
    weather_category: str
    weather_parameters: dict[str, float]
    background_profile: str
    background_requested_vehicle_count: int
    passing_lane_state: PassingLaneState
    ego_actor: ScenarioActorSpec
    lead_actor: ScenarioActorSpec
    controlled_actors: tuple[ScenarioActorSpec, ...]
    validation_thresholds: dict[str, float]

    def __init__(self, *args, **kwargs) -> None:
        if args and not kwargs:
            if len(args) != 7:
                raise TypeError(
                    "ScenarioDefinition positional compatibility mode expects "
                    "(scenario_id, route_id, master_seed, background_profile, weather_category, lead_speed_kmh, ego_desired_speed_kmh)."
                )
            (
                scenario_id,
                route_id,
                master_seed,
                background_profile,
                weather_category,
                lead_speed_kmh,
                ego_desired_speed_kmh,
            ) = args
            ego_actor = _legacy_actor(
                role=ControlledActorRole.EGO,
                motion_profile=ActorMotionProfile.STATIONARY,
                initial_speed_kmh=0.0,
                desired_speed_kmh=float(ego_desired_speed_kmh),
                actor_label="EGO",
            )
            lead_actor = _legacy_actor(
                role=ControlledActorRole.LEAD,
                motion_profile=ActorMotionProfile.CONSTANT_SLOW,
                initial_speed_kmh=float(lead_speed_kmh),
                desired_speed_kmh=float(lead_speed_kmh),
                actor_label="LEAD",
            )
            kwargs = {
                "scenario_id": str(scenario_id),
                "scenario_level": ScenarioLevel.FIXED_REGRESSION,
                "map_name": "unknown",
                "route_bank_path": "",
                "route_id": str(route_id),
                "manual_route_difficulty": RouteDifficulty.MEDIUM,
                "usage_category": RouteUsageCategory.DEVELOPMENT,
                "corridor_id": "legacy_corridor",
                "corridor_index": 0,
                "corridor_start_distance_m": 0.0,
                "corridor_end_distance_m": 0.0,
                "corridor_length_m": 0.0,
                "master_seed": int(master_seed),
                "sub_seeds": _legacy_seed_bundle(int(master_seed)),
                "weather_category": str(weather_category),
                "weather_parameters": {},
                "background_profile": str(background_profile),
                "background_requested_vehicle_count": 0,
                "passing_lane_state": PassingLaneState.PASSING_LANE_EMPTY,
                "ego_actor": ego_actor,
                "lead_actor": lead_actor,
                "controlled_actors": (ego_actor, lead_actor),
                "validation_thresholds": {},
            }
        elif args:
            raise TypeError("ScenarioDefinition accepts either legacy positional arguments or keyword construction.")

        field_names = tuple(self.__dataclass_fields__.keys())
        missing = [name for name in field_names if name not in kwargs]
        if missing:
            raise TypeError(f"ScenarioDefinition missing required fields: {', '.join(missing)}")
        extra = [name for name in kwargs if name not in self.__dataclass_fields__]
        if extra:
            raise TypeError(f"ScenarioDefinition received unexpected fields: {', '.join(extra)}")
        for name in field_names:
            object.__setattr__(self, name, kwargs[name])


@dataclass(frozen=True)
class ScenarioManifest:
    scenario_id: str
    scenario_level: ScenarioLevel
    scenario_status: ScenarioResultState
    map_name: str
    route_bank_version: str
    route_id: str
    manual_route_difficulty: RouteDifficulty
    corridor_id: str
    master_seed: int
    sub_seeds: ScenarioSeedBundle
    weather: dict[str, object]
    ego_actor: ScenarioActorSpec
    lead_actor: ScenarioActorSpec
    controlled_actors: tuple[ScenarioActorSpec, ...]
    background_traffic: dict[str, object]
    initial_gaps: dict[str, float | None]
    target_speeds: dict[str, float | None]
    behavior_profiles: dict[str, str]
    validation_results: ScenarioValidationResult
    invalid_reasons: tuple[str, ...]
    retry_count: int
    created_at_utc: str
    carla_client_version: str | None
    carla_server_version: str | None


@dataclass(frozen=True)
class ScenarioRuntimeState:
    scenario_id: str
    scenario_status: ScenarioResultState
    attempt_index: int
    elapsed_sim_time_s: float
    controlled_actor_ids: tuple[int, ...]
    background_actor_ids: tuple[int, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioRunSummary:
    scenario_id: str
    scenario_level: ScenarioLevel
    scenario_status: ScenarioResultState
    route_id: str
    manual_route_difficulty: RouteDifficulty
    corridor_id: str
    master_seed: int
    retry_count: int
    primary_invalid_reason: ScenarioInvalidReason | None
    artifact_root: str
    lead_moving: bool
    cleanup_succeeded: bool
    notes: tuple[str, ...] = ()
