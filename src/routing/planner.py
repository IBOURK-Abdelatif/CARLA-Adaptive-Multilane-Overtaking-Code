"""Road-network route planning and dense edge sampling for Phase 3."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Tuple

from contracts import RouteDefinition, RoutePlan, RouteSamplingEvent, RouteValidationConfig, TransformSpec

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


NodeKey = Tuple[int, int, int, float, float, float]


@dataclass(frozen=True)
class _RouteEdge:
    source_key: NodeKey
    target_key: NodeKey
    source_waypoint: object
    target_waypoint: object
    length_m: float


@dataclass(frozen=True)
class _DensePathResult:
    sampled_waypoints: tuple
    reached_endpoint: bool
    travelled_distance_m: float
    events: tuple[RouteSamplingEvent, ...]
    ambiguous_steps: int = 0


def _location_distance(a, b) -> float:
    return math.sqrt(
        (float(a.x) - float(b.x)) ** 2
        + (float(a.y) - float(b.y)) ** 2
        + (float(getattr(a, "z", 0.0)) - float(getattr(b, "z", 0.0))) ** 2
    )


def _normalized_yaw_delta(current_yaw_deg: float, previous_yaw_deg: float) -> float:
    delta = float(current_yaw_deg) - float(previous_yaw_deg)
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return delta


def _transform_to_spec(transform) -> TransformSpec:
    location = getattr(transform, "location", None)
    rotation = getattr(transform, "rotation", None)
    return TransformSpec(
        x=float(getattr(location, "x", 0.0)),
        y=float(getattr(location, "y", 0.0)),
        z=float(getattr(location, "z", 0.0)),
        pitch=float(getattr(rotation, "pitch", 0.0)),
        yaw=float(getattr(rotation, "yaw", 0.0)),
        roll=float(getattr(rotation, "roll", 0.0)),
    )


def _lane_direction_sign(lane_id) -> int:
    lane_id = int(lane_id or 0)
    if lane_id > 0:
        return 1
    if lane_id < 0:
        return -1
    return 0


class RoadNetworkRoutePlanner:
    """Shortest-path route planner sampled from the CARLA road graph."""

    def __init__(self, world_map, *, config: RouteValidationConfig | None = None, sampling_resolution_m: float | None = None):
        self.world_map = world_map
        self.config = config or RouteValidationConfig()
        self.sampling_resolution_m = float(
            sampling_resolution_m
            if sampling_resolution_m is not None
            else self.config.sampling_resolution_m
        )
        self.graph: dict[NodeKey, list[_RouteEdge]] = {}
        self.node_locations = {}
        self.node_waypoints = {}
        self.lane_nodes = {}
        self.road_nodes = {}
        self.road_direction_nodes = {}
        self._build_graph()

    @staticmethod
    def lane_signature(waypoint) -> tuple[int, int, int]:
        return (
            int(getattr(waypoint, "road_id", 0)),
            int(getattr(waypoint, "section_id", 0)),
            int(getattr(waypoint, "lane_id", 0)),
        )

    @classmethod
    def road_direction_signature(cls, waypoint) -> tuple[int, int]:
        return (
            int(getattr(waypoint, "road_id", 0)),
            _lane_direction_sign(getattr(waypoint, "lane_id", 0)),
        )

    @staticmethod
    def waypoint_key(waypoint) -> NodeKey:
        location = getattr(getattr(waypoint, "transform", None), "location", None)
        return (
            int(getattr(waypoint, "road_id", 0)),
            int(getattr(waypoint, "section_id", 0)),
            int(getattr(waypoint, "lane_id", 0)),
            round(float(getattr(waypoint, "s", 0.0)), 1),
            round(float(getattr(location, "x", 0.0)), 1),
            round(float(getattr(location, "y", 0.0)), 1),
        )

    def _candidate_lane_node_keys(self, waypoint):
        if waypoint is None:
            return []
        return list(self.lane_nodes.get(self.lane_signature(waypoint), ()))

    def _candidate_road_direction_node_keys(self, waypoint):
        if waypoint is None:
            return []
        return list(self.road_direction_nodes.get(self.road_direction_signature(waypoint), ()))

    def _candidate_road_node_keys(self, waypoint):
        if waypoint is None:
            return []
        return list(self.road_nodes.get(int(getattr(waypoint, "road_id", 0)), ()))

    def nearest_node_key(self, location, *, candidate_keys=None):
        nearest_key = None
        nearest_distance = None
        iterable = (
            ((key, self.node_locations[key]) for key in candidate_keys if key in self.node_locations)
            if candidate_keys is not None
            else self.node_locations.items()
        )
        for key, node_location in iterable:
            distance = _location_distance(location, node_location)
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_key = key
        return nearest_key

    def _select_start_node_key(self, start_waypoint):
        lane_candidates = self._candidate_lane_node_keys(start_waypoint)
        if lane_candidates:
            chosen = self.nearest_node_key(start_waypoint.transform.location, candidate_keys=lane_candidates)
            if chosen is not None:
                return chosen

        road_direction_candidates = self._candidate_road_direction_node_keys(start_waypoint)
        if road_direction_candidates:
            chosen = self.nearest_node_key(start_waypoint.transform.location, candidate_keys=road_direction_candidates)
            if chosen is not None:
                return chosen

        road_candidates = self._candidate_road_node_keys(start_waypoint)
        if road_candidates:
            chosen = self.nearest_node_key(start_waypoint.transform.location, candidate_keys=road_candidates)
            if chosen is not None:
                return chosen
        return self.nearest_node_key(start_waypoint.transform.location)

    def _select_destination_node_key(self, destination_waypoint, *, reachable_keys=None):
        reachable_set = set(reachable_keys) if reachable_keys is not None else None

        def _filtered(keys):
            if reachable_set is None:
                return list(keys)
            return [key for key in keys if key in reachable_set]

        lane_candidates = _filtered(self._candidate_lane_node_keys(destination_waypoint))
        if lane_candidates:
            chosen = self.nearest_node_key(destination_waypoint.transform.location, candidate_keys=lane_candidates)
            if chosen is not None:
                return chosen

        road_direction_candidates = _filtered(self._candidate_road_direction_node_keys(destination_waypoint))
        if road_direction_candidates:
            chosen = self.nearest_node_key(destination_waypoint.transform.location, candidate_keys=road_direction_candidates)
            if chosen is not None:
                return chosen

        road_candidates = _filtered(self._candidate_road_node_keys(destination_waypoint))
        if road_candidates:
            chosen = self.nearest_node_key(destination_waypoint.transform.location, candidate_keys=road_candidates)
            if chosen is not None:
                return chosen
        return self.nearest_node_key(destination_waypoint.transform.location, candidate_keys=reachable_set)

    def shortest_paths_from(self, start_waypoint):
        start_key = self._select_start_node_key(start_waypoint)
        if start_key is None:
            raise RuntimeError("Could not resolve a start node for route planning.")

        distances = {start_key: 0.0}
        previous_node = {start_key: None}
        previous_edge = {}
        queue = [(0.0, start_key)]

        while queue:
            distance_so_far, node_key = heapq.heappop(queue)
            if distance_so_far > distances.get(node_key, float("inf")):
                continue
            for edge in self.graph.get(node_key, ()):
                candidate_distance = distance_so_far + float(edge.length_m)
                if candidate_distance >= distances.get(edge.target_key, float("inf")):
                    continue
                distances[edge.target_key] = candidate_distance
                previous_node[edge.target_key] = node_key
                previous_edge[edge.target_key] = edge
                heapq.heappush(queue, (candidate_distance, edge.target_key))

        return start_key, distances, previous_node, previous_edge

    def plan_route_between_waypoints(
        self,
        start_waypoint,
        destination_waypoint,
        *,
        route_id: str,
        map_name: str,
    ) -> RoutePlan:
        direct_distance_m = _location_distance(start_waypoint.transform.location, destination_waypoint.transform.location)
        direct_result = _DensePathResult(
            sampled_waypoints=(start_waypoint,),
            reached_endpoint=False,
            travelled_distance_m=0.0,
            events=(),
        )
        if (
            self.lane_signature(start_waypoint) == self.lane_signature(destination_waypoint)
            or direct_distance_m <= max(float(self.config.edge_sampling_interval_m) * 4.0, 40.0)
        ):
            direct_result = self._densify_waypoint_path(start_waypoint, destination_waypoint)
            if direct_result.reached_endpoint:
                return self._build_route_plan(
                    route_id=route_id,
                    map_name=map_name,
                    start_waypoint=start_waypoint,
                    destination_waypoint=destination_waypoint,
                    sparse_waypoints=(start_waypoint, destination_waypoint),
                    dense_waypoints=direct_result.sampled_waypoints,
                    events=direct_result.events,
                    long_edge_count=int(direct_result.travelled_distance_m >= float(self.config.long_edge_threshold_m)),
                    densification_failures=0,
                )

        start_key, distances, previous_node, previous_edge = self.shortest_paths_from(start_waypoint)
        destination_key = self._select_destination_node_key(destination_waypoint, reachable_keys=distances.keys())
        if destination_key is None or destination_key not in distances:
            raise RuntimeError("Could not find a reachable destination node on the road graph.")

        path_keys = [destination_key]
        current_key = destination_key
        while current_key != start_key:
            current_key = previous_node.get(current_key)
            if current_key is None:
                raise RuntimeError("Failed to reconstruct the planned route.")
            path_keys.append(current_key)
        path_keys.reverse()
        edge_sequence = [previous_edge[key] for key in path_keys[1:]]

        sparse_waypoints = [start_waypoint]
        dense_waypoints = [start_waypoint]
        events = list(direct_result.events)
        long_edge_count = 0
        densification_failures = 0
        current_waypoint = start_waypoint

        if not edge_sequence:
            dense_result = self._densify_waypoint_path(start_waypoint, destination_waypoint)
            dense_waypoints = list(dense_result.sampled_waypoints)
            events = list(dense_result.events)
            densification_failures = 0 if dense_result.reached_endpoint else 1
            long_edge_count = int(dense_result.travelled_distance_m >= float(self.config.long_edge_threshold_m))
            return self._build_route_plan(
                route_id=route_id,
                map_name=map_name,
                start_waypoint=start_waypoint,
                destination_waypoint=destination_waypoint,
                sparse_waypoints=(start_waypoint, destination_waypoint),
                dense_waypoints=tuple(dense_waypoints),
                events=tuple(events),
                long_edge_count=long_edge_count,
                densification_failures=densification_failures,
            )

        for edge_index, edge in enumerate(edge_sequence):
            edge_target = edge.target_waypoint
            target_waypoint = edge_target
            if edge_index == len(edge_sequence) - 1:
                final_leg_result = self._densify_waypoint_path(current_waypoint, destination_waypoint)
                if final_leg_result.reached_endpoint:
                    target_waypoint = destination_waypoint
            sparse_waypoints.append(target_waypoint)
            dense_result = self._densify_waypoint_path(current_waypoint, target_waypoint)
            events.extend(dense_result.events)
            if dense_result.travelled_distance_m >= float(self.config.long_edge_threshold_m):
                long_edge_count += 1
            if not dense_result.reached_endpoint:
                densification_failures += 1
                dense_waypoints.extend(self._fallback_sparse_append(current_waypoint, target_waypoint))
            else:
                dense_waypoints.extend(self._dedupe_append(dense_result.sampled_waypoints))
            current_waypoint = target_waypoint

        if _location_distance(current_waypoint.transform.location, destination_waypoint.transform.location) > float(self.config.endpoint_match_distance_m):
            sparse_waypoints.append(destination_waypoint)
            dense_result = self._densify_waypoint_path(current_waypoint, destination_waypoint)
            events.extend(dense_result.events)
            if dense_result.travelled_distance_m >= float(self.config.long_edge_threshold_m):
                long_edge_count += 1
            if not dense_result.reached_endpoint:
                densification_failures += 1
                dense_waypoints.extend(self._fallback_sparse_append(current_waypoint, destination_waypoint))
            else:
                dense_waypoints.extend(self._dedupe_append(dense_result.sampled_waypoints))

        return self._build_route_plan(
            route_id=route_id,
            map_name=map_name,
            start_waypoint=start_waypoint,
            destination_waypoint=destination_waypoint,
            sparse_waypoints=tuple(sparse_waypoints),
            dense_waypoints=tuple(dense_waypoints),
            events=tuple(events),
            long_edge_count=long_edge_count,
            densification_failures=densification_failures,
        )

    def plan_route(self, route_definition: RouteDefinition) -> RoutePlan:
        start_waypoint = self.world_map.get_waypoint(_to_location(route_definition.start_transform), project_to_road=True)
        destination_waypoint = self.world_map.get_waypoint(_to_location(route_definition.destination_transform), project_to_road=True)
        if start_waypoint is None or destination_waypoint is None:
            raise RuntimeError("Could not snap the requested route endpoints to driving waypoints.")
        return self.plan_route_between_waypoints(
            start_waypoint,
            destination_waypoint,
            route_id=route_definition.route_id,
            map_name=route_definition.map_name,
        )

    def _build_graph(self):
        for start_waypoint, end_waypoint in self.world_map.get_topology():
            start_key = self.waypoint_key(start_waypoint)
            end_key = self.waypoint_key(end_waypoint)
            self.node_locations[start_key] = start_waypoint.transform.location
            self.node_locations[end_key] = end_waypoint.transform.location
            self.node_waypoints[start_key] = start_waypoint
            self.node_waypoints[end_key] = end_waypoint
            self.lane_nodes.setdefault(self.lane_signature(start_waypoint), []).append(start_key)
            self.lane_nodes.setdefault(self.lane_signature(end_waypoint), []).append(end_key)
            self.road_nodes.setdefault(int(getattr(start_waypoint, "road_id", 0)), []).append(start_key)
            self.road_nodes.setdefault(int(getattr(end_waypoint, "road_id", 0)), []).append(end_key)
            self.road_direction_nodes.setdefault(self.road_direction_signature(start_waypoint), []).append(start_key)
            self.road_direction_nodes.setdefault(self.road_direction_signature(end_waypoint), []).append(end_key)

            self.graph.setdefault(start_key, []).append(
                _RouteEdge(
                    source_key=start_key,
                    target_key=end_key,
                    source_waypoint=start_waypoint,
                    target_waypoint=end_waypoint,
                    length_m=max(_location_distance(start_waypoint.transform.location, end_waypoint.transform.location), self.sampling_resolution_m),
                )
            )
            self.graph.setdefault(end_key, [])

    def _build_route_plan(
        self,
        *,
        route_id: str,
        map_name: str,
        start_waypoint,
        destination_waypoint,
        sparse_waypoints,
        dense_waypoints,
        events,
        long_edge_count: int,
        densification_failures: int,
    ) -> RoutePlan:
        total_distance_m = 0.0
        for left, right in zip(dense_waypoints[:-1], dense_waypoints[1:]):
            total_distance_m += _location_distance(left.transform.location, right.transform.location)
        route_definition = RouteDefinition(
            route_id=route_id,
            map_name=map_name,
            start_transform=_transform_to_spec(start_waypoint.transform),
            destination_transform=_transform_to_spec(destination_waypoint.transform),
        )
        return RoutePlan(
            route_definition=route_definition,
            sampled_waypoints=tuple(_transform_to_spec(item.transform) for item in dense_waypoints),
            total_distance_m=round(float(total_distance_m), 3),
            original_route_point_count=len(tuple(sparse_waypoints)),
            densified_route_point_count=len(tuple(dense_waypoints)),
            long_edge_count=int(long_edge_count),
            densification_failures=int(densification_failures),
            sampling_events=tuple(events),
        )

    def _densify_waypoint_path(self, start_waypoint, target_waypoint) -> _DensePathResult:
        if start_waypoint is None or target_waypoint is None:
            return _DensePathResult((), False, 0.0, (RouteSamplingEvent("EDGE_ENDPOINT_NOT_REACHED", "error", "missing start or target waypoint"),))

        duplicate_distance = float(self.config.waypoint_duplicate_distance_m)
        endpoint_match_distance = float(self.config.endpoint_match_distance_m)
        interval = float(self.config.edge_sampling_interval_m)
        max_steps = int(self.config.maximum_edge_sampling_steps)

        sampled_waypoints = [start_waypoint]
        visited_positions = {(round(float(start_waypoint.transform.location.x), 2), round(float(start_waypoint.transform.location.y), 2))}
        events = []
        travelled = 0.0
        current_waypoint = start_waypoint

        if _location_distance(start_waypoint.transform.location, target_waypoint.transform.location) <= endpoint_match_distance:
            if _location_distance(start_waypoint.transform.location, target_waypoint.transform.location) > duplicate_distance:
                sampled_waypoints.append(target_waypoint)
            return _DensePathResult(tuple(sampled_waypoints), True, _location_distance(start_waypoint.transform.location, target_waypoint.transform.location), ())

        for step_index in range(max_steps):
            candidates = list(getattr(current_waypoint, "next", lambda *_: [])(interval) or [])
            if not candidates:
                events.append(
                    self._make_event(
                        "EDGE_ENDPOINT_NOT_REACHED",
                        "error",
                        current_waypoint,
                        "no forward continuation candidates remained",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints) - 1,
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                    )
                )
                break

            selected_waypoint, ambiguous = self._select_best_candidate(current_waypoint, target_waypoint, candidates)
            if ambiguous:
                events.append(
                    self._make_event(
                        "AMBIGUOUS_EDGE_CONTINUATION",
                        "warning",
                        current_waypoint,
                        "multiple forward candidates scored similarly",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints) - 1,
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                    )
                )
            if selected_waypoint is None:
                events.append(
                    self._make_event(
                        "EDGE_ENDPOINT_NOT_REACHED",
                        "error",
                        current_waypoint,
                        "no admissible continuation candidate matched the endpoint",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints) - 1,
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                    )
                )
                break

            if _lane_direction_sign(getattr(selected_waypoint, "lane_id", 0)) != _lane_direction_sign(getattr(current_waypoint, "lane_id", 0)):
                events.append(
                    self._make_event(
                        "UNEXPECTED_DIRECTION_CHANGE",
                        "error",
                        selected_waypoint,
                        "candidate changed travel direction",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints),
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                        selected_continuation=self._waypoint_signature_string(selected_waypoint),
                        heading_delta_deg=abs(
                            _normalized_yaw_delta(
                                float(getattr(getattr(selected_waypoint.transform, "rotation", None), "yaw", 0.0)),
                                float(getattr(getattr(current_waypoint.transform, "rotation", None), "yaw", 0.0)),
                            )
                        ),
                    )
                )
                break

            same_lane_signature = self.lane_signature(selected_waypoint) == self.lane_signature(current_waypoint)
            target_signature = self.lane_signature(target_waypoint)
            if not same_lane_signature and self.lane_signature(selected_waypoint) != target_signature:
                events.append(
                    self._make_event(
                        "UNEXPECTED_LANE_CHANGE",
                        "warning",
                        selected_waypoint,
                        "candidate changed lane before the expected endpoint topology",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints),
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                        selected_continuation=self._waypoint_signature_string(selected_waypoint),
                    )
                )

            distance_before = _location_distance(current_waypoint.transform.location, target_waypoint.transform.location)
            distance_after = _location_distance(selected_waypoint.transform.location, target_waypoint.transform.location)
            if distance_after > distance_before + float(self.config.edge_sampling_interval_m) * 0.25:
                events.append(
                    self._make_event(
                        "BACKWARD_PROGRESS_DETECTED",
                        "error",
                        selected_waypoint,
                        "selected branch moved away from the expected endpoint",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints),
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                        selected_continuation=self._waypoint_signature_string(selected_waypoint),
                    )
                )
                break

            position_key = (round(float(selected_waypoint.transform.location.x), 2), round(float(selected_waypoint.transform.location.y), 2))
            if position_key in visited_positions:
                events.append(
                    self._make_event(
                        "EDGE_SAMPLING_LOOP",
                        "error",
                        selected_waypoint,
                        "dense waypoint traversal repeated a previously visited waypoint",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints),
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                        selected_continuation=self._waypoint_signature_string(selected_waypoint),
                    )
                )
                break

            segment_distance = _location_distance(current_waypoint.transform.location, selected_waypoint.transform.location)
            travelled += segment_distance
            if segment_distance <= duplicate_distance:
                events.append(
                    self._make_event(
                        "EDGE_SAMPLING_LOOP",
                        "warning",
                        selected_waypoint,
                        "dense traversal produced a near-duplicate waypoint",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints),
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                        selected_continuation=self._waypoint_signature_string(selected_waypoint),
                    )
                )
                break

            sampled_waypoints.append(selected_waypoint)
            visited_positions.add(position_key)
            current_waypoint = selected_waypoint

            if _location_distance(current_waypoint.transform.location, target_waypoint.transform.location) <= endpoint_match_distance:
                if _location_distance(current_waypoint.transform.location, target_waypoint.transform.location) > duplicate_distance:
                    travelled += _location_distance(current_waypoint.transform.location, target_waypoint.transform.location)
                    sampled_waypoints.append(target_waypoint)
                return _DensePathResult(tuple(sampled_waypoints), True, travelled, tuple(events))

            if step_index + 1 >= max_steps:
                events.append(
                    self._make_event(
                        "EDGE_ENDPOINT_NOT_REACHED",
                        "error",
                        current_waypoint,
                        "maximum dense edge sampling steps were exceeded",
                        distance_m=travelled,
                        sample_index=len(sampled_waypoints) - 1,
                        expected_continuation=self._waypoint_signature_string(target_waypoint),
                    )
                )

        if _location_distance(sampled_waypoints[-1].transform.location, target_waypoint.transform.location) > duplicate_distance:
            sampled_waypoints.append(target_waypoint)
        return _DensePathResult(tuple(sampled_waypoints), False, travelled, tuple(events))

    def _select_best_candidate(self, current_waypoint, target_waypoint, candidates):
        scored = []
        current_yaw = float(getattr(getattr(current_waypoint.transform, "rotation", None), "yaw", 0.0))
        target_yaw = float(getattr(getattr(target_waypoint.transform, "rotation", None), "yaw", current_yaw))
        target_signature = self.lane_signature(target_waypoint)
        current_signature = self.lane_signature(current_waypoint)
        current_distance = _location_distance(current_waypoint.transform.location, target_waypoint.transform.location)
        expected_direction_sign = _lane_direction_sign(getattr(target_waypoint, "lane_id", 0)) or _lane_direction_sign(getattr(current_waypoint, "lane_id", 0))
        for candidate in candidates:
            direction_penalty = 0.0
            candidate_direction = _lane_direction_sign(getattr(candidate, "lane_id", 0))
            current_direction = _lane_direction_sign(getattr(current_waypoint, "lane_id", 0))
            if candidate_direction != current_direction or candidate_direction != expected_direction_sign:
                direction_penalty += 10000.0
            lane_penalty = 0.0
            candidate_signature = self.lane_signature(candidate)
            if candidate_signature != current_signature and candidate_signature != target_signature:
                lane_penalty += 120.0
            road_penalty = 0.0
            if int(getattr(candidate, "road_id", 0)) != int(getattr(target_waypoint, "road_id", 0)):
                road_penalty += 15.0
            section_penalty = 0.0
            if int(getattr(candidate, "section_id", 0)) != int(getattr(target_waypoint, "section_id", 0)):
                section_penalty += 4.0
            target_distance = _location_distance(candidate.transform.location, target_waypoint.transform.location)
            progress_penalty = 0.0
            distance_progress = current_distance - target_distance
            if distance_progress <= 0.0:
                progress_penalty += 1200.0
            elif distance_progress < float(self.config.edge_sampling_interval_m) * 0.2:
                progress_penalty += 200.0
            heading_penalty = abs(
                _normalized_yaw_delta(
                    float(getattr(getattr(candidate.transform, "rotation", None), "yaw", target_yaw)),
                    target_yaw,
                )
            ) * 0.05
            continuity_penalty = abs(
                _normalized_yaw_delta(
                    float(getattr(getattr(candidate.transform, "rotation", None), "yaw", current_yaw)),
                    current_yaw,
                )
            ) * 0.02
            endpoint_bonus = -200.0 if target_distance <= float(self.config.endpoint_match_distance_m) else 0.0
            score = direction_penalty + lane_penalty + road_penalty + section_penalty + progress_penalty + target_distance + heading_penalty + continuity_penalty + endpoint_bonus
            scored.append((score, target_distance, candidate))
        scored.sort(key=lambda item: (item[0], item[1]))
        if not scored:
            return None, False
        ambiguous = len(scored) > 1 and abs(float(scored[0][0]) - float(scored[1][0])) < 5.0
        return scored[0][2], ambiguous

    def _make_event(
        self,
        code: str,
        severity: str,
        waypoint,
        message: str,
        *,
        distance_m: float | None = None,
        sample_index: int | None = None,
        expected_continuation: str | None = None,
        selected_continuation: str | None = None,
        heading_delta_deg: float | None = None,
    ) -> RouteSamplingEvent:
        return RouteSamplingEvent(
            code=code,
            severity=severity,
            message=message,
            distance_m=None if distance_m is None else round(float(distance_m), 3),
            road_id=int(getattr(waypoint, "road_id", 0)) if waypoint is not None else None,
            section_id=int(getattr(waypoint, "section_id", 0)) if waypoint is not None else None,
            lane_id=int(getattr(waypoint, "lane_id", 0)) if waypoint is not None else None,
            sample_index=None if sample_index is None else int(sample_index),
            expected_continuation=expected_continuation,
            selected_continuation=selected_continuation,
            heading_delta_deg=None if heading_delta_deg is None else round(float(heading_delta_deg), 3),
        )

    def _waypoint_signature_string(self, waypoint) -> str | None:
        if waypoint is None:
            return None
        return (
            f"road={int(getattr(waypoint, 'road_id', 0))},"
            f"section={int(getattr(waypoint, 'section_id', 0))},"
            f"lane={int(getattr(waypoint, 'lane_id', 0))},"
            f"s={round(float(getattr(waypoint, 's', 0.0)), 2)}"
        )

    def _dedupe_append(self, sampled_waypoints):
        if not sampled_waypoints:
            return []
        return list(sampled_waypoints[1:])

    def _fallback_sparse_append(self, current_waypoint, target_waypoint):
        if current_waypoint is None or target_waypoint is None:
            return []
        if _location_distance(current_waypoint.transform.location, target_waypoint.transform.location) <= float(self.config.waypoint_duplicate_distance_m):
            return []
        return [target_waypoint]


def _to_location(transform_spec: TransformSpec):
    if carla is not None:
        return carla.Location(
            x=float(transform_spec.x),
            y=float(transform_spec.y),
            z=float(transform_spec.z),
        )

    class _Location:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    return _Location(float(transform_spec.x), float(transform_spec.y), float(transform_spec.z))
