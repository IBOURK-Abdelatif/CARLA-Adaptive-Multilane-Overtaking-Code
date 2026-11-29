"""Registry for project-owned CARLA actors."""
from __future__ import annotations

from dataclasses import replace

from contracts import ActorRecord, ActorRole

from .settings import transform_to_spec


def build_project_role_name(prefix: str, role: ActorRole | str) -> str:
    value = role.value if isinstance(role, ActorRole) else str(role)
    return f"{str(prefix).strip()}:{value}"


def parse_project_role_name(role_name: str | None, prefix: str) -> ActorRole | None:
    if role_name is None:
        return None
    normalized = str(role_name).strip()
    expected_prefix = f"{str(prefix).strip()}:"
    if not normalized.startswith(expected_prefix):
        return None
    role_token = normalized[len(expected_prefix):]
    try:
        return ActorRole(role_token)
    except ValueError:
        return None


class ProjectActorRegistry:
    """Track actors created by the new project and their destruction state."""

    def __init__(self) -> None:
        self._records: dict[int, ActorRecord] = {}

    def register(
        self,
        actor,
        project_role: ActorRole,
        map_name: str,
        created_timestamp_s: float,
    ) -> ActorRecord:
        actor_id = int(getattr(actor, "id"))
        if actor_id in self._records:
            raise ValueError(f"Actor {actor_id} is already registered.")
        record = ActorRecord(
            actor_id=actor_id,
            actor_type=str(getattr(actor, "type_id", "unknown")),
            project_role=project_role,
            map_name=str(map_name),
            creation_timestamp_s=float(created_timestamp_s),
            spawn_transform=transform_to_spec(getattr(actor, "get_transform", lambda: None)()),
            ownership_status="project_owned",
        )
        self._records[actor_id] = record
        return record

    def mark_destroyed(self, actor_id: int, success: bool, destruction_result: str | None) -> ActorRecord | None:
        if actor_id not in self._records:
            return None
        record = self._records[actor_id]
        if record.destroyed and success:
            return record
        updated = replace(
            record,
            destroyed=bool(success) or record.destroyed,
            destruction_result=destruction_result,
        )
        self._records[actor_id] = updated
        return updated

    def get(self, actor_id: int) -> ActorRecord | None:
        return self._records.get(actor_id)

    def active_records(self) -> tuple[ActorRecord, ...]:
        return tuple(
            record
            for _, record in sorted(self._records.items())
            if not record.destroyed
        )

    def all_records(self) -> tuple[ActorRecord, ...]:
        return tuple(record for _, record in sorted(self._records.items()))

    def __len__(self) -> int:
        return len(self._records)

