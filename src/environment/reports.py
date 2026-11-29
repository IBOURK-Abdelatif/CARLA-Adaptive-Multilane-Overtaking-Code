"""Artifact helpers for Phase 1 lifecycle reports."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
import json
import uuid


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_slug(value: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value or "").strip())
    compact = "_".join(part for part in text.split("_") if part)
    return compact or "run"


def make_run_id(prefix: str, map_name: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    if map_name:
        return f"{safe_slug(prefix)}_{safe_slug(map_name)}_{stamp}_{suffix}"
    return f"{safe_slug(prefix)}_{stamp}_{suffix}"


def to_serializable(value):
    if is_dataclass(value):
        return {
            field.name: to_serializable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(item) for item in value]
    return value


def write_json(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_serializable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return str(path)

