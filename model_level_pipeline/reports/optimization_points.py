"""OptimizationPoint recording and session-level aggregation."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from model_level_pipeline.core.optimization_point import (
    OptimizationPoint,
    OptimizationPointConfig,
    extract_optimization_point,
    optimization_point_from_dict,
)


OPTIMIZATION_POINTS_REPORT_SCHEMA_VERSION = 1


def write_experiment_optimization_point(
    experiment: Any,
    state: Any | None,
    *,
    experiment_dir: str | Path,
    session_dir: str | Path,
    config: OptimizationPointConfig | None = None,
) -> OptimizationPoint | None:
    """Write ``optimization_point.json`` for a recorded experiment if possible."""

    point = extract_optimization_point(
        experiment,
        state,
        experiment_dir=experiment_dir,
        session_dir=session_dir,
        config=config,
    )
    if point is None:
        return None
    _write_json(Path(experiment_dir) / "optimization_point.json", point.to_dict())
    return point


def collect_optimization_points(root_dir: str | Path) -> tuple[OptimizationPoint, ...]:
    """Read all experiment-level OptimizationPoint files below a workspace/session."""

    root = Path(root_dir)
    points: list[OptimizationPoint] = []
    for path in sorted((root / "experiments").glob("*/optimization_point.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        point = optimization_point_from_dict(payload)
        points.append(point)
    return tuple(_sort_points(points))


def write_optimization_points_report(root_dir: str | Path) -> Path:
    """Refresh ``reports/optimization_points.json`` from experiment point files."""

    root = Path(root_dir)
    points = collect_optimization_points(root)
    payload = {
        "schema_version": OPTIMIZATION_POINTS_REPORT_SCHEMA_VERSION,
        "points": [point.to_dict() for point in points],
        "eligible_points": [point.to_dict() for point in points if point.eligible],
        "ineligible_points": [point.to_dict() for point in points if not point.eligible],
        "summary": {
            "total": len(points),
            "eligible": sum(1 for point in points if point.eligible),
            "ineligible": sum(1 for point in points if not point.eligible),
            "families": sorted({point.family for point in points}),
        },
    }
    path = root / "reports" / "optimization_points.json"
    _write_json(path, payload)
    return path


def load_optimization_points_report(path: str | Path) -> tuple[OptimizationPoint, ...]:
    """Load points from a report file or from a raw point-list JSON."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raw_points = payload
    elif isinstance(payload, dict):
        raw_points = payload.get("points") or payload.get("eligible_points") or []
    else:
        raw_points = []
    points = [optimization_point_from_dict(item) for item in raw_points if isinstance(item, dict)]
    return tuple(_sort_points(points))


def _sort_points(points: list[OptimizationPoint] | tuple[OptimizationPoint, ...]) -> list[OptimizationPoint]:
    return sorted(
        points,
        key=lambda point: (
            0 if point.eligible else 1,
            point.family,
            -float(point.improvement.get("primary_improvement") or 0.0),
            point.point_id,
        ),
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)
    return str(value)
