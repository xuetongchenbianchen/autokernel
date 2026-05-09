"""Read-only path planning over recorded OptimizationPoint evidence."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_level_pipeline.core.optimization_point import OptimizationPoint, optimization_point_from_dict
from model_level_pipeline.reports.optimization_points import load_optimization_points_report


PATH_CANDIDATES_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PathPlannerConfig:
    max_path_len: int = 3
    beam_width: int = 3
    risk_weight: float = 0.30
    cost_weight: float = 0.20
    unlock_weight: float = 0.10


@dataclass(frozen=True)
class PathCandidate:
    path_id: str
    point_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    families: tuple[str, ...]
    score: float
    estimated_single_point_improvement: float
    risk: float
    cost: float
    unlock_count: int
    status: str = "planned"
    rejected: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "point_ids": list(self.point_ids),
            "candidate_ids": list(self.candidate_ids),
            "families": list(self.families),
            "score": self.score,
            "estimated_single_point_improvement": self.estimated_single_point_improvement,
            "risk": self.risk,
            "cost": self.cost,
            "unlock_count": self.unlock_count,
            "status": self.status,
            "rejected": [dict(item) for item in self.rejected],
        }


def plan_paths(
    points: tuple[OptimizationPoint, ...] | list[OptimizationPoint | dict[str, Any]],
    *,
    config: PathPlannerConfig | None = None,
) -> tuple[PathCandidate, ...]:
    """Generate read-only candidate paths from eligible OptimizationPoints."""

    cfg = config or PathPlannerConfig()
    point_list = _normalize_points(points)
    eligible = [point for point in point_list if point.eligible]
    rejected: list[dict[str, Any]] = []
    candidates: list[PathCandidate] = []
    max_len = max(1, int(cfg.max_path_len))

    for size in range(1, min(max_len, len(eligible)) + 1):
        for combo in itertools.permutations(eligible, size):
            rejected_reason = _path_rejection(combo)
            if rejected_reason is not None:
                rejected.append(_rejection(combo, rejected_reason))
                continue
            candidates.append(_path_candidate(combo, cfg, rejected=tuple(rejected)))

    deduped: dict[tuple[str, ...], PathCandidate] = {}
    for candidate in candidates:
        key = tuple(candidate.point_ids)
        existing = deduped.get(key)
        if existing is None or candidate.score > existing.score:
            deduped[key] = candidate
    ranked = sorted(deduped.values(), key=lambda item: item.score, reverse=True)
    width = max(1, int(cfg.beam_width))
    return tuple(
        PathCandidate(
            path_id=f"path_{index + 1:04d}",
            point_ids=path.point_ids,
            candidate_ids=path.candidate_ids,
            families=path.families,
            score=path.score,
            estimated_single_point_improvement=path.estimated_single_point_improvement,
            risk=path.risk,
            cost=path.cost,
            unlock_count=path.unlock_count,
            status=path.status,
            rejected=path.rejected,
        )
        for index, path in enumerate(ranked[:width])
    )


def plan_paths_from_report(
    optimization_points_json: str | Path,
    *,
    output_path: str | Path | None = None,
    config: PathPlannerConfig | None = None,
) -> tuple[PathCandidate, ...]:
    """Read ``optimization_points.json`` and optionally write path candidates."""

    points = load_optimization_points_report(optimization_points_json)
    paths = plan_paths(points, config=config)
    if output_path is not None:
        write_path_candidates(output_path, paths, points=points, config=config)
    return paths


def write_path_candidates(
    path: str | Path,
    paths: tuple[PathCandidate, ...] | list[PathCandidate],
    *,
    points: tuple[OptimizationPoint, ...] | list[OptimizationPoint] = (),
    config: PathPlannerConfig | None = None,
) -> Path:
    cfg = config or PathPlannerConfig()
    output = Path(path)
    payload = {
        "schema_version": PATH_CANDIDATES_SCHEMA_VERSION,
        "planner": {
            "max_path_len": cfg.max_path_len,
            "beam_width": cfg.beam_width,
            "scoring": "single-point improvements are heuristic ordering only; final acceptance requires path_runner measurement",
        },
        "paths": [candidate.to_dict() for candidate in paths],
        "source_points": [point.point_id for point in points],
        "summary": {
            "path_count": len(paths),
            "eligible_points": sum(1 for point in points if point.eligible),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return output


def load_path_candidates(path: str | Path) -> tuple[PathCandidate, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_paths = payload.get("paths") if isinstance(payload, dict) else []
    paths = []
    for item in raw_paths or []:
        if not isinstance(item, dict):
            continue
        paths.append(
            PathCandidate(
                path_id=str(item.get("path_id", "unknown")),
                point_ids=tuple(str(value) for value in item.get("point_ids", ())),
                candidate_ids=tuple(str(value) for value in item.get("candidate_ids", ())),
                families=tuple(str(value) for value in item.get("families", ())),
                score=float(item.get("score", 0.0)),
                estimated_single_point_improvement=float(item.get("estimated_single_point_improvement", 0.0)),
                risk=float(item.get("risk", 0.0)),
                cost=float(item.get("cost", 0.0)),
                unlock_count=int(item.get("unlock_count", 0)),
                status=str(item.get("status", "planned")),
                rejected=tuple(dict(value) for value in item.get("rejected", ()) if isinstance(value, dict)),
            )
        )
    return tuple(paths)


def _normalize_points(points: tuple[OptimizationPoint, ...] | list[OptimizationPoint | dict[str, Any]]) -> list[OptimizationPoint]:
    normalized: list[OptimizationPoint] = []
    for point in points:
        if isinstance(point, OptimizationPoint):
            normalized.append(point)
        elif isinstance(point, dict):
            normalized.append(optimization_point_from_dict(point))
    return normalized


def _path_rejection(points: tuple[OptimizationPoint, ...]) -> str | None:
    candidate_ids = [point.candidate_id for point in points]
    if len(set(candidate_ids)) != len(candidate_ids):
        return "duplicate_candidate"
    families = [point.family for point in points]
    if len(set(families)) != len(families):
        return "same_family"
    scenarios = {_scenario_key(point.scenario) for point in points}
    if len(scenarios) > 1:
        return "scenario_mismatch"

    selected: set[str] = set()
    modified_files: set[str] = set()
    for point in points:
        deps = set(str(dep) for dep in point.composition.get("dependencies", ()))
        if deps - selected:
            return "dependency_not_satisfied"
        conflicts = set(str(conflict) for conflict in point.composition.get("conflicts", ()))
        if conflicts & selected:
            return "candidate_conflict"
        if set(point.modified_files) & modified_files:
            return "modified_file_overlap"
        selected.add(point.candidate_id)
        modified_files.update(point.modified_files)

    for left, right in itertools.permutations(points, 2):
        conflicts = set(str(conflict) for conflict in left.composition.get("conflicts", ()))
        if right.candidate_id in conflicts:
            return "candidate_conflict"
    return None


def _path_candidate(
    points: tuple[OptimizationPoint, ...],
    cfg: PathPlannerConfig,
    *,
    rejected: tuple[dict[str, Any], ...],
) -> PathCandidate:
    improvements = [float(point.improvement.get("primary_improvement") or 0.0) for point in points]
    risks = [float(point.composition.get("risk") or 0.0) for point in points]
    costs = [float(point.composition.get("cost") or 0.0) for point in points]
    unlock_count = sum(len(point.composition.get("unlocks") or ()) for point in points)
    estimated = sum(improvements)
    risk = sum(risks) / len(risks) if risks else 0.0
    cost = sum(costs)
    score = estimated - cfg.risk_weight * risk - cfg.cost_weight * cost + cfg.unlock_weight * unlock_count
    return PathCandidate(
        path_id="path_pending",
        point_ids=tuple(point.point_id for point in points),
        candidate_ids=tuple(point.candidate_id for point in points),
        families=tuple(point.family for point in points),
        score=score,
        estimated_single_point_improvement=estimated,
        risk=risk,
        cost=cost,
        unlock_count=unlock_count,
        rejected=rejected,
    )


def _rejection(points: tuple[OptimizationPoint, ...], reason: str) -> dict[str, Any]:
    return {
        "point_ids": [point.point_id for point in points],
        "candidate_ids": [point.candidate_id for point in points],
        "reason": reason,
    }


def _scenario_key(scenario: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    keys = ("model_name", "device", "dtype", "batch_size", "input_len", "output_len", "tp_size", "pp_size")
    return tuple((key, str(scenario.get(key))) for key in keys if key in scenario)
