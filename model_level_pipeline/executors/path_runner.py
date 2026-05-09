"""Path-level replay and verification for OptimizationPoint combinations."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from model_level_pipeline.core.optimization_point import OptimizationPoint
from model_level_pipeline.core.path_planner import PathCandidate
from model_level_pipeline.reports.optimization_points import load_optimization_points_report


PATH_RESULT_SCHEMA_VERSION = 1
BEST_PATH_SCHEMA_VERSION = 1

VerifyFn = Callable[[PathCandidate, OptimizationPoint], tuple[bool, dict[str, Any]]]
MeasureFn = Callable[[PathCandidate, tuple[OptimizationPoint, ...]], dict[str, Any]]


@dataclass(frozen=True)
class PathStepResult:
    point_id: str
    candidate_id: str
    action_id: str
    status: str
    apply_command: list[str] | None = None
    verify_pass: bool | None = None
    verify_metrics: dict[str, Any] = field(default_factory=dict)
    failure_stage: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "point_id": self.point_id,
            "candidate_id": self.candidate_id,
            "action_id": self.action_id,
            "status": self.status,
            "apply_command": self.apply_command,
            "verify_pass": self.verify_pass,
            "verify_metrics": _jsonable(self.verify_metrics),
            "failure_stage": self.failure_stage,
            "error": self.error,
        }
        return {key: value for key, value in payload.items() if value is not None}


@dataclass(frozen=True)
class PathRunResult:
    path_id: str
    point_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    status: str
    final_verdict: str
    correctness_pass: bool
    failed_at: str | None = None
    failure_stage: str | None = None
    error: str | None = None
    before_metrics: dict[str, Any] = field(default_factory=dict)
    after_metrics: dict[str, Any] = field(default_factory=dict)
    primary_metric: str | None = None
    primary_improvement: float | None = None
    steps: tuple[PathStepResult, ...] = ()
    artifacts: dict[str, Any] = field(default_factory=dict)
    schema_version: int = PATH_RESULT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "path_id": self.path_id,
            "point_ids": list(self.point_ids),
            "candidate_ids": list(self.candidate_ids),
            "status": self.status,
            "final_verdict": self.final_verdict,
            "correctness_pass": self.correctness_pass,
            "failed_at": self.failed_at,
            "failure_stage": self.failure_stage,
            "error": self.error,
            "before_metrics": _jsonable(self.before_metrics),
            "after_metrics": _jsonable(self.after_metrics),
            "primary_metric": self.primary_metric,
            "primary_improvement": self.primary_improvement,
            "steps": [step.to_dict() for step in self.steps],
            "artifacts": _jsonable(self.artifacts),
        }
        return {key: value for key, value in payload.items() if value is not None}


@dataclass(frozen=True)
class PathRunnerConfig:
    primary_metric: str | None = None
    min_gain: float = 0.0


class PathRunner:
    """Replay candidate path patches and record path-level evidence."""

    def __init__(
        self,
        *,
        patch_repo: str | Path,
        workspace: str | Path,
        verify_fn: VerifyFn,
        measure_fn: MeasureFn,
        config: PathRunnerConfig | None = None,
    ):
        self.patch_repo = Path(patch_repo)
        self.workspace = Path(workspace)
        self.verify_fn = verify_fn
        self.measure_fn = measure_fn
        self.config = config or PathRunnerConfig()

    def run_path(self, path: PathCandidate, points: tuple[OptimizationPoint, ...] | list[OptimizationPoint]) -> PathRunResult:
        by_id = {point.point_id: point for point in points}
        ordered_points = tuple(by_id[point_id] for point_id in path.point_ids if point_id in by_id)
        path_dir = self.workspace / "path_experiments" / path.path_id
        path_dir.mkdir(parents=True, exist_ok=True)
        applied: list[Path] = []
        steps: list[PathStepResult] = []
        failed_at: str | None = None
        failure_stage: str | None = None
        error: str | None = None

        before_metrics = dict(ordered_points[0].before_metrics) if ordered_points else {}
        after_metrics: dict[str, Any] = {}
        primary_metric = self.config.primary_metric or _primary_metric(ordered_points)
        primary_improvement: float | None = None

        try:
            for point in ordered_points:
                patch_path = self._patch_path(point)
                apply_command = ["git", "apply", "--whitespace=nowarn", str(patch_path)]
                try:
                    subprocess.run(
                        ["git", "apply", "--check", "--whitespace=nowarn", str(patch_path)],
                        cwd=self.patch_repo,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    subprocess.run(
                        apply_command,
                        cwd=self.patch_repo,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    applied.append(patch_path)
                except (OSError, subprocess.CalledProcessError) as exc:
                    failed_at = point.point_id
                    failure_stage = "apply"
                    error = _subprocess_error(exc)
                    steps.append(
                        PathStepResult(
                            point_id=point.point_id,
                            candidate_id=point.candidate_id,
                            action_id=point.action_id,
                            status="failed",
                            apply_command=apply_command,
                            failure_stage=failure_stage,
                            error=error,
                        )
                    )
                    break

                try:
                    verify_pass, verify_metrics = self.verify_fn(path, point)
                except Exception as exc:  # pragma: no cover - integration safety
                    verify_pass = False
                    verify_metrics = {}
                    error = str(exc)
                if not verify_pass:
                    failed_at = point.point_id
                    failure_stage = "verify"
                    error = error or "correctness failed"
                    steps.append(
                        PathStepResult(
                            point_id=point.point_id,
                            candidate_id=point.candidate_id,
                            action_id=point.action_id,
                            status="failed",
                            apply_command=apply_command,
                            verify_pass=False,
                            verify_metrics=verify_metrics,
                            failure_stage=failure_stage,
                            error=error,
                        )
                    )
                    break

                steps.append(
                    PathStepResult(
                        point_id=point.point_id,
                        candidate_id=point.candidate_id,
                        action_id=point.action_id,
                        status="verified",
                        apply_command=apply_command,
                        verify_pass=True,
                        verify_metrics=verify_metrics,
                    )
                )

            if failed_at is None:
                try:
                    after_metrics = self.measure_fn(path, ordered_points)
                except Exception as exc:  # pragma: no cover - integration safety
                    failure_stage = "measure"
                    error = str(exc)
                    failed_at = path.path_id
                primary_improvement = _improvement(before_metrics, after_metrics, primary_metric)
        finally:
            revert_error = self._revert_applied(applied)
            if revert_error and error:
                error = f"{error}; revert failed: {revert_error}"
            elif revert_error:
                error = f"revert failed: {revert_error}"
                failure_stage = "revert"
                failed_at = failed_at or path.path_id

        success = failed_at is None and primary_improvement is not None and primary_improvement >= self.config.min_gain
        result = PathRunResult(
            path_id=path.path_id,
            point_ids=path.point_ids,
            candidate_ids=path.candidate_ids,
            status="verified" if success else "failed",
            final_verdict="keep" if success else "revert",
            correctness_pass=failed_at is None or failure_stage not in {"verify", "apply"},
            failed_at=failed_at,
            failure_stage=failure_stage,
            error=error,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            primary_metric=primary_metric,
            primary_improvement=primary_improvement,
            steps=tuple(steps),
            artifacts={
                "path_result": str(path_dir / "result.json"),
                "source_point_ids": list(path.point_ids),
                "note": "path-level improvement is measured by measure_fn after replay, not by summing single-point gains",
            },
        )
        _write_json(path_dir / "result.json", result.to_dict())
        return result

    def _patch_path(self, point: OptimizationPoint) -> Path:
        if not point.patch_file:
            raise FileNotFoundError(f"point has no patch_file: {point.point_id}")
        path = Path(point.patch_file)
        if not path.is_absolute():
            path = self.workspace / path
        if not path.exists():
            raise FileNotFoundError(f"point patch_file does not exist: {path}")
        return path

    def _revert_applied(self, patches: list[Path]) -> str | None:
        errors: list[str] = []
        for patch in reversed(patches):
            reverse = subprocess.run(
                ["git", "apply", "-R", "--whitespace=nowarn", str(patch)],
                cwd=self.patch_repo,
                capture_output=True,
                text=True,
            )
            if reverse.returncode == 0:
                continue
            detail = (reverse.stderr or reverse.stdout or f"exit code {reverse.returncode}").strip()
            errors.append(f"{patch}: {detail}")
        return "; ".join(errors) if errors else None


def run_path_candidates(
    *,
    path_candidates_json: str | Path,
    optimization_points_json: str | Path,
    patch_repo: str | Path,
    workspace: str | Path,
    verify_fn: VerifyFn,
    measure_fn: MeasureFn,
    config: PathRunnerConfig | None = None,
    max_paths: int | None = None,
) -> tuple[PathRunResult, ...]:
    """Run planned path candidates and write best_path/path_summary reports."""

    points = load_optimization_points_report(optimization_points_json)
    paths = _load_path_candidates(path_candidates_json)
    selected_paths = paths[:max_paths] if max_paths is not None else paths
    runner = PathRunner(
        patch_repo=patch_repo,
        workspace=workspace,
        verify_fn=verify_fn,
        measure_fn=measure_fn,
        config=config,
    )
    results = tuple(runner.run_path(path, points) for path in selected_paths)
    write_best_path_report(workspace, results)
    write_path_summary(workspace, results)
    return results


def write_best_path_report(workspace: str | Path, results: tuple[PathRunResult, ...] | list[PathRunResult]) -> Path:
    root = Path(workspace)
    best = _best_result(results)
    payload = {
        "schema_version": BEST_PATH_SCHEMA_VERSION,
        "best_path": best.to_dict() if best is not None else None,
        "results": [result.to_dict() for result in results],
    }
    path = root / "reports" / "best_path.json"
    _write_json(path, payload)
    return path


def write_path_summary(workspace: str | Path, results: tuple[PathRunResult, ...] | list[PathRunResult]) -> Path:
    root = Path(workspace)
    lines = [
        "# Path Summary",
        "",
        "| path | verdict | correctness | primary improvement | failed at | evidence |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            "| {path} | {verdict} | {correctness} | {improvement} | {failed_at} | {evidence} |".format(
                path=result.path_id,
                verdict=result.final_verdict,
                correctness=result.correctness_pass,
                improvement="" if result.primary_improvement is None else f"{result.primary_improvement:.6f}",
                failed_at=result.failed_at or "",
                evidence=result.artifacts.get("path_result", ""),
            )
        )
    path = root / "reports" / "path_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _load_path_candidates(path: str | Path) -> tuple[PathCandidate, ...]:
    from model_level_pipeline.core.path_planner import load_path_candidates

    return load_path_candidates(path)


def _best_result(results: tuple[PathRunResult, ...] | list[PathRunResult]) -> PathRunResult | None:
    verified = [result for result in results if result.final_verdict == "keep" and result.primary_improvement is not None]
    if not verified:
        return None
    return max(verified, key=lambda result: result.primary_improvement or 0.0)


def _primary_metric(points: tuple[OptimizationPoint, ...]) -> str | None:
    for point in points:
        primary = point.improvement.get("primary_metric")
        if primary:
            return str(primary)
    return None


def _improvement(before_metrics: dict[str, Any], after_metrics: dict[str, Any], primary_metric: str | None) -> float | None:
    if not primary_metric:
        return None
    before = _metric_value(before_metrics.get(primary_metric))
    after = _metric_value(after_metrics.get(primary_metric))
    if before in (None, 0.0) or after is None:
        return None
    direction = str(_as_metric(after_metrics.get(primary_metric)).get("direction") or _as_metric(before_metrics.get(primary_metric)).get("direction") or "")
    if "higher" in direction:
        return (after - before) / before
    return (before - after) / before


def _metric_value(metric: Any) -> float | None:
    value = _as_metric(metric).get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_metric(metric: Any) -> dict[str, Any]:
    return metric if isinstance(metric, dict) else {}


def _subprocess_error(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        detail = (exc.stderr or exc.stdout or f"exit code {exc.returncode}").strip()
        return detail
    return str(exc)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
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
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)
