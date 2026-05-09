"""Vertical smoke runner for one configured model-level optimization experiment.

This module intentionally wires existing pipeline pieces together instead of
adding a new execution engine.  It is for the V2 execution vertical slice:
artifact-backed before analysis, one patch-based action, correctness
verification, artifact-producing measurement, after analysis, decision, and
session recording.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from model_level_pipeline.core.schema import Direction, Metric, Objective, Scenario
from model_level_pipeline.core.state import OptimizationState
from model_level_pipeline.executors.experiment_runner import run_experiment
from model_level_pipeline.executors.patch_executor import (
    ActionContext,
    ActionDispatcher,
    build_dispatch_apply_fn,
    build_dispatch_revert_fn,
)
from model_level_pipeline.infrastructure.workspace import SessionPaths
from model_level_pipeline.strategies import get_candidate


VerifyFn = Callable[[], tuple[bool, dict[str, Any]]]
MeasureFn = Callable[[], None]


@dataclass(frozen=True)
class VerticalSliceRun:
    """Result pointers for a completed vertical smoke run."""

    state: OptimizationState
    session_paths: SessionPaths
    before_run_dir: Path
    after_run_dir: Path
    patch_repo: Path
    latest_experiment: dict[str, Any]
    timeline: dict[str, Any]
    result: dict[str, Any]


def run_vertical_slice(
    *,
    before_run_dir: Path,
    after_artifact_source: Path,
    after_run_dir: Path,
    patch_repo: Path,
    workspace: Path,
    scenario: Scenario,
    objective: Objective,
    patch_file: Path,
    candidate_id: str = "memory.copy_cast_cleanup",
    session_paths: SessionPaths | None = None,
    verify_fn: VerifyFn | None = None,
    measure_fn: MeasureFn | None = None,
    state: OptimizationState | None = None,
) -> VerticalSliceRun:
    """Run one artifact-backed, patch-based optimization experiment.

    The default measurement function is intentionally lightweight: it copies
    only the run-artifact JSON files needed by ``analyze_model(after_run_dir)``.
    Real benchmark execution can replace it by passing ``measure_fn``.
    """

    before_run_dir = before_run_dir.resolve()
    after_artifact_source = after_artifact_source.resolve()
    after_run_dir = after_run_dir.resolve()
    patch_repo = patch_repo.resolve()
    workspace = workspace.resolve()
    patch_file = patch_file.resolve()

    candidate = get_candidate(candidate_id)
    if candidate is None:
        raise ValueError(f"Unknown candidate_id: {candidate_id}")
    if not patch_file.exists():
        raise ValueError(f"Patch file does not exist: {patch_file}")

    paths = session_paths or _default_session_paths(workspace, scenario)
    paths.write_session_files(
        metadata={
            "before_run_dir": before_run_dir,
            "after_artifact_source": after_artifact_source,
            "after_run_dir": after_run_dir,
            "patch_repo": patch_repo,
            "patch_file": patch_file,
            "candidate_id": candidate_id,
        }
    )

    dispatcher = ActionDispatcher()
    context = ActionContext(
        repo_dir=patch_repo,
        workspace=paths.session_dir,
        metadata={"patches": {candidate.action_id: str(patch_file)}},
    )
    next_state = state or OptimizationState(state_id="vertical_smoke", model_id=scenario.model_name)
    next_verify_fn = verify_fn or _default_verify_fn
    next_measure_fn = measure_fn or _artifact_copy_measure_fn(
        source=after_artifact_source,
        target=after_run_dir,
    )

    final_state = run_experiment(
        run_dir=before_run_dir,
        after_run_dir=after_run_dir,
        scenario=scenario,
        objective=objective,
        workspace=paths.session_dir,
        session_paths=paths,
        profile_fn=_unused_profile_fn,
        apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
        revert_fn=build_dispatch_revert_fn(dispatcher, context),
        verify_fn=next_verify_fn,
        measure_fn=next_measure_fn,
        registry=[candidate],
        state=next_state,
    )

    latest = _load_json(paths.latest_experiment_json)
    result_path = paths.session_dir / latest["result_json"]
    return VerticalSliceRun(
        state=final_state,
        session_paths=paths,
        before_run_dir=before_run_dir,
        after_run_dir=after_run_dir,
        patch_repo=patch_repo,
        latest_experiment=latest,
        timeline=_load_json(paths.timeline_json),
        result=_load_json(result_path),
    )


def _default_session_paths(workspace: Path, scenario: Scenario) -> SessionPaths:
    return SessionPaths(
        root=workspace / "model_level_runs",
        model_slug=_slug(scenario.model_name),
        scenario_slug=_scenario_slug(scenario),
        session_id=f"session_{uuid.uuid4().hex[:8]}",
    )


def _scenario_slug(scenario: Scenario) -> str:
    return _slug(
        f"bs{scenario.batch_size}_in{scenario.input_len}_out{scenario.output_len}_"
        f"{scenario.dtype}_{scenario.device}_tp{scenario.tp_size}_pp{scenario.pp_size}"
    )


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"


def _default_verify_fn() -> tuple[bool, dict[str, Any]]:
    return True, {"cosine": Metric("cosine", 1.0, "", Direction.HIGHER_IS_BETTER)}


def _artifact_copy_measure_fn(*, source: Path, target: Path) -> MeasureFn:
    def measure() -> None:
        _copy_required_run_artifacts(source=source, target=target)

    return measure


def _copy_required_run_artifacts(*, source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"after_artifact_source does not exist: {source}")
    if source == target:
        raise ValueError("after_artifact_source and after_run_dir must be different for smoke measurement")

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    for name in ("optimization_result.json", "optimization_experiments_summary.json", ".status.json"):
        src = source / name
        if src.exists():
            shutil.copy2(src, target / name)

    source_experiments = source / "experiments"
    if source_experiments.exists():
        target_experiments = target / "experiments"
        target_experiments.mkdir()
        for item in source_experiments.glob("*.json"):
            shutil.copy2(item, target_experiments / item.name)


def _unused_profile_fn() -> Any:
    raise RuntimeError("profile_fn should not be used when analysis_fn and after_analysis_fn are wired")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = ["VerticalSliceRun", "run_vertical_slice"]
