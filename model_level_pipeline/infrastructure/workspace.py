"""Workspace path helpers for plans, experiments, and reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


WORKSPACE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PipelineWorkspace:
    root: Path

    @property
    def plans_dir(self) -> Path:
        return self.root / "plans"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SessionPaths:
    """Stable directory contract for one model/scenario optimization session."""

    root: Path
    model_slug: str
    scenario_slug: str
    session_id: str

    @property
    def session_dir(self) -> Path:
        return self.root / self.model_slug / self.scenario_slug / self.session_id

    @property
    def session_json(self) -> Path:
        return self.session_dir / "session.json"

    @property
    def paths_json(self) -> Path:
        return self.session_dir / "paths.json"

    @property
    def baseline_dir(self) -> Path:
        return self.session_dir / "baseline"

    @property
    def baseline_artifacts(self) -> Path:
        return self.baseline_dir / "run_artifacts"

    @property
    def baseline_analysis(self) -> Path:
        return self.baseline_dir / "analysis.json"

    @property
    def current_dir(self) -> Path:
        return self.session_dir / "current"

    @property
    def current_state_json(self) -> Path:
        return self.current_dir / "state.json"

    @property
    def latest_experiment_json(self) -> Path:
        return self.current_dir / "latest_experiment.json"

    @property
    def latest_analysis_json(self) -> Path:
        return self.current_dir / "latest_analysis.json"

    @property
    def latest_plan_json(self) -> Path:
        return self.current_dir / "latest_plan.json"

    @property
    def patches_dir(self) -> Path:
        return self.session_dir / "patches"

    @property
    def available_patches_dir(self) -> Path:
        return self.patches_dir / "available"

    @property
    def applied_patches_dir(self) -> Path:
        return self.patches_dir / "applied"

    @property
    def experiments_dir(self) -> Path:
        return self.session_dir / "experiments"

    @property
    def reports_dir(self) -> Path:
        return self.session_dir / "reports"

    @property
    def summary_md(self) -> Path:
        return self.reports_dir / "summary.md"

    @property
    def timeline_json(self) -> Path:
        return self.reports_dir / "timeline.json"

    @property
    def patch_points_md(self) -> Path:
        return self.reports_dir / "patch_points.md"

    def experiment(
        self,
        experiment_id: str,
        candidate_id: str,
        *,
        directory_name: str | None = None,
    ) -> "ExperimentPaths":
        return ExperimentPaths(
            session=self,
            experiment_id=experiment_id,
            candidate_id=candidate_id,
            directory_name=directory_name,
        )

    def create(self) -> None:
        for directory in (
            self.baseline_artifacts,
            self.current_dir,
            self.available_patches_dir,
            self.applied_patches_dir,
            self.experiments_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "root": str(self.root),
            "model_slug": self.model_slug,
            "scenario_slug": self.scenario_slug,
            "session_id": self.session_id,
            "session_dir": str(self.session_dir),
            "session_json": str(self.session_json),
            "paths_json": str(self.paths_json),
            "baseline": {
                "dir": str(self.baseline_dir),
                "run_artifacts": str(self.baseline_artifacts),
                "analysis": str(self.baseline_analysis),
            },
            "current": {
                "dir": str(self.current_dir),
                "state": str(self.current_state_json),
                "latest_experiment": str(self.latest_experiment_json),
                "latest_analysis": str(self.latest_analysis_json),
                "latest_plan": str(self.latest_plan_json),
            },
            "patches": {
                "dir": str(self.patches_dir),
                "available": str(self.available_patches_dir),
                "applied": str(self.applied_patches_dir),
            },
            "experiments": str(self.experiments_dir),
            "reports": {
                "dir": str(self.reports_dir),
                "summary": str(self.summary_md),
                "timeline": str(self.timeline_json),
                "patch_points": str(self.patch_points_md),
            },
        }

    def write_session_files(self, *, metadata: dict[str, Any] | None = None) -> None:
        self.create()
        session_data = {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "model_slug": self.model_slug,
            "scenario_slug": self.scenario_slug,
            "session_id": self.session_id,
        }
        if metadata:
            session_data["metadata"] = _jsonable(metadata)
        self.session_json.write_text(json.dumps(session_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.paths_json.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def write_run_artifacts_manifest(self, target_dir: Path, source_run_dir: Path, *, mode: str = "reference") -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "mode": mode,
            "source_run_dir": str(source_run_dir),
        }
        manifest_path = target_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest_path


@dataclass(frozen=True)
class ExperimentPaths:
    """Stable directory contract for one candidate experiment within a session."""

    session: SessionPaths
    experiment_id: str
    candidate_id: str
    directory_name: str | None = None

    @property
    def experiment_dir(self) -> Path:
        return self.session.experiments_dir / (self.directory_name or self.experiment_id)

    @property
    def before_dir(self) -> Path:
        return self.experiment_dir / "before"

    @property
    def before_artifacts(self) -> Path:
        return self.before_dir / "run_artifacts"

    @property
    def before_analysis(self) -> Path:
        return self.before_dir / "analysis.json"

    @property
    def apply_dir(self) -> Path:
        return self.experiment_dir / "apply"

    @property
    def plan_json(self) -> Path:
        return self.apply_dir / "plan.json"

    @property
    def actions_dir(self) -> Path:
        return self.apply_dir / "actions"

    def action_snapshot_dir(self, candidate_slug: str) -> Path:
        return self.actions_dir / candidate_slug

    @property
    def patch_file(self) -> Path:
        return self.apply_dir / "patch.patch"

    @property
    def patch_manifest_json(self) -> Path:
        return self.apply_dir / "patch_manifest.json"

    @property
    def plan_handle_json(self) -> Path:
        return self.apply_dir / "plan_handle.json"

    @property
    def backup_dir(self) -> Path:
        return self.apply_dir / "backups"

    @property
    def verify_dir(self) -> Path:
        return self.experiment_dir / "verify"

    @property
    def correctness_json(self) -> Path:
        return self.verify_dir / "correctness.json"

    @property
    def measure_dir(self) -> Path:
        return self.experiment_dir / "measure"

    @property
    def measure_json(self) -> Path:
        return self.measure_dir / "measure.json"

    @property
    def command_json(self) -> Path:
        return self.measure_dir / "command.json"

    @property
    def stdout_log(self) -> Path:
        return self.measure_dir / "stdout.log"

    @property
    def stderr_log(self) -> Path:
        return self.measure_dir / "stderr.log"

    @property
    def after_dir(self) -> Path:
        return self.experiment_dir / "after"

    @property
    def after_artifacts(self) -> Path:
        return self.after_dir / "run_artifacts"

    @property
    def after_analysis(self) -> Path:
        return self.after_dir / "analysis.json"

    @property
    def result_json(self) -> Path:
        return self.experiment_dir / "result.json"

    @property
    def state_before_json(self) -> Path:
        return self.experiment_dir / "state_before.json"

    @property
    def state_after_json(self) -> Path:
        return self.experiment_dir / "state_after.json"

    @property
    def timeline_json(self) -> Path:
        return self.experiment_dir / "timeline.json"

    def create(self) -> None:
        for directory in (
            self.before_artifacts,
            self.apply_dir,
            self.backup_dir,
            self.verify_dir,
            self.measure_dir,
            self.after_artifacts,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "candidate_id": self.candidate_id,
            "directory_name": self.directory_name or self.experiment_id,
            "experiment_dir": str(self.experiment_dir),
            "before": {
                "dir": str(self.before_dir),
                "run_artifacts": str(self.before_artifacts),
                "analysis": str(self.before_analysis),
            },
            "apply": {
                "dir": str(self.apply_dir),
                "plan": str(self.plan_json),
                "actions": str(self.actions_dir),
                "patch_file": str(self.patch_file),
                "patch_manifest": str(self.patch_manifest_json),
                "plan_handle": str(self.plan_handle_json),
                "backups": str(self.backup_dir),
            },
            "verify": {
                "dir": str(self.verify_dir),
                "correctness": str(self.correctness_json),
            },
            "measure": {
                "dir": str(self.measure_dir),
                "measure": str(self.measure_json),
                "command": str(self.command_json),
                "stdout": str(self.stdout_log),
                "stderr": str(self.stderr_log),
            },
            "after": {
                "dir": str(self.after_dir),
                "run_artifacts": str(self.after_artifacts),
                "analysis": str(self.after_analysis),
            },
            "result": str(self.result_json),
            "state_before": str(self.state_before_json),
            "state_after": str(self.state_after_json),
            "timeline": str(self.timeline_json),
        }

    def write_run_artifacts_manifest(self, target_dir: Path, source_run_dir: Path, *, mode: str = "reference") -> Path:
        return self.session.write_run_artifacts_manifest(target_dir, source_run_dir, mode=mode)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
