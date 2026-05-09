"""JSON recorders for model-level optimization experiments."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from model_level_pipeline.infrastructure.workspace import ExperimentPaths, SessionPaths
from model_level_pipeline.reports.optimization_points import (
    write_experiment_optimization_point,
    write_optimization_points_report,
)


PATCH_MANIFEST_SCHEMA_VERSION = 1
RECORDED_AUTOMATION_PHASE = "05_record_and_finish"


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return to_jsonable(value.to_dict())
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(to_jsonable(item) for item in value)
    return str(value)


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output.with_suffix(output.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(output)


def _state_summary(state: Any) -> dict[str, Any]:
    return {
        "state_id": getattr(state, "state_id", None),
        "model_id": getattr(state, "model_id", None),
        "baseline_experiment_id": getattr(state, "baseline_experiment_id", None),
        "current_experiment_id": getattr(state, "current_experiment_id", None),
        "applied_candidates": list(getattr(state, "applied_candidates", [])),
        "reverted_candidates": dict(getattr(state, "reverted_candidates", {})),
        "moved_on_candidates": dict(getattr(state, "moved_on_candidates", {})),
        "facts": sorted(getattr(state, "facts", [])),
        "no_gain_rounds": getattr(state, "no_gain_rounds", None),
        "status": getattr(state, "status", None),
    }


PATCH_POINT_STATUSES = {"planned", "applied", "kept", "reverted", "blocked", "not_implemented"}


class JsonExperimentRecorder:
    """Persist each pipeline record callback as JSON artifacts."""

    def __init__(self, workspace: str | Path, *, session_paths: SessionPaths | None = None):
        self.workspace = Path(workspace)
        self.session_paths = session_paths

    def __call__(self, experiment: Any, state: Any) -> None:
        if self.session_paths is not None:
            self._record_session_layout(experiment, state)
            return
        self._record_workspace_layout(experiment, state)

    def _record_workspace_layout(self, experiment: Any, state: Any) -> None:
        exp_dir = self.workspace / "experiments" / experiment.id
        exp_dir.mkdir(parents=True, exist_ok=True)
        self._annotate_recording_phase(experiment)

        write_json(exp_dir / "experiment.json", experiment)
        write_json(exp_dir / "plan.json", getattr(experiment, "plan", None))
        write_json(self.workspace / "latest_plan.json", getattr(experiment, "plan", None))
        if getattr(experiment, "result", None) is not None:
            write_json(exp_dir / "result.json", experiment.result)
        write_json(exp_dir / "state.json", _state_summary(state))
        write_json(self.workspace / "state.json", _state_summary(state))
        write_json(
            self.workspace / "latest_experiment.json",
            {
                "experiment_id": getattr(experiment, "id", None),
                "status": getattr(experiment, "status", None),
                "plan_id": getattr(getattr(experiment, "plan", None), "id", None),
                "candidate_ids": list(getattr(getattr(experiment, "result", None), "candidate_ids", ())),
                "experiment_kind": _experiment_kind(experiment),
                "variant_ids": _variant_ids(experiment),
                "automation_phase": _automation_phase(experiment),
                "recorded_phase": RECORDED_AUTOMATION_PHASE,
                "result": getattr(experiment, "result", None),
            },
        )
        if not _is_baseline_experiment(experiment):
            write_experiment_optimization_point(
                experiment,
                state,
                experiment_dir=exp_dir,
                session_dir=self.workspace,
            )
            write_optimization_points_report(self.workspace)
            self._write_workspace_patch_points_report()

    def _record_session_layout(self, experiment: Any, state: Any) -> None:
        self.session_paths.create()
        if _is_baseline_experiment(experiment):
            self._record_session_baseline(experiment, state)
            return

        exp_paths = self._experiment_paths(experiment)
        exp_paths.create()
        self._annotate_recording_phase(experiment)
        if getattr(experiment, "result", None) is not None:
            self._archive_patch_snapshots(experiment, exp_paths)
            self._record_correctness_summary(experiment, exp_paths)
            self._record_measure_summary(experiment, exp_paths)
            self._record_analysis_sources(experiment, exp_paths)
        write_json(exp_paths.experiment_dir / "experiment.json", experiment)
        write_json(exp_paths.plan_json, getattr(experiment, "plan", None))
        write_json(self.session_paths.latest_plan_json, getattr(experiment, "plan", None))
        if getattr(experiment, "result", None) is not None:
            write_json(exp_paths.result_json, experiment.result)
            write_experiment_optimization_point(
                experiment,
                state,
                experiment_dir=exp_paths.experiment_dir,
                session_dir=self.session_paths.session_dir,
            )
        write_json(exp_paths.state_after_json, _state_summary(state))
        self._write_current_state(state)
        write_json(self.session_paths.latest_experiment_json, self._latest_pointer(experiment, exp_paths))
        self._update_session_timeline(experiment, state, exp_paths)
        write_optimization_points_report(self.session_paths.session_dir)
        self._write_patch_points_report()

    def _record_session_baseline(self, experiment: Any, state: Any) -> None:
        self.session_paths.baseline_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.session_paths.baseline_dir / "experiment.json", experiment)
        write_json(self.session_paths.baseline_dir / "state.json", _state_summary(state))
        write_json(self.session_paths.latest_plan_json, getattr(experiment, "plan", None))
        self._write_current_state(state)
        self._update_session_baseline(experiment, state)

    def _experiment_paths(self, experiment: Any) -> ExperimentPaths:
        candidate_ids = _candidate_ids(experiment)
        candidate_id = candidate_ids[0] if candidate_ids else "unknown"
        return self.session_paths.experiment(
            experiment_id=getattr(experiment, "id", "unknown"),
            candidate_id=candidate_id,
            directory_name=f"{getattr(experiment, 'id', 'unknown')}_{_slug(candidate_id)}",
        )

    def _annotate_recording_phase(self, experiment: Any) -> None:
        result = getattr(experiment, "result", None)
        artifacts = getattr(result, "artifacts", None)
        if not isinstance(artifacts, dict):
            return
        artifacts.setdefault("automation_phase", _automation_phase(experiment))
        artifacts.setdefault("recorded_phase", RECORDED_AUTOMATION_PHASE)

    def _latest_pointer(self, experiment: Any, exp_paths: ExperimentPaths) -> dict[str, Any]:
        result = getattr(experiment, "result", None)
        session_dir = self.session_paths.session_dir
        return {
            "schema_version": 1,
            "experiment_id": getattr(experiment, "id", None),
            "status": getattr(experiment, "status", None),
            "plan_id": getattr(getattr(experiment, "plan", None), "id", None),
            "candidate_ids": _candidate_ids(experiment),
            "experiment_kind": _experiment_kind(experiment),
            "variant_ids": _variant_ids(experiment),
            "verdict": getattr(result, "verdict", None),
            "automation_phase": _automation_phase(experiment),
            "recorded_phase": RECORDED_AUTOMATION_PHASE,
            "experiment_dir": _relative_to(exp_paths.experiment_dir, session_dir),
            "experiment_dir_abs": str(exp_paths.experiment_dir),
            "result_json": _relative_to(exp_paths.result_json, session_dir),
            "result_json_abs": str(exp_paths.result_json),
            "state_after_json": _relative_to(exp_paths.state_after_json, session_dir),
            "state_after_json_abs": str(exp_paths.state_after_json),
        }

    def _archive_patch_snapshots(self, experiment: Any, exp_paths: ExperimentPaths) -> None:
        result = getattr(experiment, "result", None)
        if result is None:
            return
        artifacts = getattr(result, "artifacts", None)
        if not isinstance(artifacts, dict):
            return
        for index, handle in enumerate(_iter_action_handles_from_artifacts(artifacts)):
            self._archive_single_action_patch(handle, exp_paths, experiment, action_index=index)

    def _archive_single_action_patch(self, handle: Any, exp_paths: ExperimentPaths, experiment: Any, *, action_index: int) -> None:
        if isinstance(handle, dict):
            handle_artifacts = handle.get("artifacts", {})
            candidate_id = handle.get("candidate_id", "unknown")
            action_id = handle.get("action_id", "unknown")
            status = handle.get("status", "unknown")
            final_status = handle.get("final_status")
        else:
            handle_artifacts = getattr(handle, "artifacts", {})
            candidate_id = getattr(handle, "candidate_id", "unknown")
            action_id = getattr(handle, "action_id", "unknown")
            status = getattr(handle, "status", "unknown")
            final_status = getattr(handle, "final_status", None)

        if not isinstance(handle_artifacts, dict):
            return

        patch_file_path = handle_artifacts.get("patch_file")
        source_patch = handle_artifacts.get("source_patch", patch_file_path)
        patch_sha256 = handle_artifacts.get("patch_sha256", "")
        modified_files = handle_artifacts.get("modified_files", "")
        backup_dir = handle_artifacts.get("backup_dir", "")
        apply_command = handle_artifacts.get("apply_command", "")
        check_command = handle_artifacts.get("check_command", "")
        patch_locations = _patch_location_evidence(handle_artifacts)

        candidate_slug = _slug(candidate_id)
        snapshot_dir = exp_paths.action_snapshot_dir(candidate_slug)
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        snapshot_patch = snapshot_dir / "patch.patch"
        manifest_path = snapshot_dir / "patch_manifest.json"
        recorded_patch_rel = _relative_to(snapshot_patch, exp_paths.experiment_dir)
        manifest_rel = _relative_to(manifest_path, exp_paths.experiment_dir)
        recorded_patch_sha256 = ""
        snapshot_status = "skipped_non_patch_action"
        snapshot_error = ""
        copy_source = Path(str(patch_file_path)) if patch_file_path else None
        if copy_source is not None and copy_source.exists():
            shutil.copy2(copy_source, snapshot_patch)
            recorded_patch_sha256 = _sha256(snapshot_patch)
            snapshot_status = "archived"
        elif status == "applied":
            snapshot_status = "missing_patch_artifact"
            snapshot_error = "applied action handle did not include an existing patch_file"
        elif source_patch and Path(str(source_patch)).exists():
            copy_source = Path(str(source_patch))
            shutil.copy2(copy_source, snapshot_patch)
            recorded_patch_sha256 = _sha256(snapshot_patch)
            snapshot_status = "archived_from_source"

        manifest = {
            "schema_version": PATCH_MANIFEST_SCHEMA_VERSION,
            "experiment_id": getattr(experiment, "id", None),
            "action_index": action_index,
            "action_id": action_id,
            "candidate_id": candidate_id,
            "source_patch": str(source_patch) if source_patch else None,
            "recorded_patch": recorded_patch_rel if snapshot_patch.exists() else None,
            "recorded_patch_abs": str(snapshot_patch) if snapshot_patch.exists() else None,
            "patch_sha256": patch_sha256,
            "recorded_patch_sha256": recorded_patch_sha256 or None,
            "modified_files": modified_files.splitlines() if isinstance(modified_files, str) else list(modified_files),
            "backup_dir": backup_dir,
            "apply_command": apply_command,
            "check_command": check_command,
            "status": status,
            "final_status": str(final_status) if final_status is not None else None,
            "snapshot_status": snapshot_status,
        }
        if patch_locations:
            manifest["patch_locations"] = patch_locations
        if snapshot_error:
            manifest["snapshot_error"] = snapshot_error
        write_json(manifest_path, manifest)
        self._update_handle_snapshot_artifacts(
            handle,
            recorded_patch=recorded_patch_rel if snapshot_patch.exists() else None,
            recorded_patch_abs=str(snapshot_patch) if snapshot_patch.exists() else None,
            patch_manifest=manifest_rel,
            patch_manifest_abs=str(manifest_path),
            snapshot_status=snapshot_status,
            snapshot_error=snapshot_error or None,
        )

    def _write_current_state(self, state: Any) -> None:
        write_json(self.session_paths.current_state_json, _state_summary(state))

    def _record_correctness_summary(self, experiment: Any, exp_paths: ExperimentPaths) -> None:
        result = getattr(experiment, "result", None)
        if result is None:
            return
        payload = {
            "schema_version": 1,
            "experiment_id": getattr(result, "experiment_id", getattr(experiment, "id", None)),
            "candidate_ids": list(getattr(result, "candidate_ids", ())),
            "experiment_kind": _experiment_kind(experiment),
            "variant_ids": _variant_ids(experiment),
            "automation_phase": _automation_phase(experiment),
            "recorded_phase": RECORDED_AUTOMATION_PHASE,
            "correctness_pass": getattr(result, "correctness_pass", None),
            "metrics": getattr(result, "correctness_metrics", {}),
            "failure_stage": getattr(result, "failure_stage", None),
            "failure_scope": getattr(result, "failure_scope", None),
            "retryable": getattr(result, "retryable", False),
            "verdict": getattr(result, "verdict", None),
            "verdict_reason": getattr(result, "verdict_reason", None),
        }
        write_json(exp_paths.correctness_json, payload)

    def _record_measure_summary(self, experiment: Any, exp_paths: ExperimentPaths) -> None:
        result = getattr(experiment, "result", None)
        if result is None:
            return
        payload = {
            "schema_version": 1,
            "experiment_id": getattr(result, "experiment_id", getattr(experiment, "id", None)),
            "candidate_ids": list(getattr(result, "candidate_ids", ())),
            "experiment_kind": _experiment_kind(experiment),
            "variant_ids": _variant_ids(experiment),
            "automation_phase": _automation_phase(experiment),
            "recorded_phase": RECORDED_AUTOMATION_PHASE,
            "measure_status": _measure_status(result),
            "measure_error": getattr(result, "measure_error", None),
            "analysis_after_error": getattr(result, "analysis_after_error", None),
            "after_metrics_valid": getattr(result, "after_metrics_valid", None),
            "after_metrics_source": getattr(result, "after_metrics_source", None),
            "before_metrics": getattr(result, "before_metrics", {}),
            "after_metrics": getattr(result, "after_metrics", {}),
            "failure_stage": getattr(result, "failure_stage", None),
            "failure_scope": getattr(result, "failure_scope", None),
            "retryable": getattr(result, "retryable", False),
            "verdict": getattr(result, "verdict", None),
            "verdict_reason": getattr(result, "verdict_reason", None),
        }
        write_json(exp_paths.measure_json, payload)

    def _record_analysis_sources(self, experiment: Any, exp_paths: ExperimentPaths) -> None:
        result = getattr(experiment, "result", None)
        artifacts = getattr(result, "artifacts", None)
        if result is None or not isinstance(artifacts, dict):
            return
        self._record_single_analysis_source(
            source=artifacts.get("before_analysis_source"),
            exp_paths=exp_paths,
            stage="before",
            analysis_status="succeeded",
            analysis_error=None,
        )
        if artifacts.get("before_analysis_source") is not None:
            artifacts.setdefault("analysis_sources", {})["before"] = _analysis_source_pointers(exp_paths, "before")
        after_error = getattr(result, "analysis_after_error", None)
        after_source = artifacts.get("after_analysis_source")
        if after_source is None and after_error:
            after_source = artifacts.get("after_run_artifacts_source")
        if after_source is not None:
            self._record_single_analysis_source(
                source=after_source,
                exp_paths=exp_paths,
                stage="after",
                analysis_status="failed" if after_error else "succeeded",
                analysis_error=after_error,
            )
            artifacts.setdefault("analysis_sources", {})["after"] = _analysis_source_pointers(exp_paths, "after")

    def _record_single_analysis_source(
        self,
        *,
        source: Any,
        exp_paths: ExperimentPaths,
        stage: str,
        analysis_status: str,
        analysis_error: str | None,
    ) -> None:
        if source is None:
            return
        source_data = source.to_dict() if hasattr(source, "to_dict") and callable(source.to_dict) else source
        if not isinstance(source_data, dict):
            return

        source_dir = exp_paths.before_dir if stage == "before" else exp_paths.after_dir
        artifacts_dir = exp_paths.before_artifacts if stage == "before" else exp_paths.after_artifacts
        analysis_source_path = source_dir / "analysis_source.json"
        manifest_path = artifacts_dir / "manifest.json"

        source_payload = {
            "schema_version": 1,
            "stage": stage,
            "analysis_status": analysis_status,
            **_analysis_source_fields(source_data),
        }
        if analysis_error:
            source_payload["analysis_after_error"] = analysis_error
        write_json(analysis_source_path, source_payload)

        manifest = {
            "schema_version": 1,
            "stage": stage,
            "mode": "reference",
            **_run_artifact_manifest_fields(source_data),
        }
        write_json(manifest_path, manifest)

    def _update_handle_snapshot_artifacts(
        self,
        handle: Any,
        *,
        recorded_patch: str | None,
        recorded_patch_abs: str | None,
        patch_manifest: str,
        patch_manifest_abs: str,
        snapshot_status: str,
        snapshot_error: str | None,
    ) -> None:
        if isinstance(handle, dict):
            artifacts = handle.setdefault("artifacts", {})
        else:
            artifacts = getattr(handle, "artifacts", None)
        if not isinstance(artifacts, dict):
            return
        if recorded_patch is not None:
            artifacts["recorded_patch"] = recorded_patch
            artifacts["recorded_patch_abs"] = recorded_patch_abs
        artifacts["patch_manifest"] = patch_manifest
        artifacts["patch_manifest_abs"] = patch_manifest_abs
        artifacts["patch_snapshot_status"] = snapshot_status
        if snapshot_error is not None:
            artifacts["patch_snapshot_error"] = snapshot_error

    def _update_session_baseline(self, experiment: Any, state: Any) -> None:
        timeline = self._load_timeline()
        timeline["baseline"] = {
            "experiment_id": getattr(experiment, "id", None),
            "experiment_json": _relative_to(self.session_paths.baseline_dir / "experiment.json", self.session_paths.session_dir),
            "state_json": _relative_to(self.session_paths.baseline_dir / "state.json", self.session_paths.session_dir),
            "state_id": getattr(state, "state_id", None),
        }
        self._write_timeline_and_summary(timeline)

    def _update_session_timeline(self, experiment: Any, state: Any, exp_paths: ExperimentPaths) -> None:
        result = getattr(experiment, "result", None)
        if result is None:
            return
        timeline = self._load_timeline()
        entry = _timeline_entry(experiment, state, exp_paths, self.session_paths.session_dir)
        entries = list(timeline.get("experiments", []))
        for index, existing in enumerate(entries):
            if existing.get("experiment_id") == entry["experiment_id"]:
                entries[index] = entry
                break
        else:
            entries.append(entry)
        timeline["experiments"] = entries
        self._write_timeline_and_summary(timeline)

    def _load_timeline(self) -> dict[str, Any]:
        if self.session_paths.timeline_json.exists():
            try:
                loaded = json.loads(self.session_paths.timeline_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    loaded.setdefault("experiments", [])
                    return loaded
            except json.JSONDecodeError:
                pass
        return {
            "schema_version": 1,
            "session": {
                "model_slug": self.session_paths.model_slug,
                "scenario_slug": self.session_paths.scenario_slug,
                "session_id": self.session_paths.session_id,
                "session_dir_abs": str(self.session_paths.session_dir),
            },
            "experiments": [],
        }

    def _write_timeline_and_summary(self, timeline: dict[str, Any]) -> None:
        write_json(self.session_paths.timeline_json, timeline)
        self.session_paths.summary_md.parent.mkdir(parents=True, exist_ok=True)
        self.session_paths.summary_md.write_text(_summary_markdown(timeline), encoding="utf-8")

    def _write_workspace_patch_points_report(self) -> None:
        experiments = []
        for path in sorted((self.workspace / "experiments").glob("*/experiment.json")):
            data = _load_json_file(path)
            if data:
                data["_recording_path"] = str(path)
                experiments.append(data)
        _write_patch_points_markdown(
            self.workspace / "reports" / "patch_points.md",
            experiments,
            session_dir=self.workspace,
        )

    def _write_patch_points_report(self) -> None:
        experiments = []
        for path in sorted(self.session_paths.experiments_dir.glob("*/experiment.json")):
            data = _load_json_file(path)
            if data:
                data["_recording_path"] = str(path)
                experiments.append(data)
        _write_patch_points_markdown(
            self.session_paths.patch_points_md,
            experiments,
            session_dir=self.session_paths.session_dir,
        )


def _is_baseline_experiment(experiment: Any) -> bool:
    plan = getattr(experiment, "plan", None)
    return getattr(plan, "id", None) == "baseline"


def _candidate_ids(experiment: Any) -> list[str]:
    result = getattr(experiment, "result", None)
    if result is not None:
        return list(getattr(result, "candidate_ids", ()))
    plan = getattr(experiment, "plan", None)
    return [getattr(candidate, "id", "unknown") for candidate in getattr(plan, "candidates", ())]


def _variant_ids(experiment: Any) -> list[str]:
    result = getattr(experiment, "result", None)
    artifacts = getattr(result, "artifacts", None)
    if isinstance(artifacts, dict):
        variant_ids = artifacts.get("variant_ids")
        if isinstance(variant_ids, (list, tuple)):
            return [str(item) for item in variant_ids]
        variants = artifacts.get("variants")
        if isinstance(variants, (list, tuple)):
            return [str(item.get("id")) for item in variants if isinstance(item, dict) and item.get("id")]
    plan = getattr(experiment, "plan", None)
    variants = getattr(plan, "variants", ()) if plan is not None else ()
    return [str(getattr(variant, "id")) for variant in variants if getattr(variant, "id", None)]


def _experiment_kind(experiment: Any) -> str:
    result = getattr(experiment, "result", None)
    artifacts = getattr(result, "artifacts", None)
    if isinstance(artifacts, dict) and artifacts.get("experiment_kind"):
        return str(artifacts["experiment_kind"])
    plan = getattr(experiment, "plan", None)
    if plan is not None and getattr(plan, "experiment_kind", None):
        return str(getattr(plan, "experiment_kind"))
    if len(_candidate_ids(experiment)) > 1:
        return "combination"
    if _variant_ids(experiment):
        return "variant"
    return "candidate"


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _automation_phase(experiment: Any) -> str:
    result = getattr(experiment, "result", None)
    if result is None:
        return "02_classify_and_plan"
    failure_stage = getattr(result, "failure_stage", None)
    if failure_stage == "apply":
        return "03_apply_model_level_passes"
    if failure_stage in {"verify", "measure", "analysis_after", "revert"}:
        return "03_apply_model_level_passes"
    artifacts = getattr(result, "artifacts", {})
    if isinstance(artifacts, dict) and artifacts.get("operator_drilldown"):
        return "04_operator_drilldown_loop"
    return RECORDED_AUTOMATION_PHASE


def _measure_status(result: Any) -> str:
    failure_stage = getattr(result, "failure_stage", None)
    if failure_stage == "apply":
        return "skipped_apply_failed"
    if failure_stage == "verify":
        return "skipped_correctness_failed"
    if failure_stage == "measure":
        return "failed"
    if failure_stage == "analysis_after":
        return "analysis_after_failed"
    if getattr(result, "measure_error", None):
        return "failed"
    if getattr(result, "analysis_after_error", None):
        return "analysis_after_failed"
    if not getattr(result, "correctness_pass", False):
        return "skipped_correctness_failed"
    return "succeeded"


def _analysis_source_fields(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_stage": source.get("stage"),
        "run_dir": source.get("run_dir"),
        "profile_report_path": source.get("profile_report_path"),
        "optimization_result_path": source.get("optimization_result_path"),
        "experiments_dir": source.get("experiments_dir"),
    }


def _run_artifact_manifest_fields(source: dict[str, Any]) -> dict[str, Any]:
    run_dir = source.get("run_dir")
    return {
        "run_dir": run_dir,
        "optimization_result_path": source.get("optimization_result_path") or (str(Path(str(run_dir)) / "optimization_result.json") if run_dir else None),
        "optimization_summary_path": str(Path(str(run_dir)) / "optimization_experiments_summary.json") if run_dir else None,
        "experiments_dir": source.get("experiments_dir") or (str(Path(str(run_dir)) / "experiments") if run_dir else None),
        "profile_report_path": source.get("profile_report_path"),
    }


def _analysis_source_pointers(exp_paths: ExperimentPaths, stage: str) -> dict[str, str]:
    source_dir = exp_paths.before_dir if stage == "before" else exp_paths.after_dir
    artifacts_dir = exp_paths.before_artifacts if stage == "before" else exp_paths.after_artifacts
    analysis_source = source_dir / "analysis_source.json"
    manifest = artifacts_dir / "manifest.json"
    return {
        "analysis_source": _relative_to(analysis_source, exp_paths.experiment_dir),
        "analysis_source_abs": str(analysis_source),
        "run_artifacts_manifest": _relative_to(manifest, exp_paths.experiment_dir),
        "run_artifacts_manifest_abs": str(manifest),
    }


def _patch_location_evidence(artifacts: dict[str, Any]) -> list[str]:
    raw_locations = artifacts.get("patch_locations") or artifacts.get("patch_location")
    locations: list[str] = []
    if isinstance(raw_locations, str):
        locations.extend(item for item in raw_locations.splitlines() if item)
    elif isinstance(raw_locations, dict):
        locations.extend(_format_patch_location(item) for item in (raw_locations,))
    elif isinstance(raw_locations, (list, tuple)):
        for item in raw_locations:
            if isinstance(item, dict):
                locations.append(_format_patch_location(item))
            elif item:
                locations.append(str(item))

    for prefix in ("target", "source"):
        file_value = artifacts.get(f"{prefix}_file")
        if not file_value:
            continue
        module = artifacts.get(f"{prefix}_module")
        function = artifacts.get(f"{prefix}_function")
        line = artifacts.get(f"{prefix}_line")
        locations.append(_format_patch_location({"file": file_value, "module": module, "function": function, "line": line}))

    return [item for item in dict.fromkeys(_compact(item) for item in locations) if item]


def _format_patch_location(location: dict[str, Any]) -> str:
    file_value = location.get("file") or location.get("path") or location.get("module") or "repo_dir/patch_repo"
    parts = [str(file_value)]
    function = location.get("function") or location.get("symbol")
    if function:
        parts.append(f"::{function}")
    line = location.get("line")
    if line:
        parts.append(f":{line}")
    reason = location.get("reason") or location.get("hint")
    if reason:
        parts.append(f" ({reason})")
    return "".join(parts)


def _timeline_entry(experiment: Any, state: Any, exp_paths: ExperimentPaths, session_dir: Path) -> dict[str, Any]:
    result = getattr(experiment, "result", None)
    plan = getattr(experiment, "plan", None)
    before_metrics = getattr(result, "before_metrics", {}) if result is not None else {}
    after_metrics = getattr(result, "after_metrics", {}) if result is not None else {}
    primary_metric = _result_primary_metric(result) or _primary_metric_name(before_metrics, after_metrics)
    before_value = _metric_value(before_metrics.get(primary_metric)) if primary_metric else None
    after_value = _metric_value(after_metrics.get(primary_metric)) if primary_metric else None
    improvement = result.primary_improvement(primary_metric) if result is not None and primary_metric else None
    patch_status = _patch_snapshot_summary(result)
    return {
        "experiment_id": getattr(experiment, "id", None),
        "candidate_ids": list(getattr(result, "candidate_ids", ()) if result is not None else _candidate_ids(experiment)),
        "experiment_kind": _experiment_kind(experiment),
        "variant_ids": _variant_ids(experiment),
        "action_ids": _action_ids_from_result(result),
        "experiment_status": getattr(getattr(experiment, "status", None), "value", getattr(experiment, "status", None)),
        "plan_id": getattr(plan, "id", None),
        "automation_phase": _automation_phase(experiment),
        "recorded_phase": RECORDED_AUTOMATION_PHASE,
        "verdict": getattr(getattr(result, "verdict", None), "value", getattr(result, "verdict", None)),
        "verdict_reason": getattr(result, "verdict_reason", None),
        "correctness_pass": getattr(result, "correctness_pass", None),
        "measure_status": _measure_status(result) if result is not None else None,
        "failure_stage": getattr(result, "failure_stage", None),
        "failure_scope": getattr(result, "failure_scope", None),
        "retryable": getattr(result, "retryable", False),
        "after_metrics_valid": getattr(result, "after_metrics_valid", None),
        "primary_metric": primary_metric,
        "before_primary_value": before_value,
        "after_primary_value": after_value,
        "primary_improvement": improvement,
        "patch_snapshot_status": patch_status["patch_snapshot_status"],
        "final_status": patch_status["final_status"],
        "experiment_dir": _relative_to(exp_paths.experiment_dir, session_dir),
        "result_json": _relative_to(exp_paths.result_json, session_dir),
        "state_after_json": _relative_to(exp_paths.state_after_json, session_dir),
        "correctness_json": _relative_to(exp_paths.correctness_json, session_dir),
        "measure_json": _relative_to(exp_paths.measure_json, session_dir),
    }


def _primary_metric_name(before_metrics: dict[str, Any], after_metrics: dict[str, Any]) -> str | None:
    for preferred in ("latency_s", "tpot_ms", "ttft_ms", "latency_ms"):
        if preferred in before_metrics or preferred in after_metrics:
            return preferred
    names = sorted(set(before_metrics) | set(after_metrics))
    return names[0] if names else None


def _result_primary_metric(result: Any) -> str | None:
    if result is None:
        return None
    artifacts = getattr(result, "artifacts", {})
    if not isinstance(artifacts, dict):
        return None
    primary = artifacts.get("primary_metric")
    return str(primary) if primary else None


def _metric_value(metric: Any) -> Any:
    if metric is None:
        return None
    if isinstance(metric, dict):
        return metric.get("value")
    return getattr(metric, "value", None)


def _action_ids_from_result(result: Any) -> list[str]:
    if result is None:
        return []
    artifacts = getattr(result, "artifacts", {})
    if not isinstance(artifacts, dict):
        return []
    action_ids: list[str] = []
    for handle in _iter_action_handles_from_artifacts(artifacts):
        action_id = handle.get("action_id") if isinstance(handle, dict) else getattr(handle, "action_id", None)
        if action_id is not None:
            action_ids.append(action_id)
    return action_ids


def _patch_snapshot_summary(result: Any) -> dict[str, Any]:
    summary = {"patch_snapshot_status": None, "final_status": None}
    if result is None:
        return summary
    artifacts = getattr(result, "artifacts", {})
    if not isinstance(artifacts, dict):
        return summary
    statuses: list[str] = []
    final_statuses: list[str] = []
    for handle in _iter_action_handles_from_artifacts(artifacts):
        if isinstance(handle, dict):
            handle_artifacts = handle.get("artifacts", {})
            final_status = handle.get("final_status")
        else:
            handle_artifacts = getattr(handle, "artifacts", {})
            final_status = getattr(handle, "final_status", None)
        if isinstance(handle_artifacts, dict) and handle_artifacts.get("patch_snapshot_status"):
            statuses.append(handle_artifacts["patch_snapshot_status"])
        if final_status:
            final_statuses.append(str(final_status))
    if statuses:
        summary["patch_snapshot_status"] = ",".join(statuses)
    if final_statuses:
        summary["final_status"] = ",".join(final_statuses)
    return summary


def _iter_action_handles_from_artifacts(artifacts: dict[str, Any]) -> tuple[Any, ...]:
    plan_handle = artifacts.get("plan_handle")
    if plan_handle is not None:
        if isinstance(plan_handle, dict):
            handles = plan_handle.get("handles", ())
        else:
            handles = getattr(plan_handle, "handles", ())
        return tuple(handle for handle in handles or () if handle is not None)

    action_handle = artifacts.get("action_handle")
    if action_handle is not None:
        return (action_handle,)

    apply_handle = artifacts.get("apply_handle")
    if apply_handle is None:
        return ()
    if isinstance(apply_handle, dict) and "handles" in apply_handle:
        handles = apply_handle.get("handles", ())
        return tuple(handle for handle in handles or () if handle is not None)
    return (apply_handle,)


def _load_json_file(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_patch_points_markdown(path: Path, experiments: list[Any] | tuple[Any, ...], *, session_dir: Path) -> None:
    entries = _patch_point_entries(experiments, session_dir=session_dir)
    lines = [
        "# Patch Points",
        "",
        "This file records every planned, applied, reverted, blocked, or not implemented model-level patch candidate for the current optimization session.",
        "",
    ]
    if not entries:
        lines.extend(["No patch candidates have been recorded yet.", ""])
    for entry in entries:
        lines.extend(_format_patch_point_entry(entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _patch_point_entries(experiments: list[Any] | tuple[Any, ...], *, session_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for experiment in experiments:
        exp = _as_dict(experiment)
        plan = _as_dict(exp.get("plan"))
        if plan.get("id") == "baseline":
            continue
        result = _as_dict(exp.get("result"))
        candidates = [_as_dict(item) for item in plan.get("candidates") or [] if _as_dict(item)]
        result_candidate_ids = result.get("candidate_ids") if result else None
        if not candidates and isinstance(result_candidate_ids, list):
            candidates = [{"id": str(candidate_id), "name": str(candidate_id)} for candidate_id in result_candidate_ids]
        handles_by_candidate = _handles_by_candidate(result)
        for candidate in candidates:
            candidate_id = str(candidate.get("id") or candidate.get("candidate_id") or "unknown")
            handle = handles_by_candidate.get(candidate_id)
            entries.append(_patch_point_entry(exp, plan, result, candidate, handle, session_dir=session_dir))
    return entries


def _format_patch_point_entry(entry: dict[str, Any]) -> list[str]:
    return [
        f"## {entry['candidate_id']} - {entry['optimization_target']}",
        "",
        f"- Status: {entry['status']}",
        f"- Experiment kind: {entry['experiment_kind']}",
        f"- Variant evidence: {entry['variant_evidence']}",
        f"- Automation phase: {entry['automation_phase']}",
        f"- Evidence source: {entry['evidence_source']}",
        f"- Hotspot: {entry['hotspot']}",
        f"- Suggested patch location: {entry['suggested_patch_location']}",
        f"- Forbidden locations: {entry['forbidden_locations']}",
        f"- Root cause attribution: {entry['root_cause_attribution']}",
        f"- Patch idea: {entry['patch_idea']}",
        f"- Expected gain: {entry['expected_gain']}",
        f"- Risk: {entry['risk']}",
        f"- Verification command: {entry['verification_command']}",
        f"- Related artifacts: {entry['related_artifacts']}",
        f"- Final conclusion: {entry['final_conclusion']}",
        "",
    ]


def _patch_point_entry(
    experiment: dict[str, Any],
    plan: dict[str, Any],
    result: dict[str, Any],
    candidate: dict[str, Any],
    handle: dict[str, Any] | None,
    *,
    session_dir: Path,
) -> dict[str, Any]:
    candidate_id = str(candidate.get("id") or candidate.get("candidate_id") or "unknown")
    status = _patch_point_status(result, handle)
    if status not in PATCH_POINT_STATUSES:
        status = "blocked"
    return {
        "candidate_id": candidate_id,
        "optimization_target": _candidate_target(candidate),
        "status": status,
        "experiment_kind": _patch_point_experiment_kind(experiment, result),
        "variant_evidence": _patch_point_variant_evidence(experiment, result, candidate_id),
        "automation_phase": _patch_point_phase(result),
        "evidence_source": _patch_point_evidence_source(experiment, result, session_dir=session_dir),
        "hotspot": _patch_point_hotspot(plan, candidate),
        "suggested_patch_location": _suggested_patch_location(handle),
        "forbidden_locations": "run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts",
        "root_cause_attribution": _compact(candidate.get("rationale") or plan.get("reason") or "See candidate evidence and plan reason."),
        "patch_idea": _compact(candidate.get("suggested_action") or _handle_patch_description(handle) or "Apply one focused change through ActionDispatcher."),
        "expected_gain": _expected_gain(plan, candidate),
        "risk": _risk_summary(plan, candidate),
        "verification_command": _verification_command(result),
        "related_artifacts": _related_artifacts(experiment, session_dir=session_dir),
        "final_conclusion": _final_conclusion(status, result, handle),
    }


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if hasattr(value, "to_dict") and callable(value.to_dict):
        data = value.to_dict()
        return data if isinstance(data, dict) else {}
    return {}


def _handles_by_candidate(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    artifacts = _as_dict(result.get("artifacts")) if result else {}
    by_candidate: dict[str, dict[str, Any]] = {}
    for handle in _iter_action_handles_from_artifacts(artifacts):
        data = _as_dict(handle)
        candidate_id = data.get("candidate_id")
        if candidate_id:
            by_candidate[str(candidate_id)] = data
    return by_candidate


def _patch_point_status(result: dict[str, Any], handle: dict[str, Any] | None) -> str:
    if not result:
        return "planned"
    if result.get("revert_error") or (handle and handle.get("final_status") == "revert_failed"):
        return "blocked"
    if result.get("failure_stage") == "apply" and handle is None:
        error = str(result.get("error") or result.get("verdict_reason") or "").lower()
        return "not_implemented" if "not implemented" in error else "blocked"
    if handle:
        final_status = str(handle.get("final_status") or "")
        if final_status == "kept":
            return "kept"
        if final_status == "reverted":
            return "reverted"
        if final_status == "revert_failed":
            return "blocked"
        status = str(handle.get("status") or "")
        if status in {"planned", "applied"}:
            return status
    verdict = result.get("verdict")
    if verdict == "keep":
        return "kept"
    if verdict in {"move_on", "revert"}:
        return "reverted"
    return "blocked" if result.get("failure_stage") else "planned"


def _patch_point_phase(result: dict[str, Any]) -> str:
    if not result:
        return "02_classify_and_plan"
    failure_stage = result.get("failure_stage")
    if failure_stage in {"apply", "verify", "measure", "analysis_after", "revert"}:
        return "03_apply_model_level_passes"
    artifacts = _as_dict(result.get("artifacts"))
    if artifacts.get("operator_drilldown"):
        return "04_operator_drilldown_loop"
    return RECORDED_AUTOMATION_PHASE


def _patch_point_experiment_kind(experiment: dict[str, Any], result: dict[str, Any]) -> str:
    artifacts = _as_dict(result.get("artifacts")) if result else {}
    if artifacts.get("experiment_kind"):
        return str(artifacts["experiment_kind"])
    plan = _as_dict(experiment.get("plan"))
    if plan.get("experiment_kind"):
        return str(plan["experiment_kind"])
    candidate_ids = result.get("candidate_ids") if result else None
    if isinstance(candidate_ids, list) and len(candidate_ids) > 1:
        return "combination"
    if plan.get("variants"):
        return "variant"
    return "candidate"


def _patch_point_variant_evidence(experiment: dict[str, Any], result: dict[str, Any], candidate_id: str) -> str:
    artifacts = _as_dict(result.get("artifacts")) if result else {}
    variants = artifacts.get("variants")
    if not isinstance(variants, list):
        plan = _as_dict(experiment.get("plan"))
        variants = plan.get("variants")
    if not isinstance(variants, list):
        return "none"
    matches = []
    for item in variants:
        variant = _as_dict(item)
        if not variant:
            continue
        if str(variant.get("candidate_id") or "") != candidate_id:
            continue
        matches.append(
            "{variant_id}(family={family}, rank={rank}, expected_gain={gain}, score={score})".format(
                variant_id=variant.get("id") or "unknown",
                family=variant.get("family") or "unknown",
                rank=variant.get("rank"),
                gain=variant.get("expected_gain"),
                score=variant.get("score"),
            )
        )
    if matches:
        return _compact("; ".join(matches))
    return _compact(", ".join(str(_as_dict(item).get("id") or item) for item in variants) or "none")


def _candidate_target(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("strategy_target")
        or candidate.get("target")
        or candidate.get("name")
        or candidate.get("id")
        or "unknown"
    )


def _patch_point_evidence_source(experiment: dict[str, Any], result: dict[str, Any], *, session_dir: Path) -> str:
    sources: list[str] = []
    artifacts = _as_dict(result.get("artifacts")) if result else {}
    for key in ("before_analysis_source", "after_analysis_source", "after_run_artifacts_source"):
        source = _as_dict(artifacts.get(key))
        for source_key in ("profile_report_path", "optimization_result_path", "experiments_dir", "run_dir"):
            if source.get(source_key):
                sources.append(str(source[source_key]))
    recording_path = experiment.get("_recording_path")
    if recording_path:
        sources.append(_relative_to(Path(str(recording_path)), session_dir))
    return _compact(", ".join(dict.fromkeys(sources)) or "plan/experiment evidence")


def _patch_point_hotspot(plan: dict[str, Any], candidate: dict[str, Any]) -> str:
    reason = str(plan.get("reason") or "")
    if reason:
        return _compact(reason)
    expected_gain = plan.get("expected_gain")
    target = _candidate_target(candidate)
    if expected_gain is not None:
        return f"{target}, expected_global_gain={expected_gain}"
    return f"{target}, timing unavailable in recorded plan"


def _suggested_patch_location(handle: dict[str, Any] | None) -> str:
    patch_plan = _as_dict(handle.get("patch_plan")) if handle else {}
    files = patch_plan.get("files") or []
    artifacts = _as_dict(handle.get("artifacts")) if handle else {}
    hints = _patch_location_evidence(artifacts)
    if not files and handle:
        modified_files = artifacts.get("modified_files")
        if isinstance(modified_files, str):
            files = [item for item in modified_files.splitlines() if item]
        elif isinstance(modified_files, list):
            files = modified_files
    if files:
        locations = [str(item) for item in files]
        if hints:
            locations.extend(hints)
        return ", ".join(dict.fromkeys(locations))
    if hints:
        return ", ".join(dict.fromkeys(hints))
    action_id = handle.get("action_id") if handle else None
    return f"repo_dir/patch_repo via {action_id or 'ActionDispatcher'} explicit patch"


def _handle_patch_description(handle: dict[str, Any] | None) -> str:
    if not handle:
        return ""
    patch_plan = _as_dict(handle.get("patch_plan"))
    return str(patch_plan.get("description") or handle.get("message") or "")


def _expected_gain(plan: dict[str, Any], candidate: dict[str, Any]) -> str:
    parts: list[str] = []
    if plan.get("expected_gain") is not None:
        parts.append(f"plan_expected_global_gain={plan['expected_gain']}")
    if candidate.get("expected_local_speedup") is not None:
        parts.append(f"candidate_expected_local_speedup={candidate['expected_local_speedup']}x")
    return ", ".join(parts) or "unknown"


def _risk_summary(plan: dict[str, Any], candidate: dict[str, Any]) -> str:
    parts: list[str] = []
    if plan.get("expected_risk") is not None:
        parts.append(f"plan_expected_risk={plan['expected_risk']}")
    if candidate.get("risk") is not None:
        parts.append(f"candidate_risk={candidate['risk']}")
    if candidate.get("cost") is not None:
        parts.append(f"candidate_cost={candidate['cost']}")
    return ", ".join(parts) or "correctness/performance/revert risk unknown"


def _verification_command(result: dict[str, Any]) -> str:
    artifacts = _as_dict(result.get("artifacts")) if result else {}
    command = artifacts.get("verification_command") or artifacts.get("verify_command")
    if isinstance(command, list):
        return " ".join(str(item) for item in command)
    if command:
        return str(command)
    return "python verify.py via model_level_pipeline.tools.verify command plan"


def _related_artifacts(experiment: dict[str, Any], *, session_dir: Path) -> str:
    recording_path = experiment.get("_recording_path")
    if not recording_path:
        return "experiment.json"
    exp_dir = Path(str(recording_path)).parent
    names = [
        "result.json",
        "state.json",
        "state_after.json",
        "plan.json",
        "verify/correctness.json",
        "measure/measure.json",
        "before/analysis_source.json",
        "after/analysis_source.json",
    ]
    paths = [_relative_to(exp_dir / name, session_dir) for name in names if (exp_dir / name).exists()]
    return ", ".join(paths) or _relative_to(Path(str(recording_path)), session_dir)


def _final_conclusion(status: str, result: dict[str, Any], handle: dict[str, Any] | None) -> str:
    reason = (
        result.get("verdict_reason")
        or result.get("error")
        or (handle or {}).get("message")
        or "pending execution"
    )
    return _compact(f"{status}, {reason}")


def _compact(value: Any, *, limit: int = 360) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _summary_markdown(timeline: dict[str, Any]) -> str:
    session = timeline.get("session", {})
    lines = [
        "# Model-Level Optimization Session Summary",
        "",
        "## Session",
        "",
        f"- model: {session.get('model_slug', '')}",
        f"- scenario: {session.get('scenario_slug', '')}",
        f"- session_id: {session.get('session_id', '')}",
        "",
        "## Experiments",
        "",
        "| experiment | phase | candidate | verdict | correctness | measure | primary metric | evidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in timeline.get("experiments", []):
        metric = _summary_metric(entry)
        lines.append(
            "| {experiment} | {phase} | {candidate} | {verdict} | {correctness} | {measure} | {metric} | {evidence} |".format(
                experiment=entry.get("experiment_id", ""),
                phase=entry.get("automation_phase") or "",
                candidate=_summary_candidate(entry),
                verdict=entry.get("verdict") or "",
                correctness="pass" if entry.get("correctness_pass") else "fail",
                measure=entry.get("measure_status") or "",
                metric=metric,
                evidence=entry.get("result_json") or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _summary_metric(entry: dict[str, Any]) -> str:
    name = entry.get("primary_metric")
    if not name:
        return ""
    before = entry.get("before_primary_value")
    after = entry.get("after_primary_value")
    if before is None or after is None:
        return str(name)
    return f"{name} {before} -> {after}"


def _summary_candidate(entry: dict[str, Any]) -> str:
    candidates = ",".join(entry.get("candidate_ids", []))
    kind = entry.get("experiment_kind")
    if not kind:
        return candidates
    return f"{kind}:{candidates}"


def build_json_record_fn(workspace: str | Path, *, session_paths: SessionPaths | None = None) -> JsonExperimentRecorder:
    return JsonExperimentRecorder(workspace, session_paths=session_paths)
