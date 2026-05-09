"""OptimizationPoint extraction from recorded experiment evidence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from model_level_pipeline.core.schema import Candidate, Direction, Metric, Result, Verdict
from model_level_pipeline.strategies import get_candidate


OPTIMIZATION_POINT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class OptimizationPoint:
    """Composable evidence record extracted from one recorded experiment."""

    point_id: str
    experiment_id: str
    candidate_id: str
    action_id: str
    family: str
    phase: str
    status: str
    verdict: str | None
    base_state_id: str | None
    repo_commit: str | None
    patch_file: str | None
    patch_sha256: str | None
    modified_files: tuple[str, ...]
    touched_targets: tuple[str, ...]
    scenario: dict[str, Any]
    correctness: dict[str, Any]
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    improvement: dict[str, Any]
    composition: dict[str, Any]
    replay: dict[str, Any]
    ineligible_reason: str | None = None
    schema_version: int = OPTIMIZATION_POINT_SCHEMA_VERSION

    @property
    def eligible(self) -> bool:
        return self.status == "eligible"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "point_id": self.point_id,
            "experiment_id": self.experiment_id,
            "candidate_id": self.candidate_id,
            "action_id": self.action_id,
            "family": self.family,
            "phase": self.phase,
            "status": self.status,
            "verdict": self.verdict,
            "base_state_id": self.base_state_id,
            "repo_commit": self.repo_commit,
            "patch_file": self.patch_file,
            "patch_sha256": self.patch_sha256,
            "modified_files": list(self.modified_files),
            "touched_targets": list(self.touched_targets),
            "scenario": self.scenario,
            "correctness": self.correctness,
            "before_metrics": self.before_metrics,
            "after_metrics": self.after_metrics,
            "improvement": self.improvement,
            "composition": self.composition,
            "replay": self.replay,
        }
        if self.ineligible_reason:
            payload["ineligible_reason"] = self.ineligible_reason
        return payload


@dataclass(frozen=True)
class OptimizationPointConfig:
    """Eligibility policy for point extraction."""

    primary_metric: str | None = None
    allow_move_on: bool = False


def extract_optimization_point(
    experiment: Any,
    state: Any | None = None,
    *,
    experiment_dir: str | Path | None = None,
    session_dir: str | Path | None = None,
    config: OptimizationPointConfig | None = None,
) -> OptimizationPoint | None:
    """Extract one OptimizationPoint from an already recorded experiment.

    This function is intentionally read-only. It consumes the in-memory
    experiment/result/action evidence and optional recorded patch snapshot paths
    produced earlier by the recorder. It does not run analysis, verification, or
    measurement.
    """

    exp = _as_dict(experiment)
    plan = _as_dict(exp.get("plan"))
    if plan.get("id") == "baseline":
        return None
    result = _as_dict(exp.get("result"))
    if not result:
        return None

    cfg = config or OptimizationPointConfig()
    candidate_ids = _candidate_ids(exp, result)
    primary_candidate_id = candidate_ids[0] if candidate_ids else "unknown"
    candidate = _candidate_from_experiment(plan, primary_candidate_id)
    action_id = _candidate_value(candidate, "action_id") or _handle_value(_handle_for_candidate(result, primary_candidate_id), "action_id") or primary_candidate_id
    handle = _handle_for_candidate(result, primary_candidate_id)
    artifacts = _as_dict(result.get("artifacts"))
    handle_artifacts = _handle_artifacts(handle)
    exp_dir = Path(experiment_dir) if experiment_dir is not None else None
    root_dir = Path(session_dir) if session_dir is not None else exp_dir

    patch_file = _point_patch_file(handle_artifacts, exp_dir=exp_dir, root_dir=root_dir)
    patch_sha256 = _patch_sha256(handle_artifacts, patch_file=patch_file, root_dir=root_dir)
    modified_files = _modified_files(handle_artifacts)
    primary_metric = cfg.primary_metric or _primary_metric_name(result, artifacts)
    before_metrics = _metrics_to_dict(result.get("before_metrics"))
    after_metrics = _metrics_to_dict(result.get("after_metrics"))
    improvement = _improvement_payload(
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        primary_metric=primary_metric,
    )
    correctness = _correctness_payload(result)
    verdict = _normalize_enum(result.get("verdict"))
    scenario = _as_dict(exp.get("scenario"))
    candidate_count = len(candidate_ids)

    ineligible_reason = _ineligible_reason(
        result=result,
        verdict=verdict,
        candidate_count=candidate_count,
        primary_metric=primary_metric,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        patch_file=patch_file,
        patch_sha256=patch_sha256,
        modified_files=modified_files,
        allow_move_on=cfg.allow_move_on,
    )
    status = "eligible" if ineligible_reason is None else "ineligible"

    composition = _composition_payload(
        candidate=candidate,
        eligible=ineligible_reason is None,
        ineligible_reason=ineligible_reason,
    )
    replay = _replay_payload(
        experiment=exp,
        result=result,
        handle=handle,
        handle_artifacts=handle_artifacts,
        experiment_dir=exp_dir,
        root_dir=root_dir,
        patch_file=patch_file,
        primary_metric=primary_metric,
    )

    return OptimizationPoint(
        point_id=f"point_{_slug(primary_candidate_id)}_{_slug(str(exp.get('id') or result.get('experiment_id') or 'unknown'))}",
        experiment_id=str(result.get("experiment_id") or exp.get("id") or "unknown"),
        candidate_id=primary_candidate_id,
        action_id=str(action_id),
        family=_candidate_family(candidate),
        phase=str(_candidate_value(candidate, "strategy_phase") or _candidate_value(candidate, "phase") or "unknown"),
        status=status,
        verdict=verdict,
        base_state_id=str(exp.get("parent_state_id")) if exp.get("parent_state_id") is not None else getattr(state, "state_id", None),
        repo_commit=str(handle_artifacts.get("repo_commit")) if handle_artifacts.get("repo_commit") else None,
        patch_file=patch_file,
        patch_sha256=patch_sha256,
        modified_files=tuple(modified_files),
        touched_targets=_touched_targets(candidate, modified_files),
        scenario=scenario,
        correctness=correctness,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        improvement=improvement,
        composition=composition,
        replay=replay,
        ineligible_reason=ineligible_reason,
    )


def optimization_point_from_dict(payload: dict[str, Any]) -> OptimizationPoint:
    """Load an OptimizationPoint dataclass from a JSON-compatible mapping."""

    return OptimizationPoint(
        point_id=str(payload.get("point_id", "unknown")),
        experiment_id=str(payload.get("experiment_id", "unknown")),
        candidate_id=str(payload.get("candidate_id", "unknown")),
        action_id=str(payload.get("action_id", payload.get("candidate_id", "unknown"))),
        family=str(payload.get("family", "unknown")),
        phase=str(payload.get("phase", "unknown")),
        status=str(payload.get("status", "ineligible")),
        verdict=payload.get("verdict"),
        base_state_id=payload.get("base_state_id"),
        repo_commit=payload.get("repo_commit"),
        patch_file=payload.get("patch_file"),
        patch_sha256=payload.get("patch_sha256"),
        modified_files=tuple(str(item) for item in payload.get("modified_files", ())),
        touched_targets=tuple(str(item) for item in payload.get("touched_targets", ())),
        scenario=dict(payload.get("scenario") or {}),
        correctness=dict(payload.get("correctness") or {}),
        before_metrics=dict(payload.get("before_metrics") or {}),
        after_metrics=dict(payload.get("after_metrics") or {}),
        improvement=dict(payload.get("improvement") or {}),
        composition=dict(payload.get("composition") or {}),
        replay=dict(payload.get("replay") or {}),
        ineligible_reason=payload.get("ineligible_reason") or payload.get("composition", {}).get("ineligible_reason"),
        schema_version=int(payload.get("schema_version", OPTIMIZATION_POINT_SCHEMA_VERSION)),
    )


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        data = value.to_dict()
        return data if isinstance(data, dict) else {}
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {}


def _normalize_enum(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _candidate_ids(experiment: dict[str, Any], result: dict[str, Any]) -> list[str]:
    raw = result.get("candidate_ids")
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    plan = _as_dict(experiment.get("plan"))
    return [str(_as_dict(item).get("id")) for item in plan.get("candidates") or [] if _as_dict(item).get("id")]


def _candidate_from_experiment(plan: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for item in plan.get("candidates") or ():
        candidate = _as_dict(item)
        if str(candidate.get("id")) == candidate_id:
            return candidate
    registry_candidate = get_candidate(candidate_id)
    if registry_candidate is not None:
        return registry_candidate.to_dict()
    return {"id": candidate_id, "action_id": candidate_id, "category": candidate_id.split(".", 1)[0]}


def _candidate_value(candidate: dict[str, Any], key: str) -> Any:
    return candidate.get(key)


def _candidate_family(candidate: dict[str, Any]) -> str:
    return str(candidate.get("strategy_target") or candidate.get("target") or candidate.get("category") or "unknown")


def _handle_for_candidate(result: dict[str, Any], candidate_id: str) -> dict[str, Any] | None:
    for handle in _iter_action_handles(_as_dict(result.get("artifacts"))):
        data = _as_dict(handle)
        if str(data.get("candidate_id") or "") == candidate_id:
            return data
    handles = _iter_action_handles(_as_dict(result.get("artifacts")))
    return _as_dict(handles[0]) if handles else None


def _iter_action_handles(artifacts: dict[str, Any]) -> tuple[Any, ...]:
    plan_handle = artifacts.get("plan_handle")
    if plan_handle is not None:
        plan_data = _as_dict(plan_handle)
        handles = plan_data.get("handles")
        if isinstance(handles, (list, tuple)):
            return tuple(handles)
    action_handle = artifacts.get("action_handle")
    if action_handle is not None:
        return (action_handle,)
    apply_handle = artifacts.get("apply_handle")
    if apply_handle is None:
        return ()
    apply_data = _as_dict(apply_handle)
    handles = apply_data.get("handles")
    if isinstance(handles, (list, tuple)):
        return tuple(handles)
    return (apply_handle,)


def _handle_value(handle: dict[str, Any] | None, key: str) -> Any:
    return handle.get(key) if handle else None


def _handle_artifacts(handle: dict[str, Any] | None) -> dict[str, Any]:
    if not handle:
        return {}
    return _as_dict(handle.get("artifacts"))


def _point_patch_file(handle_artifacts: dict[str, Any], *, exp_dir: Path | None, root_dir: Path | None) -> str | None:
    raw = handle_artifacts.get("recorded_patch_abs") or handle_artifacts.get("recorded_patch") or handle_artifacts.get("patch_file")
    if not raw:
        return None
    path = Path(str(raw))
    if not path.is_absolute() and exp_dir is not None and str(raw).startswith("apply/"):
        path = exp_dir / path
    return _relative_to(path, root_dir) if root_dir is not None else str(path)


def _patch_sha256(handle_artifacts: dict[str, Any], *, patch_file: str | None, root_dir: Path | None) -> str | None:
    for key in ("recorded_patch_sha256", "patch_sha256"):
        value = handle_artifacts.get(key)
        if value:
            return str(value)
    if not patch_file:
        return None
    path = Path(patch_file)
    if not path.is_absolute() and root_dir is not None:
        path = root_dir / path
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _modified_files(handle_artifacts: dict[str, Any]) -> list[str]:
    raw = handle_artifacts.get("modified_files")
    if isinstance(raw, str):
        return [item for item in raw.splitlines() if item]
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw if item]
    return []


def _metrics_to_dict(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    payload: dict[str, Any] = {}
    for name, metric in metrics.items():
        if hasattr(metric, "to_dict") and callable(metric.to_dict):
            payload[str(name)] = metric.to_dict()
        elif isinstance(metric, dict):
            payload[str(name)] = dict(metric)
        else:
            payload[str(name)] = {"value": metric}
    return payload


def _metric_value(metric: dict[str, Any] | None) -> float | None:
    if not isinstance(metric, dict):
        return None
    value = metric.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_direction(metric_name: str, metric: dict[str, Any] | None) -> str:
    if isinstance(metric, dict) and metric.get("direction"):
        return str(metric["direction"])
    lowered = metric_name.lower()
    if any(token in lowered for token in ("latency", "tpot", "ttft", "time", "memory")):
        return Direction.LOWER_IS_BETTER.value
    return Direction.HIGHER_IS_BETTER.value


def _improvement_payload(
    *,
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
    primary_metric: str | None,
) -> dict[str, Any]:
    metrics: dict[str, float] = {}
    for name in sorted(set(before_metrics) & set(after_metrics)):
        before = _metric_value(before_metrics.get(name))
        after = _metric_value(after_metrics.get(name))
        if before in (None, 0.0) or after is None:
            continue
        direction = _metric_direction(name, after_metrics.get(name) or before_metrics.get(name))
        if direction == Direction.LOWER_IS_BETTER.value:
            metrics[name] = (before - after) / before
        elif direction == Direction.HIGHER_IS_BETTER.value:
            metrics[name] = (after - before) / before
    primary = metrics.get(primary_metric) if primary_metric else None
    return {
        "primary_metric": primary_metric,
        "primary_improvement": primary,
        "metrics": metrics,
    }


def _correctness_payload(result: dict[str, Any]) -> dict[str, Any]:
    metrics = _metrics_to_dict(result.get("correctness_metrics"))
    return {
        "pass": bool(result.get("correctness_pass")),
        "metrics": metrics,
    }


def _primary_metric_name(result: dict[str, Any], artifacts: dict[str, Any]) -> str | None:
    if artifacts.get("primary_metric"):
        return str(artifacts["primary_metric"])
    for preferred in ("latency_s", "tpot_ms", "ttft_ms", "latency_ms"):
        if preferred in _as_metric_mapping(result.get("before_metrics")) or preferred in _as_metric_mapping(result.get("after_metrics")):
            return preferred
    names = sorted(set(_as_metric_mapping(result.get("before_metrics"))) & set(_as_metric_mapping(result.get("after_metrics"))))
    return names[0] if names else None


def _as_metric_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _ineligible_reason(
    *,
    result: dict[str, Any],
    verdict: str | None,
    candidate_count: int,
    primary_metric: str | None,
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
    patch_file: str | None,
    patch_sha256: str | None,
    modified_files: list[str],
    allow_move_on: bool,
) -> str | None:
    if candidate_count != 1:
        return "experiment_has_multiple_candidates"
    if result.get("failure_stage"):
        return f"failure_stage:{result['failure_stage']}"
    if not result.get("correctness_pass"):
        return "correctness_failed"
    if result.get("after_metrics_valid") is False:
        return "after_metrics_invalid"
    if not primary_metric:
        return "missing_primary_metric"
    if primary_metric not in before_metrics or primary_metric not in after_metrics:
        return f"missing_primary_metric:{primary_metric}"
    if not patch_file:
        return "missing_patch_file"
    if not patch_sha256:
        return "missing_patch_sha256"
    if not modified_files:
        return "missing_modified_files"
    allowed_verdicts = {Verdict.KEEP.value}
    if allow_move_on:
        allowed_verdicts.add(Verdict.MOVE_ON.value)
    if verdict not in allowed_verdicts:
        return f"verdict_not_eligible:{verdict or 'unknown'}"
    return None


def _composition_payload(candidate: dict[str, Any], *, eligible: bool, ineligible_reason: str | None) -> dict[str, Any]:
    return {
        "dependencies": list(candidate.get("dependencies") or ()),
        "conflicts": list(candidate.get("conflicts") or ()),
        "unlocks": list(candidate.get("unlocks") or ()),
        "risk": candidate.get("risk"),
        "cost": candidate.get("cost"),
        "eligible": eligible,
        "ineligible_reason": ineligible_reason,
    }


def _replay_payload(
    *,
    experiment: dict[str, Any],
    result: dict[str, Any],
    handle: dict[str, Any] | None,
    handle_artifacts: dict[str, Any],
    experiment_dir: Path | None,
    root_dir: Path | None,
    patch_file: str | None,
    primary_metric: str | None,
) -> dict[str, Any]:
    artifacts = _as_dict(result.get("artifacts"))
    patch_manifest = handle_artifacts.get("patch_manifest_abs") or handle_artifacts.get("patch_manifest")
    if patch_manifest and experiment_dir is not None and not Path(str(patch_manifest)).is_absolute():
        patch_manifest_path = experiment_dir / str(patch_manifest)
        patch_manifest = _relative_to(patch_manifest_path, root_dir) if root_dir is not None else str(patch_manifest_path)
    elif patch_manifest and root_dir is not None:
        patch_manifest = _relative_to(Path(str(patch_manifest)), root_dir)
    experiment_json = _relative_to(experiment_dir / "experiment.json", root_dir) if experiment_dir is not None and root_dir is not None else None
    result_json = _relative_to(experiment_dir / "result.json", root_dir) if experiment_dir is not None and root_dir is not None else None
    state_after_json = _relative_to(experiment_dir / "state_after.json", root_dir) if experiment_dir is not None and root_dir is not None else None
    return {
        "apply_command": f"git apply {patch_file}" if patch_file else None,
        "verify_command": artifacts.get("verification_command") or artifacts.get("verify_command") or "python verify.py",
        "measure_command": artifacts.get("measure_command"),
        "primary_metric": primary_metric,
        "artifacts": {
            "experiment_json": experiment_json,
            "result_json": result_json,
            "state_after_json": state_after_json,
            "patch_manifest": patch_manifest,
            "patch_handle_status": _handle_value(handle, "status"),
            "patch_final_status": _handle_value(handle, "final_status"),
        },
    }


def _touched_targets(candidate: dict[str, Any], modified_files: list[str]) -> tuple[str, ...]:
    targets = [
        str(candidate.get("target") or ""),
        str(candidate.get("strategy_target") or ""),
        *modified_files,
    ]
    return tuple(item for item in dict.fromkeys(targets) if item)


def _relative_to(path: Path, base: Path | None) -> str:
    if base is None:
        return str(path)
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except (OSError, ValueError):
        return str(path)


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"
