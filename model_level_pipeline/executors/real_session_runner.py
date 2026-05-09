"""Configured model-level session runner for NPU optimization.

This module wires the existing pipeline pieces together for one configured
model optimization attempt: reuse a local model or download one from ModelScope,
capture before/after profile reports, turn those reports into run artifacts,
apply explicit reviewed patches, verify, measure, judge, and record.  It does
not mine additional optimization points from repeated model runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from model_level_pipeline.analyzers import analyze_model
from model_level_pipeline.core.decision import DecisionConfig, DecisionEngine
from model_level_pipeline.core.schema import (
    AnalysisReport,
    Candidate,
    Direction,
    Experiment,
    ExperimentStatus,
    Metric,
    Objective,
    Plan,
    Result,
    Scenario,
    Verdict,
)
from model_level_pipeline.core.state import OptimizationState
from model_level_pipeline.executors.experiment_runner import run_experiment
from model_level_pipeline.executors.patch_executor import (
    ActionContext,
    ActionDispatcher,
    build_dispatch_apply_fn,
    build_dispatch_revert_fn,
)
from model_level_pipeline.infrastructure.workspace import SessionPaths
from model_level_pipeline.reports.recorder import JsonExperimentRecorder
from model_level_pipeline.strategies import get_action, get_candidate
from model_level_pipeline.tools.profile import ProfileConfig, ProfileRunResult, generate_profile_report
from model_level_pipeline.tools.source_patch_verify import build_source_patch_verify_command
from model_level_pipeline.tools.verify import build_verify_command, load_verification_json


DEFAULT_MODELSCOPE_MODEL_ID = "01-ai/Yi-6B"
MODELSCOPE_MODEL_ID_FALLBACKS: dict[str, tuple[str, ...]] = {
    "01-ai/Yi-6B": ("01ai/Yi-6B",),
}
DEFAULT_HF_MODEL_ID = DEFAULT_MODELSCOPE_MODEL_ID
DEFAULT_REAL_SESSION_CANDIDATES = ("memory.copy_cast_cleanup",)
DEFAULT_YI_MODEL_DIR = Path("workspace/models/yi_6b")
PATCH_EXPERIENCE_DIR = Path("model_level_pipeline/patch_experience")


DownloadFn = Callable[[str, Path], "ModelDownloadResult"]
ProfileFn = Callable[[ProfileConfig], Any]
VerifyFn = Callable[[], tuple[bool, dict[str, Any]]]


@dataclass(frozen=True)
class ModelDownloadResult:
    model_id: str
    model_dir: Path
    status: str
    source: str = "local"
    command: tuple[str, ...] = ()
    attempts: tuple[dict[str, Any], ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_dir": str(self.model_dir),
            "status": self.status,
            "source": self.source,
            "command": list(self.command),
            "attempts": [dict(item) for item in self.attempts],
            "message": self.message,
        }


@dataclass(frozen=True)
class ModelDirInspection:
    model_dir: Path
    exists: bool
    has_config: bool
    weight_files: tuple[str, ...] = ()
    missing_weight_files: tuple[str, ...] = ()
    tokenizer_files: tuple[str, ...] = ()

    @property
    def usable_for_transformers(self) -> bool:
        return self.exists and self.has_config and bool(self.weight_files) and not self.missing_weight_files

    @property
    def has_tokenizer(self) -> bool:
        return bool(self.tokenizer_files)

    def missing_reason(self, *, require_tokenizer: bool = False) -> str:
        missing: list[str] = []
        if not self.exists:
            missing.append("directory")
        if not self.has_config:
            missing.append("config.json")
        if self.missing_weight_files:
            missing.append("model weight shards (" + ", ".join(self.missing_weight_files) + ")")
        elif not self.weight_files:
            missing.append("model weights (*.safetensors or pytorch_model*.bin)")
        if require_tokenizer and not self.tokenizer_files:
            missing.append("tokenizer files")
        return ", ".join(missing) or "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "exists": self.exists,
            "has_config": self.has_config,
            "weight_files": list(self.weight_files),
            "missing_weight_files": list(self.missing_weight_files),
            "tokenizer_files": list(self.tokenizer_files),
        }


@dataclass(frozen=True)
class RealSessionConfig:
    repo_dir: Path
    workspace: Path
    model_id: str = DEFAULT_MODELSCOPE_MODEL_ID
    model_source: str = "local"
    model_dir: Path | None = None
    model_path: Path | None = None
    module: str = "transformers"
    class_name: str = "AutoModelForCausalLM"
    input_shape: tuple[int, ...] = (1, 2048)
    output_len: int = 1
    dataset_path: Path | None = None
    prompt_field: str = "prompt"
    max_samples: int | None = None
    max_input_tokens: int | None = None
    dtype: str = "float16"
    device: str = "npu"
    patch_repo: Path | None = None
    candidate_ids: tuple[str, ...] = DEFAULT_REAL_SESSION_CANDIDATES
    primary_metric: str = "latency_s"
    min_gain: float = 0.01
    max_rounds: int = 1
    variant_top_k: int = 2
    beam_width: int = 2
    session_id: str | None = None
    profiler_level: str = "L0"
    analysis_preset: str = "standard"
    warmup_iters: int = 5
    profile_iters: int = 10
    allow_cpu: bool = False
    download_model: bool = True
    modelscope_runner: tuple[str, ...] = ("modelscope", "download")
    hf_runner: tuple[str, ...] = ("uv", "run", "--with", "huggingface_hub", "python")
    verify_runner: tuple[str, ...] = ("python",)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RealSessionRun:
    state: OptimizationState
    session_paths: SessionPaths
    model: ModelDownloadResult
    before_run_dir: Path
    after_run_dir: Path
    patch_repo: Path
    before_profile_report: Path
    after_profile_report: Path
    latest_experiment: dict[str, Any]
    timeline: dict[str, Any]
    result: dict[str, Any]


SINGLE_WEIGHT_MARKERS = (
    "model.safetensors",
    "pytorch_model.bin",
)
SHARDED_WEIGHT_INDEXES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
TOKENIZER_MARKERS = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "sentencepiece.bpe.model",
)


def ensure_modelscope_model(
    model_id: str,
    model_dir: Path,
    *,
    runner: tuple[str, ...] = ("modelscope", "download"),
) -> ModelDownloadResult:
    """Download a ModelScope model unless a complete local dir exists.

    Yi-6B has appeared under both ``01-ai/Yi-6B`` and ``01ai/Yi-6B`` in
    ModelScope-facing examples.  Keep the requested ID as the first attempt and
    retry known aliases before failing.
    """

    model_dir = model_dir.resolve()
    if looks_like_transformers_model_dir(model_dir):
        return ModelDownloadResult(
            model_id=model_id,
            model_dir=model_dir,
            status="reused",
            source="local",
            message="model directory already exists",
        )

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []
    for candidate_model_id in _modelscope_attempt_ids(model_id):
        command = (*runner, "--model", candidate_model_id, "--local_dir", str(model_dir))
        try:
            completed = subprocess.run(command, check=False, text=True, capture_output=True)
            returncode = completed.returncode
            message = (completed.stderr or completed.stdout or "").strip()
        except FileNotFoundError as exc:
            returncode = 127
            message = str(exc)
        attempt = {
            "model_id": candidate_model_id,
            "command": list(command),
            "returncode": returncode,
            "message": message,
        }
        attempts.append(attempt)
        if returncode != 0:
            continue
        inspection = inspect_transformers_model_dir(model_dir)
        if not inspection.usable_for_transformers:
            attempt["status"] = "incomplete"
            attempt["missing"] = inspection.missing_reason()
            continue
        attempt["status"] = "downloaded"
        return ModelDownloadResult(
            model_id=candidate_model_id,
            model_dir=model_dir,
            status="downloaded",
            source="modelscope",
            command=command,
            attempts=tuple(attempts),
        )
    details = "; ".join(
        f"{item['model_id']} rc={item['returncode']} {item.get('message') or item.get('missing') or ''}".strip()
        for item in attempts
    )
    raise RuntimeError(f"Failed to download ModelScope model {model_id}. Attempts: {details}")


def ensure_huggingface_model(
    model_id: str,
    model_dir: Path,
    *,
    runner: tuple[str, ...] = ("modelscope", "download"),
) -> ModelDownloadResult:
    """Backward-compatible alias; new sessions use ModelScope/local sources."""

    return ensure_modelscope_model(model_id, model_dir, runner=runner)


def looks_like_transformers_model_dir(model_dir: Path) -> bool:
    return inspect_transformers_model_dir(model_dir).usable_for_transformers


def inspect_transformers_model_dir(model_dir: Path) -> ModelDirInspection:
    model_dir = Path(model_dir)
    exists = model_dir.is_dir()
    has_config = exists and (model_dir / "config.json").exists()
    weight_files: list[str] = []
    missing_weight_files: list[str] = []
    tokenizer_files: list[str] = []
    if exists:
        complete_sharded_weights = False
        for index_name in SHARDED_WEIGHT_INDEXES:
            index_path = model_dir / index_name
            if not index_path.exists():
                continue
            referenced = _weight_files_from_index(index_path)
            if not referenced:
                missing_weight_files.append(f"{index_name}: unreadable or empty weight_map")
                continue
            missing = [name for name in referenced if not _complete_weight_file(model_dir / name)]
            if missing:
                missing_weight_files.extend(missing)
                continue
            complete_sharded_weights = True
            weight_files.append(index_name)
            weight_files.extend(referenced)
        if not complete_sharded_weights:
            for name in SINGLE_WEIGHT_MARKERS:
                if _complete_weight_file(model_dir / name):
                    weight_files.append(name)
        if not missing_weight_files:
            for pattern in ("*.safetensors", "pytorch_model*.bin"):
                for path in sorted(model_dir.glob(pattern)):
                    if path.name not in weight_files and _complete_weight_file(path):
                        weight_files.append(path.name)
        for name in TOKENIZER_MARKERS:
            if (model_dir / name).exists():
                tokenizer_files.append(name)
    return ModelDirInspection(
        model_dir=model_dir,
        exists=exists,
        has_config=has_config,
        weight_files=tuple(weight_files),
        missing_weight_files=tuple(sorted(set(missing_weight_files))),
        tokenizer_files=tuple(tokenizer_files),
    )


def _complete_weight_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _weight_files_from_index(index_path: Path) -> tuple[str, ...]:
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        return ()
    files = sorted({name for name in weight_map.values() if isinstance(name, str) and name})
    return tuple(files)


def looks_like_hf_model_dir(model_dir: Path) -> bool:
    """Backward-compatible alias for a local Transformers model directory."""

    return looks_like_transformers_model_dir(model_dir)


def run_real_session(
    config: RealSessionConfig,
    *,
    download_fn: DownloadFn | None = None,
    profile_fn: ProfileFn | None = None,
    verify_fn: VerifyFn | None = None,
    state: OptimizationState | None = None,
    session_paths: SessionPaths | None = None,
) -> RealSessionRun:
    """Run one configured artifact-backed model-level optimization session."""

    repo_dir = config.repo_dir.resolve()
    workspace = config.workspace.resolve()
    model_dir = (config.model_dir or workspace / "models" / _slug(config.model_id)).resolve()
    patch_repo = (config.patch_repo or repo_dir).resolve()
    paths = session_paths or _default_session_paths(workspace, config)
    before_run_dir = paths.baseline_artifacts
    after_run_dir = paths.session_dir / "current" / "after_run_artifacts"
    before_profile = before_run_dir / "profile_report.json"
    after_profile = after_run_dir / "profile_report.json"
    profile_capture = profile_fn or _build_profile_capture(config, repo_dir)

    model = _resolve_model(config, model_dir, download_fn=download_fn)
    model_inspection = inspect_transformers_model_dir(model.model_dir)
    if config.model_path is None:
        _validate_model_dir_for_session(config, model_inspection)

    scenario = _scenario_from_config(config)
    paths.write_session_files(
        metadata={
            "model_source_type": config.model_source,
            "model_path": config.model_path,
            "model_dir": model.model_dir,
            "model_download": model.to_dict(),
            "model_dir_inspection": model_inspection.to_dict(),
            "patch_repo": patch_repo,
            "candidate_ids": config.candidate_ids,
            "input_shape": config.input_shape,
            "output_len": config.output_len,
            "dataset_path": config.dataset_path,
            "prompt_field": config.prompt_field,
            "max_samples": config.max_samples,
            "max_input_tokens": config.max_input_tokens,
            **config.extra_metadata,
        }
    )

    before_profile_config = _profile_config(config, model.model_dir, before_profile, before_run_dir / "npu_profiler")
    profile_capture(before_profile_config)
    before_latency_s = write_run_artifacts_from_profile(
        before_run_dir,
        before_profile,
        scenario=scenario,
        model_id=config.model_id,
        experiment_name="before_profile",
    )
    before_analysis = analyze_model(before_run_dir, profile_report=before_profile, scenario=scenario)

    verify_state: dict[str, Any] = {}
    next_verify = verify_fn or _build_verify_fn(config, model.model_dir, paths.session_dir / "verify_workspace")

    def wrapped_verify() -> tuple[bool, dict[str, Any]]:
        passed, metrics = next_verify()
        verify_state["passed"] = passed
        verify_state["metrics"] = metrics
        return passed, metrics

    def measure() -> None:
        after_profile_config = _profile_config(config, model.model_dir, after_profile, after_run_dir / "npu_profiler")
        profile_capture(after_profile_config)
        write_run_artifacts_from_profile(
            after_run_dir,
            after_profile,
            scenario=scenario,
            model_id=config.model_id,
            experiment_name="after_profile",
            baseline_latency_s=before_latency_s,
            correctness="pass" if verify_state.get("passed") else "unknown",
        )

    candidates = real_session_candidates(config.candidate_ids)
    runnable_candidates = [candidate for candidate in candidates if _candidate_has_analysis_evidence(candidate, before_analysis)]
    dispatcher = ActionDispatcher()
    action_metadata: dict[str, Any] = {
        "patch_dir": str(paths.available_patches_dir),
    }
    if isinstance(config.extra_metadata.get("patches"), dict):
        action_metadata["patches"] = config.extra_metadata["patches"]
    if isinstance(config.extra_metadata.get("patch_actors"), dict):
        action_metadata["patch_actors"] = config.extra_metadata["patch_actors"]
    if isinstance(config.extra_metadata.get("patch_actor"), dict):
        action_metadata["patch_actor"] = config.extra_metadata["patch_actor"]
    context = ActionContext(
        repo_dir=patch_repo,
        workspace=paths.session_dir,
        metadata=action_metadata,
    )
    verification_command = _verification_command_display(config, model.model_dir, paths.session_dir / "verify_workspace")
    recorder = JsonExperimentRecorder(paths.session_dir, session_paths=paths)

    def record_with_verify_command(experiment: Experiment, next_state: OptimizationState) -> None:
        result = getattr(experiment, "result", None)
        artifacts = getattr(result, "artifacts", None)
        if isinstance(artifacts, dict):
            artifacts["verification_command"] = verification_command
        recorder(experiment, next_state)
    objective = Objective(
        primary_metric=config.primary_metric,
        min_gain=config.min_gain,
        max_rounds=config.max_rounds,
    )
    decision = DecisionEngine(
        objective,
        DecisionConfig(
            enable_beam_search=True,
            variant_top_k=config.variant_top_k,
            beam_width=config.beam_width,
        ),
    )
    final_state = run_experiment(
        run_dir=before_run_dir,
        after_run_dir=after_run_dir,
        scenario=scenario,
        objective=objective,
        workspace=paths.session_dir,
        profile_report=before_profile,
        after_profile_report=after_profile,
        profile_fn=_unused_profile_fn,
        analysis_fn=lambda: before_analysis,
        apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
        revert_fn=build_dispatch_revert_fn(dispatcher, context),
        verify_fn=wrapped_verify,
        measure_fn=measure,
        record_fn=record_with_verify_command,
        registry=runnable_candidates,
        state=state or OptimizationState(state_id="configured_session", model_id=config.model_id),
        decision=decision,
    )
    if not runnable_candidates and candidates:
        final_state = _record_no_evidence_move_on(
            config=config,
            paths=paths,
            scenario=scenario,
            state=final_state,
            candidate=candidates[0],
            before_analysis=before_analysis,
        )
    latest = _load_json(paths.latest_experiment_json)
    result = _load_json(paths.session_dir / latest["result_json"]) if latest.get("result_json") else {}
    timeline = _load_json(paths.timeline_json)
    _write_patch_experience(
        config=config,
        paths=paths,
        model=model,
        result=result,
        latest_experiment=latest,
        before_profile=before_profile,
        after_profile=after_profile,
    )
    return RealSessionRun(
        state=final_state,
        session_paths=paths,
        model=model,
        before_run_dir=before_run_dir,
        after_run_dir=after_run_dir,
        patch_repo=patch_repo,
        before_profile_report=before_profile,
        after_profile_report=after_profile,
        latest_experiment=latest,
        timeline=timeline,
        result=result,
    )


def real_session_candidates(candidate_ids: tuple[str, ...]) -> list[Any]:
    candidates = []
    for candidate_id in candidate_ids:
        candidate = get_candidate(candidate_id)
        if candidate is None:
            raise ValueError(f"Unknown candidate_id: {candidate_id}")
        action = get_action(candidate.action_id)
        if action is None or action.status != "implemented":
            raise ValueError(f"Real session apply is limited to implemented actions: {candidate.action_id}")
        candidates.append(candidate)
    return candidates


def _resolve_model(
    config: RealSessionConfig,
    model_dir: Path,
    *,
    download_fn: DownloadFn | None = None,
) -> ModelDownloadResult:
    if config.model_path is not None:
        return ModelDownloadResult(config.model_id, model_dir, "skipped", source="local", message="model_path provided")
    if looks_like_transformers_model_dir(model_dir):
        return ModelDownloadResult(config.model_id, model_dir, "reused", source="local", message="model directory already exists")
    source = config.model_source.lower().strip()
    if source == "local" or not config.download_model:
        inspection = inspect_transformers_model_dir(model_dir)
        raise RuntimeError(
            f"Local model directory is not usable for transformers loading: {model_dir}. "
            f"Missing: {inspection.missing_reason(require_tokenizer=config.dataset_path is not None)}. "
            "Use a complete local model directory, or set model_source='modelscope' with download_model=True."
        )
    if source != "modelscope":
        raise ValueError(f"Unsupported model_source: {config.model_source}")
    if download_fn is not None:
        return download_fn(config.model_id, model_dir)
    return ensure_modelscope_model(config.model_id, model_dir, runner=config.modelscope_runner)


def _modelscope_attempt_ids(model_id: str) -> tuple[str, ...]:
    ordered = [model_id, *MODELSCOPE_MODEL_ID_FALLBACKS.get(model_id, ())]
    deduped: list[str] = []
    for item in ordered:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _candidate_has_analysis_evidence(candidate: Candidate, analysis: AnalysisReport) -> bool:
    hot_targets = {hotspot.target for hotspot in analysis.hotspots}
    if candidate.target in hot_targets:
        return True
    if candidate.id == "operator.fused_swiglu" and _analysis_group_ratio(analysis, "swiglu") >= 0.01:
        return True
    candidate_values = {
        candidate.id,
        candidate.target,
        candidate.category,
        candidate.action_id,
        *candidate.tags,
    }
    for bottleneck in analysis.bottlenecks:
        if set(bottleneck.candidate_tags) & candidate_values:
            return True
    if candidate.id == "memory.copy_cast_cleanup" and "memory:copy_cast_seen" in analysis.facts:
        return True
    return False


def _analysis_group_ratio(analysis: AnalysisReport, group: str) -> float:
    ratios = [float(item.ratio) for item in analysis.hot_groups if item.group == group]
    return max(ratios) if ratios else 0.0


def _record_no_evidence_move_on(
    *,
    config: RealSessionConfig,
    paths: SessionPaths,
    scenario: Scenario,
    state: OptimizationState,
    candidate: Candidate,
    before_analysis: AnalysisReport,
) -> OptimizationState:
    plan = Plan(
        id=f"plan_no_evidence_{uuid.uuid4().hex[:8]}",
        candidates=(candidate,),
        reason=(
            f"move on {candidate.id}: baseline profile did not contain matching "
            f"evidence for target={candidate.target}; no patch was applied"
        ),
        expected_gain=0.0,
        expected_risk=candidate.risk,
        expected_cost=candidate.cost,
        experiment_kind="candidate",
    )
    experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
    experiment = Experiment(
        id=experiment_id,
        parent_state_id=state.current_experiment_id or state.baseline_experiment_id or "root",
        plan=plan,
        scenario=scenario,
        status=ExperimentStatus.SUCCEEDED,
        workspace=str(paths.experiments_dir / experiment_id),
    )
    result = Result(
        experiment_id=experiment_id,
        candidate_ids=(candidate.id,),
        correctness_pass=True,
        correctness_metrics={},
        before_metrics=before_analysis.metrics,
        after_metrics=before_analysis.metrics,
        after_metrics_valid=False,
        after_metrics_source="before_metrics_no_matching_candidate_evidence",
        error="no matching baseline profile evidence; patch was not applied",
        failure_scope="evidence",
        retryable=True,
        verdict=Verdict.MOVE_ON,
        verdict_reason="no matching baseline profile evidence; patch was not applied",
        artifacts={
            "before_analysis_source": before_analysis.source.to_dict() if before_analysis.source else None,
            "experiment_kind": "candidate",
            "primary_metric": config.primary_metric,
            "verification_command": "skipped: no patch applied",
            "no_evidence_move_on": True,
        },
    )
    state.register_experiment(experiment)
    state.transition(experiment_id, result, Verdict.MOVE_ON, result.verdict_reason or "")
    JsonExperimentRecorder(paths.session_dir, session_paths=paths)(experiment, state)
    return state


def _validate_model_dir_for_session(config: RealSessionConfig, inspection: ModelDirInspection) -> None:
    if not inspection.usable_for_transformers:
        raise RuntimeError(
            f"Model directory is not usable for transformers loading: {inspection.model_dir}. "
            f"Missing: {inspection.missing_reason(require_tokenizer=config.dataset_path is not None)}. "
            "Expected a local Transformers/ModelScope snapshot containing config.json and model weights."
        )
    if config.dataset_path is not None and not inspection.has_tokenizer:
        raise RuntimeError(
            f"Prompt dataset replay requires tokenizer files in the model directory: {inspection.model_dir}. "
            f"Missing: {inspection.missing_reason(require_tokenizer=True)}. "
            "Download the full ModelScope model snapshot or provide a local directory with tokenizer files."
        )


def write_run_artifacts_from_profile(
    run_dir: Path,
    profile_report: Path,
    *,
    scenario: Scenario,
    model_id: str,
    experiment_name: str,
    baseline_latency_s: float | None = None,
    correctness: str = "pass",
) -> float:
    """Create the minimal run artifact files consumed by analyze_model()."""

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiments").mkdir(exist_ok=True)
    profile = json.loads(profile_report.read_text(encoding="utf-8"))
    latency_s = _profile_latency_s(profile)
    before_latency = baseline_latency_s if baseline_latency_s is not None else latency_s
    top_ops = _profile_top_ops(profile)
    selected_ops = {item["name"]: item["duration_ms"] for item in top_ops[:20]}
    result = {
        "model_id": model_id,
        "status": "completed",
        "before": {"latency_s": before_latency},
        "after": {"latency_s": latency_s},
        "optimization": {"best_experiment": experiment_name},
        "comparison": {"correctness": correctness, "cosine_similarity": 1.0 if correctness == "pass" else None},
        "scenario": scenario.to_dict(),
    }
    summary = {
        "model_id": model_id,
        "best_experiment": experiment_name,
        "baseline_reference": {"fresh_original_before_latency_s": before_latency},
        "experiments": [
            {
                "name": experiment_name,
                "latency_s": latency_s,
                "correctness": correctness,
                "selected_ops_ms": selected_ops,
            }
        ],
    }
    experiment = {
        "experiment": experiment_name,
        "profile_report": str(profile_report),
        "trace_summary": {
            "top_ops_ms": top_ops,
            "selected_ops_ms": selected_ops,
        },
    }
    (run_dir / "optimization_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "optimization_experiments_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / ".status.json").write_text(json.dumps({"model_id": model_id, "autokernel": {"status": "completed"}}, indent=2), encoding="utf-8")
    (run_dir / "experiments" / f"{experiment_name}.json").write_text(json.dumps(experiment, indent=2, ensure_ascii=False), encoding="utf-8")
    return latency_s


def _profile_config(config: RealSessionConfig, model_dir: Path, output: Path, profiler_output_dir: Path) -> ProfileConfig:
    return ProfileConfig(
        model=str(config.model_path) if config.model_path is not None else None,
        module=None if config.model_path is not None else config.module,
        class_name=config.class_name,
        pretrained=None if config.model_path is not None else str(model_dir),
        input_shape=config.input_shape,
        dtype=config.dtype,
        device=config.device,
        profiler_level=config.profiler_level,
        analysis_preset=config.analysis_preset,
        warmup_iters=config.warmup_iters,
        profile_iters=config.profile_iters,
        output=output,
        profiler_output_dir=profiler_output_dir,
        dataset_path=config.dataset_path,
        prompt_field=config.prompt_field,
        max_samples=config.max_samples,
        max_input_tokens=config.max_input_tokens,
        allow_cpu=config.allow_cpu,
    )


def _build_profile_capture(config: RealSessionConfig, repo_dir: Path) -> ProfileFn:
    if str(config.extra_metadata.get("profile_mode") or "").lower().strip() in {"subprocess", "fresh_process"}:
        return lambda profile_config: _generate_profile_report_subprocess(config, repo_dir, profile_config)
    return generate_profile_report


def _generate_profile_report_subprocess(config: RealSessionConfig, repo_dir: Path, profile_config: ProfileConfig) -> ProfileRunResult:
    command = _profile_command_from_config(config, profile_config)
    completed = subprocess.run(command, cwd=repo_dir, check=False, text=True, capture_output=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"profile subprocess failed: {detail}")
    report = _load_json(profile_config.output)
    manifest_path = profile_config.profiler_output_dir / "profile_manifest.json"
    artifacts = report.get("artifacts") if isinstance(report.get("artifacts"), dict) else {}
    return ProfileRunResult(
        report=report,
        output_path=profile_config.output,
        profiler_output_dir=Path(artifacts["profiler_output_dir"]) if artifacts.get("profiler_output_dir") else profile_config.profiler_output_dir,
        trace_path=Path(artifacts["trace_path"]) if artifacts.get("trace_path") else None,
        manifest_path=manifest_path if manifest_path.exists() else None,
    )


def _profile_command_from_config(config: RealSessionConfig, profile_config: ProfileConfig) -> list[str]:
    command = [*config.verify_runner, "-m", "model_level_pipeline.tools.profile"]
    if profile_config.pretrained:
        command.extend([
            "--module",
            profile_config.module or "transformers",
            "--class-name",
            profile_config.class_name,
            "--pretrained",
            profile_config.pretrained,
        ])
    else:
        command.extend(["--model", profile_config.model or "models/gpt2.py", "--class-name", profile_config.class_name])
    command.extend([
        "--input-shape",
        ",".join(str(item) for item in profile_config.input_shape),
        "--dtype",
        profile_config.dtype,
        "--device",
        profile_config.device,
        "--profiler-level",
        profile_config.profiler_level,
        "--analysis-preset",
        profile_config.analysis_preset,
        "--warmup-iters",
        str(profile_config.warmup_iters),
        "--profile-iters",
        str(profile_config.profile_iters),
        "--profiler-output-dir",
        str(profile_config.profiler_output_dir),
        "--output",
        str(profile_config.output),
    ])
    if profile_config.dataset_path is not None:
        command.extend(["--dataset-path", str(profile_config.dataset_path), "--prompt-field", profile_config.prompt_field])
    if profile_config.max_samples is not None:
        command.extend(["--max-samples", str(profile_config.max_samples)])
    if profile_config.max_input_tokens is not None:
        command.extend(["--max-input-tokens", str(profile_config.max_input_tokens)])
    if not profile_config.trust_remote_code:
        command.append("--no-trust-remote-code")
    if profile_config.allow_cpu:
        command.append("--allow-cpu")
    if profile_config.record_shapes:
        command.append("--record-shapes")
    if profile_config.export_trace:
        command.append("--export-trace")
    if profile_config.skip_first:
        command.extend(["--skip-first", str(profile_config.skip_first)])
    return command


def _build_verify_fn(config: RealSessionConfig, model_dir: Path, workspace: Path) -> VerifyFn:
    def verify() -> tuple[bool, dict[str, Any]]:
        command = _build_real_verify_command(config, model_dir, workspace)
        completed = subprocess.run(command.argv, cwd=command.cwd, check=False, text=True, capture_output=True)
        report = load_verification_json(workspace / "verification_result.json")
        passed = completed.returncode == 0 and report.correctness.lower() in {"pass", "passed", "ok", "true", "success", "succeeded"}
        metrics: dict[str, Any] = {}
        if report.max_abs_error is not None:
            metrics["max_abs_error"] = Metric("max_abs_error", report.max_abs_error, "", Direction.LOWER_IS_BETTER)
        if report.mean_abs_error is not None:
            metrics["mean_abs_error"] = Metric("mean_abs_error", report.mean_abs_error, "", Direction.LOWER_IS_BETTER)
        return passed, metrics

    return verify


def _build_real_verify_command(config: RealSessionConfig, model_dir: Path, workspace: Path) -> Any:
    mode = str(config.extra_metadata.get("verify_mode") or "legacy_kernel").lower().strip()
    kwargs = {
        "repo_dir": config.repo_dir,
        "model": str(config.model_path) if config.model_path is not None else None,
        "module": None if config.model_path is not None else config.module,
        "class_name": config.class_name,
        "pretrained": None if config.model_path is not None else str(model_dir),
        "input_shape": ",".join(str(item) for item in config.input_shape),
        "dtype": config.dtype,
        "workspace": workspace,
        "dataset_path": config.dataset_path,
        "prompt_field": config.prompt_field,
        "max_samples": config.max_samples,
        "max_input_tokens": config.max_input_tokens,
    }
    if mode in {"source_patch", "source-patch", "patch"}:
        source_kwargs = dict(kwargs)
        source_kwargs.update(
            {
                "device": config.device,
                "runner": list(config.verify_runner),
                "disable_env": str(config.extra_metadata.get("verify_disable_env") or "AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1"),
            }
        )
        if config.extra_metadata.get("verify_atol") is not None:
            source_kwargs["atol"] = float(config.extra_metadata["verify_atol"])
        if config.extra_metadata.get("verify_rtol") is not None:
            source_kwargs["rtol"] = float(config.extra_metadata["verify_rtol"])
        return build_source_patch_verify_command(**source_kwargs)
    return build_verify_command(runner=list(config.verify_runner), **kwargs)


def _verification_command_display(config: RealSessionConfig, model_dir: Path, workspace: Path) -> str:
    return _build_real_verify_command(config, model_dir, workspace).shell_display()


def _write_patch_experience(
    *,
    config: RealSessionConfig,
    paths: SessionPaths,
    model: ModelDownloadResult,
    result: dict[str, Any],
    latest_experiment: dict[str, Any],
    before_profile: Path,
    after_profile: Path,
) -> None:
    root = _patch_experience_root(config.repo_dir)
    _ensure_patch_experience_templates(root)
    candidate_id = _experience_candidate_id(config, result)
    candidate_path = root / _experience_path_for_candidate(candidate_id)
    entry = _format_experience_entry(
        config=config,
        paths=paths,
        model=model,
        result=result,
        latest_experiment=latest_experiment,
        before_profile=before_profile,
        after_profile=after_profile,
        candidate_id=candidate_id,
    )
    _append_markdown_entry(candidate_path, entry)
    if _is_yi_model(config.model_id) or _is_yi_model(model.model_id):
        _append_markdown_entry(root / "session_notes" / "yi_6b.md", entry)


def _patch_experience_root(repo_dir: Path) -> Path:
    return PATCH_EXPERIENCE_DIR if PATCH_EXPERIENCE_DIR.is_absolute() else repo_dir.resolve() / PATCH_EXPERIENCE_DIR


def _ensure_patch_experience_templates(root: Path) -> None:
    templates = {
        "README.md": (
            "# Patch Experience\n\n"
            "This directory records agent patch experience separately from machine-readable session artifacts.\n\n"
            "Each entry should cite the session evidence, patch idea, modified files, verify result, latency before/after, verdict, failure reason, and next step.\n"
        ),
        "memory/copy_cast_cleanup.md": "# Copy/Cast Cleanup Experience\n",
        "operator/rmsnorm.md": "# RMSNorm Fusion Experience\n",
        "operator/swiglu.md": "# SwiGLU Fusion Experience\n",
        "operator/rope.md": "# RoPE Fusion Experience\n",
        "attention/npu_fusion_attention.md": "# NPU Fusion Attention Experience\n",
        "session_notes/yi_6b.md": "# Yi-6B Session Notes\n",
    }
    for relative, content in templates.items():
        path = root / relative
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\n", encoding="utf-8")


def _experience_path_for_candidate(candidate_id: str) -> Path:
    mapping = {
        "memory.copy_cast_cleanup": Path("memory/copy_cast_cleanup.md"),
        "operator.fused_rmsnorm": Path("operator/rmsnorm.md"),
        "operator.fused_swiglu": Path("operator/swiglu.md"),
        "operator.fused_rope": Path("operator/rope.md"),
        "attention.npu_fusion_attention": Path("attention/npu_fusion_attention.md"),
    }
    return mapping.get(candidate_id, Path("session_notes") / f"{_slug(candidate_id)}.md")


def _experience_candidate_id(config: RealSessionConfig, result: dict[str, Any]) -> str:
    candidate_ids = result.get("candidate_ids")
    if isinstance(candidate_ids, list) and candidate_ids:
        return str(candidate_ids[0])
    return config.candidate_ids[0] if config.candidate_ids else "unknown"


def _format_experience_entry(
    *,
    config: RealSessionConfig,
    paths: SessionPaths,
    model: ModelDownloadResult,
    result: dict[str, Any],
    latest_experiment: dict[str, Any],
    before_profile: Path,
    after_profile: Path,
    candidate_id: str,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    before_latency = _latency_value(result.get("before_metrics"))
    after_latency = _latency_value(result.get("after_metrics"))
    return "\n".join(
        [
            "",
            f"## {now} - {paths.session_id} - {candidate_id}",
            "",
            f"- Model: requested={config.model_id}; loaded={model.model_id}; source={model.source}; status={model.status}",
            f"- Session: {paths.session_dir}",
            f"- Evidence source: before={before_profile}; after={after_profile if after_profile.exists() else 'not produced'}",
            f"- Patch idea: {_candidate_suggested_action(candidate_id)}",
            f"- Modified files: {_modified_files(result)}",
            f"- Verify result: correctness_pass={result.get('correctness_pass')}",
            f"- Latency: before={before_latency}; after={after_latency}",
            f"- Verdict: {result.get('verdict')} ({result.get('verdict_reason')})",
            f"- Failure: stage={result.get('failure_stage')}; error={result.get('error')}",
            f"- Related artifacts: result={latest_experiment.get('result_json')}; patch_points=reports/patch_points.md; timeline=reports/timeline.json",
            f"- Next: {_experience_next_step(result)}",
        ]
    )


def _append_markdown_entry(path: Path, entry: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(existing.rstrip() + "\n" + entry.rstrip() + "\n", encoding="utf-8")


def _candidate_suggested_action(candidate_id: str) -> str:
    candidate = get_candidate(candidate_id)
    if candidate is None:
        return "Review the candidate and keep one focused patch per experiment."
    return candidate.suggested_action or candidate.rationale or "Review candidate evidence and patch one focused target."


def _modified_files(result: dict[str, Any]) -> str:
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    handles = []
    plan_handle = artifacts.get("plan_handle") if isinstance(artifacts, dict) else None
    if isinstance(plan_handle, dict):
        handles.extend(plan_handle.get("handles") or [])
    action_handle = artifacts.get("action_handle") if isinstance(artifacts, dict) else None
    if isinstance(action_handle, dict):
        handles.append(action_handle)
    files: list[str] = []
    for handle in handles:
        handle_artifacts = handle.get("artifacts") if isinstance(handle, dict) else None
        modified = handle_artifacts.get("modified_files") if isinstance(handle_artifacts, dict) else None
        if isinstance(modified, str):
            files.extend(item for item in modified.splitlines() if item)
        elif isinstance(modified, list):
            files.extend(str(item) for item in modified)
    return ", ".join(files) if files else "none"


def _latency_value(metrics: Any) -> str:
    if not isinstance(metrics, dict):
        return "unknown"
    latency = metrics.get("latency_s")
    if isinstance(latency, dict):
        value = latency.get("value")
        unit = latency.get("unit", "s")
        return f"{value} {unit}".strip()
    return "unknown"


def _experience_next_step(result: dict[str, Any]) -> str:
    verdict = result.get("verdict")
    if verdict == "keep":
        return "Keep the patch for this configured strategy run."
    if verdict == "move_on":
        return "No patch was kept for this configured strategy run."
    if verdict == "revert":
        return "Inspect failure evidence before attempting another patch."
    return "Review session artifacts before continuing."


def _is_yi_model(model_id: str) -> bool:
    return "yi-6b" in model_id.lower() or "yi_6b" in model_id.lower()


def _profile_latency_s(profile: dict[str, Any]) -> float:
    value = profile.get("total_device_time_ms") or profile.get("latency_ms")
    if value is not None:
        return float(value) / 1000.0
    total = sum(item["duration_ms"] for item in _profile_top_ops(profile))
    return total / 1000.0


def _profile_top_ops(profile: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in profile.get("top_kernels") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        if not name:
            continue
        duration_ms = item.get("device_time_ms")
        if duration_ms is None and item.get("device_time_us") is not None:
            duration_ms = float(item["device_time_us"]) / 1000.0
        if duration_ms is None:
            continue
        rows.append({"name": name, "duration_ms": float(duration_ms)})
    return rows


def _scenario_from_config(config: RealSessionConfig) -> Scenario:
    batch_size = int(config.input_shape[0]) if config.input_shape else 1
    input_len = int(config.input_shape[-1]) if config.input_shape else 2048
    return Scenario(
        model_name=config.model_id,
        device=config.device,
        dtype=config.dtype,
        batch_size=batch_size,
        input_len=input_len,
        output_len=config.output_len,
    )


def _default_session_paths(workspace: Path, config: RealSessionConfig) -> SessionPaths:
    scenario = _scenario_from_config(config)
    scenario_slug = _slug(
        f"bs{scenario.batch_size}_in{scenario.input_len}_out{scenario.output_len}_"
        f"{scenario.dtype}_{scenario.device}_tp{scenario.tp_size}_pp{scenario.pp_size}"
    )
    return SessionPaths(
        root=workspace / "model_level_runs",
        model_slug=_slug(config.model_id),
        scenario_slug=scenario_slug,
        session_id=config.session_id or f"session_{uuid.uuid4().hex[:8]}",
    )


def _unused_profile_fn() -> Any:
    raise RuntimeError("profile_fn should not be used when analysis_fn is wired")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"


def _parse_real_session_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one configured model-level optimization session.")
    parser.add_argument("--repo-dir", type=Path, default=Path.cwd())
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--model-id", default=DEFAULT_MODELSCOPE_MODEL_ID)
    parser.add_argument("--model-source", default="modelscope", choices=["local", "modelscope"])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_YI_MODEL_DIR)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--module", default="transformers")
    parser.add_argument("--class-name", default="AutoModelForCausalLM")
    parser.add_argument("--candidate", action="append", dest="candidates")
    parser.add_argument("--dataset-path", type=Path, default=Path("data/prompts_real.jsonl"))
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="npu")
    parser.add_argument("--patch-repo", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--profiler-level", default="L0")
    parser.add_argument("--analysis-preset", default="standard")
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--max-rounds", type=int, default=1)
    parser.add_argument("--min-gain", type=float, default=0.01)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-download-model", action="store_true")
    parser.add_argument("--verify-mode", default="legacy_kernel", choices=["legacy_kernel", "source_patch"])
    parser.add_argument("--verify-disable-env", default="AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1")
    parser.add_argument("--profile-mode", default="in_process", choices=["in_process", "subprocess"])
    return parser.parse_args(argv)


def build_real_session_config_from_args(args: argparse.Namespace) -> RealSessionConfig:
    candidates = tuple(args.candidates or DEFAULT_REAL_SESSION_CANDIDATES)
    input_shape = (1, int(args.input_len))
    return RealSessionConfig(
        repo_dir=args.repo_dir,
        workspace=args.workspace,
        model_id=args.model_id,
        model_source=args.model_source,
        model_dir=args.model_dir,
        model_path=args.model_path,
        module=args.module,
        class_name=args.class_name,
        input_shape=input_shape,
        output_len=args.output_len,
        dataset_path=args.dataset_path,
        prompt_field=args.prompt_field,
        max_samples=args.max_samples,
        max_input_tokens=args.max_input_tokens or args.input_len,
        dtype=args.dtype,
        device=args.device,
        patch_repo=args.patch_repo,
        candidate_ids=candidates,
        min_gain=args.min_gain,
        max_rounds=args.max_rounds,
        session_id=args.session_id,
        profiler_level=args.profiler_level,
        analysis_preset=args.analysis_preset,
        warmup_iters=args.warmup_iters,
        profile_iters=args.profile_iters,
        allow_cpu=args.allow_cpu,
        download_model=not args.no_download_model,
        extra_metadata={
            "entrypoint": "real_session_runner_cli",
            "session_mode": "configured_strategy_run",
            "verify_mode": args.verify_mode,
            "verify_disable_env": args.verify_disable_env,
            "profile_mode": args.profile_mode,
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_real_session_args(argv)
    config = build_real_session_config_from_args(args)
    try:
        run = run_real_session(config)
    except Exception as exc:
        paths = _default_session_paths(config.workspace.resolve(), config)
        _record_real_session_blocker(config=config, paths=paths, error=exc)
        print(json.dumps({
            "status": "blocked",
            "session_dir": str(paths.session_dir),
            "error": str(exc),
            "patch_experience": str(_patch_experience_root(config.repo_dir) / "session_notes" / "yi_6b.md"),
        }, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps({
        "status": "completed",
        "session_dir": str(run.session_paths.session_dir),
        "model": run.model.to_dict(),
        "before_profile_report": str(run.before_profile_report),
        "after_profile_report": str(run.after_profile_report),
        "latest_experiment": run.latest_experiment,
        "result": run.result,
    }, indent=2, ensure_ascii=False))
    return 0


def _record_real_session_blocker(*, config: RealSessionConfig, paths: SessionPaths, error: Exception) -> None:
    environment = _environment_probe()
    model_dir = Path(config.model_dir or DEFAULT_YI_MODEL_DIR)
    model_dir_inspection = inspect_transformers_model_dir(model_dir)
    next_step = _blocker_next_step(environment, model_dir_inspection)
    blocker = {
        "schema_version": 1,
        "status": "blocked",
        "stage": "model_resolve_or_environment",
        "error": str(error),
        "model": {
            "model_id": config.model_id,
            "model_source": config.model_source,
            "model_dir": str(config.model_dir) if config.model_dir is not None else None,
            "modelscope_attempt_ids": list(_modelscope_attempt_ids(config.model_id)),
            "modelscope_commands": [
                [*config.modelscope_runner, "--model", model_id, "--local_dir", str((config.model_dir or DEFAULT_YI_MODEL_DIR))]
                for model_id in _modelscope_attempt_ids(config.model_id)
            ],
            "model_dir_inspection": model_dir_inspection.to_dict(),
        },
        "session": {
            "session_dir": str(paths.session_dir),
            "session_json": str(paths.session_json),
            "paths_json": str(paths.paths_json),
        },
        "config": {
            "candidate_ids": list(config.candidate_ids),
            "input_shape": list(config.input_shape),
            "dataset_path": str(config.dataset_path) if config.dataset_path is not None else None,
            "max_samples": config.max_samples,
            "max_input_tokens": config.max_input_tokens,
            "dtype": config.dtype,
            "device": config.device,
            "warmup_iters": config.warmup_iters,
            "profile_iters": config.profile_iters,
            "max_rounds": config.max_rounds,
            "min_gain": config.min_gain,
        },
        "environment": environment,
    }
    paths.write_session_files(
        metadata={
            "model_source_type": config.model_source,
            "model_id": config.model_id,
            "model_dir": config.model_dir,
            "candidate_ids": config.candidate_ids,
            "input_shape": config.input_shape,
            "dataset_path": config.dataset_path,
            "max_samples": config.max_samples,
            "max_input_tokens": config.max_input_tokens,
            "blocker": {
                "stage": blocker["stage"],
                "error": blocker["error"],
                "modelscope_attempt_ids": blocker["model"]["modelscope_attempt_ids"],
                "modelscope_commands": blocker["model"]["modelscope_commands"],
                "model_dir_inspection": blocker["model"]["model_dir_inspection"],
                "environment": blocker["environment"],
                "next": next_step,
            },
        }
    )
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    (paths.reports_dir / "blocker.json").write_text(json.dumps(blocker, indent=2, ensure_ascii=False), encoding="utf-8")
    root = _patch_experience_root(config.repo_dir)
    _ensure_patch_experience_templates(root)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = "\n".join(
        [
            "",
            f"## {now} - {paths.session_id} - configured-session blocker",
            "",
            f"- Model: requested={config.model_id}; source={config.model_source}; model_dir={config.model_dir}",
            f"- Session: {paths.session_dir}",
            f"- Candidate: {', '.join(config.candidate_ids)}",
            f"- Evidence source: session.json={paths.session_json}; paths.json={paths.paths_json}",
            "- Patch idea: skipped because the model could not be resolved.",
            "- Modified files: none",
            "- Verify result: not run",
            "- Latency: before=not run; after=not run",
            "- Verdict: blocked",
            f"- Failure: stage=model_resolve_or_environment; error={error}",
            f"- Environment: modelscope={environment['modelscope']}; torch={environment['torch']}; torch_npu={environment['torch_npu']}; npu_smi={environment['npu_smi']}",
            f"- Model dir inspection: usable={model_dir_inspection.usable_for_transformers}; missing={model_dir_inspection.missing_reason(require_tokenizer=config.dataset_path is not None)}",
            "- Related artifacts: result=not produced; patch_points=not produced; timeline=not produced",
            f"- Next: {next_step}",
        ]
    )
    _append_markdown_entry(root / "session_notes" / "yi_6b.md", entry)


def _blocker_next_step(environment: dict[str, str], model_dir_inspection: ModelDirInspection) -> str:
    if environment["modelscope"] == "not found" or environment["torch"] != "importable" or environment["torch_npu"] != "importable":
        return "run scripts/check-ascend-runtime.sh, then rerun real_session_runner through scripts/uv-run-ascend.sh."
    if not model_dir_inspection.usable_for_transformers:
        return "finish or resume the ModelScope download until config, tokenizer, and all referenced weight shards are present, then rerun real_session_runner."
    return "rerun real_session_runner through scripts/uv-run-ascend.sh and inspect the next failure stage."


def _environment_probe() -> dict[str, str]:
    return {
        "modelscope": shutil.which("modelscope") or "not found",
        "torch": "importable" if importlib.util.find_spec("torch") is not None else "not importable in current Python",
        "torch_npu": "importable" if importlib.util.find_spec("torch_npu") is not None else "not importable in current Python",
        "npu_smi": shutil.which("npu-smi") or "not found",
    }


__all__ = [
    "DEFAULT_HF_MODEL_ID",
    "DEFAULT_MODELSCOPE_MODEL_ID",
    "DEFAULT_REAL_SESSION_CANDIDATES",
    "DEFAULT_YI_MODEL_DIR",
    "ModelDownloadResult",
    "ModelDirInspection",
    "RealSessionConfig",
    "RealSessionRun",
    "build_real_session_config_from_args",
    "ensure_modelscope_model",
    "ensure_huggingface_model",
    "inspect_transformers_model_dir",
    "looks_like_transformers_model_dir",
    "looks_like_hf_model_dir",
    "real_session_candidates",
    "run_real_session",
    "write_run_artifacts_from_profile",
]


if __name__ == "__main__":
    raise SystemExit(main())
