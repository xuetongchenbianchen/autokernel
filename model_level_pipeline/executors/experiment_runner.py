"""Experiment command plans for the model-level pipeline.

This module calls the existing repo tools directly.  There is no separate
adapter layer; the command plan is the boundary between core logic and tool
execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from model_level_pipeline.tools.profile import ProfileCommand, build_profile_command
from model_level_pipeline.tools.verify import VerifyCommand, build_verify_command

if TYPE_CHECKING:
    from model_level_pipeline.core.pipeline import OptimizationPipeline
    from model_level_pipeline.core.schema import AnalysisReport, Candidate, Objective, Scenario
    from model_level_pipeline.core.state import OptimizationState
    from model_level_pipeline.infrastructure.workspace import SessionPaths


ProfileFn = Callable[[], Any]
ApplyFn = Callable[[Any], object]
RevertFn = Callable[[object], None]
VerifyFn = Callable[[], tuple[bool, dict[str, Any]]]
MeasureFn = Callable[[], None]
RecordFn = Callable[[Any, "OptimizationState"], None]


@dataclass(frozen=True)
class ToolCommandPlan:
    """Planned full-model CLI hooks; operator drilldown commands live under strategies/operator."""

    profile: ProfileCommand
    verify: VerifyCommand

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": {"argv": self.profile.argv, "cwd": str(self.profile.cwd), "writes": [str(p) for p in self.profile.writes]},
            "verify": {"argv": self.verify.argv, "cwd": str(self.verify.cwd), "writes": [str(p) for p in self.verify.writes]},
        }


def make_analysis_fn(
    *,
    run_dir: Path,
    scenario: "Scenario",
    profile_report: Path | None = None,
    profile_report_fn: Callable[[], Path | None] | None = None,
) -> Callable[[], "AnalysisReport"]:
    """Build the AnalysisReport producer used by OptimizationPipeline."""

    def analysis_fn() -> AnalysisReport:
        from model_level_pipeline.analyzers import analyze_model

        report_path = profile_report_fn() if profile_report_fn is not None else profile_report
        return analyze_model(run_dir, profile_report=report_path, scenario=scenario)

    return analysis_fn


def build_optimization_pipeline(
    *,
    run_dir: Path,
    after_run_dir: Path | None = None,
    scenario: "Scenario",
    objective: "Objective",
    workspace: str | Path,
    profile_fn: ProfileFn,
    apply_fn: ApplyFn,
    revert_fn: RevertFn,
    verify_fn: VerifyFn,
    measure_fn: MeasureFn | None = None,
    record_fn: RecordFn | None = None,
    analysis_fn: Callable[[], "AnalysisReport"] | None = None,
    after_analysis_fn: Callable[[], "AnalysisReport"] | None = None,
    profile_report: Path | None = None,
    after_profile_report: Path | None = None,
    profile_report_fn: Callable[[], Path | None] | None = None,
    after_profile_report_fn: Callable[[], Path | None] | None = None,
    registry: list["Candidate"] | None = None,
    state: "OptimizationState" | None = None,
    decision: Any | None = None,
    session_paths: "SessionPaths | None" = None,
) -> "OptimizationPipeline":
    """Assemble the model-level closed-loop pipeline.

    This function intentionally does only wiring.  It does not execute shell
    commands, apply patches, or implement strategy actions.
    """

    from model_level_pipeline.core.decision import DecisionEngine
    from model_level_pipeline.core.pipeline import OptimizationPipeline
    from model_level_pipeline.core.state import OptimizationState

    next_state = state or OptimizationState(state_id="initial", model_id=scenario.model_name)
    next_decision = decision or DecisionEngine(objective)
    if registry is not None:
        next_registry = registry
    else:
        from model_level_pipeline.strategies import all_candidates

        next_registry = list(all_candidates())
    next_analysis_fn = analysis_fn or make_analysis_fn(
        run_dir=run_dir,
        scenario=scenario,
        profile_report=profile_report,
        profile_report_fn=profile_report_fn,
    )
    next_after_analysis_fn = after_analysis_fn
    if next_after_analysis_fn is None and after_run_dir is not None:
        next_after_analysis_fn = make_analysis_fn(
            run_dir=after_run_dir,
            scenario=scenario,
            profile_report=after_profile_report,
            profile_report_fn=after_profile_report_fn,
        )
    next_record_fn = record_fn
    if next_record_fn is None:
        from model_level_pipeline.reports.recorder import build_json_record_fn

        next_record_fn = build_json_record_fn(workspace, session_paths=session_paths)
    return OptimizationPipeline(
        scenario=scenario,
        objective=objective,
        state=next_state,
        decision=next_decision,
        registry=next_registry,
        workspace=workspace,
        profile_fn=profile_fn,
        apply_fn=apply_fn,
        revert_fn=revert_fn,
        verify_fn=verify_fn,
        measure_fn=measure_fn,
        record_fn=next_record_fn,
        analysis_fn=next_analysis_fn,
        after_analysis_fn=next_after_analysis_fn,
    )


def run_experiment(**kwargs: Any) -> "OptimizationState":
    """Assemble and run a model-level optimization experiment."""

    pipeline = build_optimization_pipeline(**kwargs)
    return pipeline.run()


def build_tool_command_plan(
    *,
    repo_dir: Path,
    model: str | None = None,
    class_name: str | None = None,
    pretrained: str | None = None,
    module: str | None = None,
    input_shape: str = "1,2048",
    dtype: str = "float16",
    backend: str = "npu",
    top: int = 5,
    runner: list[str] | None = None,
) -> ToolCommandPlan:
    """Construct the next profile -> verify/extract -> bench commands without executing."""

    return ToolCommandPlan(
        profile=build_profile_command(
            repo_dir=repo_dir,
            model=model,
            class_name=class_name,
            pretrained=pretrained,
            module=module,
            input_shape=input_shape,
            dtype=dtype,
            runner=runner,
        ),
        verify=build_verify_command(
            repo_dir=repo_dir,
            model=model,
            class_name=class_name,
            pretrained=pretrained,
            module=module,
            input_shape=input_shape,
            dtype=dtype,
            runner=runner,
        ),
    )
