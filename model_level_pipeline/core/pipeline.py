#!/usr/bin/env python3
"""Model-level optimization planner and closed-loop runner."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Callable

from model_level_pipeline.analyzers import analyze_model, attribute_hotspots, load_hotspot_artifacts, op_to_trace_summary
from model_level_pipeline.core.automation import build_operator_optimization_flow, format_operator_optimization_flow
from model_level_pipeline.core.decision import DecisionEngine, should_drilldown
from model_level_pipeline.core.schema import (
    AnalysisReport,
    Experiment,
    ExperimentStatus,
    Objective,
    OptimizationCandidate,
    PipelinePlan,
    Plan,
    ProfileReport,
    Result,
    Scenario,
    Verdict,
    WorkflowStep,
)
from model_level_pipeline.core.state import OptimizationState
from model_level_pipeline.executors.experiment_runner import ToolCommandPlan, build_tool_command_plan
from model_level_pipeline.infrastructure.artifacts import summarize_existing_tool_artifacts
from model_level_pipeline.infrastructure.reports import format_plan, format_workflow
from model_level_pipeline.strategies.operator import operator_drilldown_commands
from model_level_pipeline.tools.run_artifacts import ModelRunArtifacts, TraceOpSummary


ProfileFn = Callable[[], ProfileReport]
AnalysisFn = Callable[[], AnalysisReport]
ApplyFn = Callable[[Plan], object]
RevertFn = Callable[[object], None]
VerifyFn = Callable[[], tuple[bool, dict[str, Any]]]
MeasureFn = Callable[[], None]
RecordFn = Callable[[Experiment, OptimizationState], None]


class _ControlledPipelineFailure(Exception):
    """Internal sentinel for failures already converted into Result records."""


def build_plan_from_artifacts(artifacts: ModelRunArtifacts) -> PipelinePlan:
    candidates = attribute_hotspots(artifacts.trace_ops)
    notes = list(artifacts.notes)
    if not candidates:
        notes.append("No model-level candidates matched current hotspot rules; inspect raw trace/profile manually or add a new rule.")
    return PipelinePlan(
        run_dir=str(artifacts.run_dir),
        model_id=artifacts.model_id,
        status=artifacts.status,
        baseline_latency_s=artifacts.metrics.baseline_latency_s,
        current_best_latency_s=artifacts.metrics.current_best_latency_s,
        current_best_experiment=artifacts.current_best_experiment,
        speedup=artifacts.metrics.speedup,
        candidates=candidates,
        notes=notes,
    )


def build_plan_from_analysis(analysis: AnalysisReport) -> PipelinePlan:
    # 执行 attribute_hotspots 后的数据结构如下：
    # list[OptimizationCandidate]
    # [
    #     OptimizationCandidate(
    #         target="copy_cast_cleanup",       # 优化目标 (来自 strategy_target)
    #         priority=0,                       # 优先级 (数字越小越紧迫)
    #         duration_ms=450.5,                # 该类问题的总耗时 (所有证据耗时的总和)
    #         severity="high",                  # 严重程度 (由 priority/duration 自动计算: high/medium/low)
    #         strategy_family="memory",         # 策略分类 (如 memory, operator, attention)
    #         evidence_ops=[                    # 具体的证据列表 (最多12个 TraceOpSummary 对象)
    #             TraceOpSummary(name="aten::to", duration_ms=100.2, source="..."),
    #             TraceOpSummary(name="aten::copy_", duration_ms=50.1, source="..."),
    #             ...
    #         ],
    #         rationale="...",                  # 优化原理说明
    #         suggested_action="..."            # 具体改进建议
    #     ),
    #     ... (按 priority 升序，再按 duration_ms 降序排列)
    # ]
    candidates = attribute_hotspots(
        TraceOpSummary(op.name, op.time_ms, op.source or analysis.profile_id)
        for op in analysis.top_ops
    )
    notes = list(analysis.notes)
    if analysis.bottlenecks:
        # note 会新添加：
        # Bottlenecks: MEM_BANDWIDTH(severity=0.850, confidence=0.95),
        # OPERATOR_LAUNCH(severity=0.420, confidence=0.88)
        notes.append(
            "Bottlenecks: "
            + ", ".join(
                f"{item.type}(severity={item.severity:.3f}, confidence={item.confidence:.2f})"
                for item in analysis.bottlenecks[:5]
            )
        )
    if not candidates:
        notes.append("No model-level candidates matched current hotspot rules; inspect raw trace/profile manually or add a new rule.")
    return PipelinePlan(
        run_dir=analysis.source.run_dir if analysis.source is not None and analysis.source.run_dir else analysis.profile_id,
        model_id=analysis.scenario.model_name,
        status=next((fact.removeprefix("status:") for fact in analysis.facts if fact.startswith("status:")), "unknown"),
        baseline_latency_s=None,
        current_best_latency_s=(analysis.total_latency_ms / 1000.0) if analysis.total_latency_ms is not None else None,
        current_best_experiment=None,
        speedup=None,
        candidates=candidates,
        notes=notes,
    )


def build_plan(run_dir: Path, *, profile_report: Path | None = None) -> PipelinePlan:
    return build_plan_from_analysis(analyze_model(run_dir, profile_report=profile_report))


class OptimizationPipeline:
    """State-driven closed-loop optimization runner.

    This class owns orchestration only.  Profiling, patching, verification and
    recording are injected callables so strategy implementations can live under
    strategies/ and executors/ without turning core into a tool wrapper.
    """

    def __init__(
        self,
        *,
        scenario: Scenario,
        objective: Objective,
        state: OptimizationState,
        decision: DecisionEngine,
        registry: list[Any],
        workspace: str | Path,
        profile_fn: ProfileFn,
        apply_fn: ApplyFn,
        revert_fn: RevertFn,
        verify_fn: VerifyFn,
        record_fn: RecordFn,
        analysis_fn: AnalysisFn | None = None,
        after_analysis_fn: AnalysisFn | None = None,
        measure_fn: MeasureFn | None = None,
    ):
        self.scenario = scenario
        self.objective = objective
        self.state = state
        self.decision = decision
        self.registry = registry
        self.workspace = Path(workspace)
        self.profile_fn = profile_fn
        self.analysis_fn = analysis_fn
        self.after_analysis_fn = after_analysis_fn
        self.apply_fn = apply_fn
        self.revert_fn = revert_fn
        self.verify_fn = verify_fn
        self.measure_fn = measure_fn
        self.record_fn = record_fn
        self.current_profile: ProfileReport | None = None
        self.current_analysis: AnalysisReport | None = None

    def run(self) -> OptimizationState:
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._ensure_baseline()

        for _round_idx in range(self.objective.max_rounds):
            if self.state.no_gain_rounds >= self.objective.max_no_gain_rounds:
                break
            if self.analysis_fn is not None and self.current_analysis is None:
                self.current_analysis = self.analysis_fn()
                self.current_profile = self.current_analysis.to_profile_report()
            elif self.current_profile is None:
                self.current_profile = self.profile_fn()

            decision_state = self._state_for_decision(self.current_analysis)
            plan = (
                self.decision.propose_next_from_analysis(decision_state, self.current_analysis, self.registry)
                if self.current_analysis is not None
                else self.decision.propose_next(decision_state, self.current_profile, self.registry)
            )
            if plan is None:
                break

            experiment = self._create_experiment(plan)
            self.state.register_experiment(experiment)

            patch_handle: object | None = None
            result: Result | None = None
            verdict = Verdict.REVERT
            reason = "unknown"
            before_profile = self.current_profile
            before_analysis = self.current_analysis
            after_analysis: AnalysisReport | None = None
            stop_after_record = False

            try:
                experiment.status = ExperimentStatus.RUNNING
                patch_handle = self.apply_fn(plan)
                correctness_pass, correctness_metrics = self.verify_fn()

                if not correctness_pass:
                    result = Result(
                        experiment_id=experiment.id,
                        candidate_ids=tuple(candidate.id for candidate in plan.candidates),
                        correctness_pass=False,
                        correctness_metrics=correctness_metrics,
                        before_metrics=before_profile.metrics,
                        after_metrics=before_profile.metrics,
                        after_metrics_valid=False,
                        after_metrics_source="before_metrics_fallback",
                        error="correctness failed",
                        failure_stage="verify",
                        failure_scope="correctness",
                        retryable=False,
                        artifacts=self._experiment_artifacts(patch_handle, before_analysis=before_analysis, plan=plan),
                    )
                    verdict, reason = self.decision.judge_result(result)
                else:
                    if self.measure_fn is not None:
                        try:
                            self.measure_fn()
                        except Exception as exc:
                            error = f"measurement failed: {exc}"
                            result = Result(
                                experiment_id=experiment.id,
                                candidate_ids=tuple(candidate.id for candidate in plan.candidates),
                                correctness_pass=True,
                                correctness_metrics=correctness_metrics,
                                before_metrics=before_profile.metrics,
                                after_metrics=before_profile.metrics,
                                after_metrics_valid=False,
                                after_metrics_source="before_metrics_fallback",
                                error=error,
                                measure_error=str(exc),
                                failure_stage="measure",
                                failure_scope="infrastructure",
                                retryable=True,
                                artifacts=self._experiment_artifacts(patch_handle, before_analysis=before_analysis, plan=plan),
                            )
                            verdict = Verdict.REVERT
                            reason = error
                            stop_after_record = True
                            raise _ControlledPipelineFailure
                    try:
                        after_analysis = self.after_analysis_fn() if self.after_analysis_fn is not None else None
                    except Exception as exc:
                        error = f"after analysis failed: {exc}"
                        result = Result(
                            experiment_id=experiment.id,
                            candidate_ids=tuple(candidate.id for candidate in plan.candidates),
                            correctness_pass=True,
                            correctness_metrics=correctness_metrics,
                            before_metrics=before_profile.metrics,
                            after_metrics=before_profile.metrics,
                            after_metrics_valid=False,
                            after_metrics_source="before_metrics_fallback",
                            error=error,
                            analysis_after_error=str(exc),
                            failure_stage="analysis_after",
                            failure_scope="infrastructure",
                            retryable=True,
                            artifacts=self._experiment_artifacts(patch_handle, before_analysis=before_analysis, plan=plan),
                        )
                        verdict = Verdict.REVERT
                        reason = error
                        stop_after_record = True
                        raise _ControlledPipelineFailure
                    after_profile = after_analysis.to_profile_report() if after_analysis is not None else self.profile_fn()
                    result = Result(
                        experiment_id=experiment.id,
                        candidate_ids=tuple(candidate.id for candidate in plan.candidates),
                        correctness_pass=True,
                        correctness_metrics=correctness_metrics,
                        before_metrics=before_profile.metrics,
                        after_metrics=after_profile.metrics,
                        artifacts=self._experiment_artifacts(
                            patch_handle,
                            before_analysis=before_analysis,
                            after_analysis=after_analysis,
                            plan=plan,
                        ),
                    )
                    verdict, reason = self.decision.judge_result(result)
                    if verdict == Verdict.KEEP:
                        self.current_profile = after_profile
                        self.current_analysis = after_analysis
                    else:
                        self.current_profile = before_profile
                        self.current_analysis = None if self.analysis_fn is None else self.current_analysis

                experiment.status = ExperimentStatus.SUCCEEDED

            except _ControlledPipelineFailure:
                experiment.status = ExperimentStatus.FAILED

            except Exception as exc:  # pragma: no cover - exercised by integration runners
                result = Result(
                    experiment_id=experiment.id,
                    candidate_ids=tuple(candidate.id for candidate in plan.candidates),
                    correctness_pass=False,
                    correctness_metrics={},
                    before_metrics=before_profile.metrics if before_profile else {},
                    after_metrics=before_profile.metrics if before_profile else {},
                    after_metrics_valid=False,
                    after_metrics_source="before_metrics_fallback",
                    error=str(exc),
                    failure_stage="apply" if patch_handle is None else "execute",
                    failure_scope="infrastructure",
                    retryable=True,
                    artifacts=self._experiment_artifacts(patch_handle, before_analysis=before_analysis, plan=plan),
                )
                verdict = Verdict.REVERT
                reason = f"exception: {exc}"
                experiment.status = ExperimentStatus.FAILED

            finally:
                revert_error: str | None = None
                if patch_handle is not None:
                    if verdict == Verdict.KEEP:
                        patch_handle = self._mark_apply_handle_final_status(patch_handle, "kept")
                    else:
                        try:
                            self.revert_fn(patch_handle)
                            patch_handle = self._mark_apply_handle_final_status(patch_handle, "reverted")
                        except Exception as exc:  # pragma: no cover - covered by lifecycle tests
                            revert_error = str(exc)
                            patch_handle = self._mark_apply_handle_final_status(
                                patch_handle,
                                "revert_failed",
                                revert_error=revert_error,
                            )
                            stop_after_record = True
                if result is not None:
                    if revert_error is not None:
                        result.revert_error = revert_error
                        result.error = self._append_error(result.error, f"revert failed: {revert_error}")
                        result.failure_stage = "revert"
                        result.failure_scope = "safety"
                        result.retryable = False
                    result.verdict = verdict
                    result.verdict_reason = reason
                    result.artifacts = self._experiment_artifacts(
                        patch_handle,
                        before_analysis=before_analysis,
                        after_analysis=after_analysis,
                        plan=plan,
                    )
                    self.state.transition(experiment.id, result, verdict, reason)
                    if revert_error is not None:
                        self.state.status = "blocked"
                self.record_fn(experiment, self.state)
                if stop_after_record:
                    break

        return self.state

    def _ensure_baseline(self) -> None:
        if self.state.baseline_experiment_id is not None:
            return
        analysis = self.analysis_fn() if self.analysis_fn is not None else None
        profile = analysis.to_profile_report() if analysis is not None else self.profile_fn()
        self.current_profile = profile
        self.current_analysis = analysis
        baseline_plan = Plan(
            id="baseline",
            candidates=(),
            reason="baseline profile",
            expected_gain=0.0,
            expected_risk=0.0,
            expected_cost=0.0,
        )
        exp_id = f"exp_{uuid.uuid4().hex[:8]}"
        experiment = Experiment(
            id=exp_id,
            parent_state_id="root",
            plan=baseline_plan,
            scenario=self.scenario,
            workspace=str(self.workspace / "experiments" / exp_id),
        )
        self.state.baseline_experiment_id = exp_id
        self.state.current_experiment_id = exp_id
        self.state.current_metrics = profile.metrics
        self.state.register_experiment(experiment)
        self.record_fn(experiment, self.state)

    def _create_experiment(self, plan: Plan) -> Experiment:
        exp_id = f"exp_{uuid.uuid4().hex[:8]}"
        exp_workspace = self.workspace / "experiments" / exp_id
        exp_workspace.mkdir(parents=True, exist_ok=True)
        return Experiment(
            id=exp_id,
            parent_state_id=self.state.current_experiment_id or "root",
            plan=plan,
            scenario=self.scenario,
            workspace=str(exp_workspace),
        )

    def _apply_artifacts(self, apply_handle: object | None) -> dict[str, Any]:
        if apply_handle is None:
            return {}
        data = apply_handle.to_dict() if hasattr(apply_handle, "to_dict") else apply_handle
        handle_type = apply_handle.__class__.__name__
        key = {
            "PlanHandle": "plan_handle",
            "ActionHandle": "action_handle",
        }.get(handle_type, "apply_handle")
        return {key: data}

    def _experiment_artifacts(
        self,
        apply_handle: object | None,
        *,
        before_analysis: AnalysisReport | None = None,
        after_analysis: AnalysisReport | None = None,
        plan: Plan | None = None,
    ) -> dict[str, Any]:
        artifacts = self._apply_artifacts(apply_handle)
        if plan is not None:
            artifacts["experiment_kind"] = plan.experiment_kind
            if plan.variants:
                artifacts["variants"] = [variant.to_dict() for variant in plan.variants]
                artifacts["variant_ids"] = [variant.id for variant in plan.variants]
            if plan.beam_state is not None:
                artifacts["beam_state"] = plan.beam_state.to_dict()
            if plan.combination is not None:
                artifacts["combination"] = plan.combination.to_dict()
        if before_analysis is not None and before_analysis.source is not None:
            artifacts["before_analysis_source"] = before_analysis.source.to_dict()
        if after_analysis is not None and after_analysis.source is not None:
            artifacts["after_analysis_source"] = after_analysis.source.to_dict()
        artifacts.setdefault("primary_metric", self.objective.primary_metric)
        artifacts.setdefault("verification_command", "python verify.py")
        return artifacts

    def _mark_apply_handle_final_status(
        self,
        apply_handle: object,
        final_status: str,
        *,
        revert_error: str | None = None,
    ) -> object:
        if hasattr(apply_handle, "mark_final_status") and callable(apply_handle.mark_final_status):
            return apply_handle.mark_final_status(final_status, revert_error=revert_error)
        return apply_handle

    def _append_error(self, current: str | None, message: str) -> str:
        return message if not current else f"{current}; {message}"

    def _state_for_decision(self, analysis: AnalysisReport | None) -> OptimizationState:
        if analysis is None or not analysis.facts:
            return self.state
        decision_state = OptimizationState(
            state_id=self.state.state_id,
            model_id=self.state.model_id,
            baseline_experiment_id=self.state.baseline_experiment_id,
            current_experiment_id=self.state.current_experiment_id,
            applied_candidates=list(self.state.applied_candidates),
            reverted_candidates=dict(self.state.reverted_candidates),
            moved_on_candidates=dict(self.state.moved_on_candidates),
            experiments=self.state.experiments,
            current_metrics=self.state.current_metrics,
            facts=set(self.state.facts) | set(analysis.facts),
            no_gain_rounds=self.state.no_gain_rounds,
            status=self.state.status,
        )
        return decision_state


def _command_step(
    *,
    phase: str,
    name: str,
    target: str,
    rationale: str,
    command: list[str],
    reads: list[Any] = (),
    writes: list[Any] = (),
) -> WorkflowStep:
    return WorkflowStep(
        phase=phase,
        name=name,
        target=target,
        rationale=rationale,
        command=command,
        reads=[str(path) for path in reads],
        writes=[str(path) for path in writes],
    )


def candidate_strategy_step(candidate: OptimizationCandidate) -> WorkflowStep:
    return WorkflowStep(
        phase=candidate.phase or "strategy",
        name=candidate.strategy_family or "candidate",
        target=candidate.target,
        rationale=candidate.suggested_action,
        execute_by_default=False,
    )


def build_model_workflow(plan: PipelinePlan, commands: ToolCommandPlan | None = None) -> list[WorkflowStep]:
    """Create the non-executing automation plan for model-first optimization."""

    steps: list[WorkflowStep] = []
    if commands is not None:
        steps.append(
            _command_step(
                phase="profile",
                name="full_model_profile",
                target="model",
                rationale="Refresh full-model evidence before choosing any strategy branch.",
                command=commands.profile.argv,
                writes=commands.profile.writes,
            )
        )

    for candidate in plan.candidates:
        steps.append(candidate_strategy_step(candidate))
        if commands is not None and should_drilldown(candidate):
            drilldown_commands = operator_drilldown_commands(commands)
            extract_command = drilldown_commands[0] if len(drilldown_commands) > 0 else ()
            bench_command = drilldown_commands[2] if len(drilldown_commands) > 2 else ()
            steps.append(
                _command_step(
                    phase="operator_drilldown",
                    name="extract_candidate_kernels",
                    target=candidate.target,
                    rationale="Extract only after model-level evidence says a stable op hotspot remains.",
                    command=list(extract_command),
                )
            )
            steps.append(
                _command_step(
                    phase="operator_drilldown",
                    name="bench_single_kernel",
                    target=candidate.target,
                    rationale="Run the single-op edit/bench/keep loop, then return to full-model verification.",
                    command=list(bench_command),
                )
            )
        if commands is not None:
            steps.append(
                _command_step(
                    phase="verify",
                    name="full_model_verify",
                    target=candidate.target,
                    rationale="Keep a model-level patch only when correctness and end-to-end latency improve.",
                    command=commands.verify.argv,
                    writes=commands.verify.writes,
                )
            )
    return steps


def _payload(
    *,
    plan: PipelinePlan,
    commands: ToolCommandPlan | None,
    include_tool_artifacts: bool,
    include_automation_flow: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"plan": plan.to_dict()}
    if commands is not None:
        payload["commands"] = commands.to_dict()
        payload["workflow"] = [step.to_dict() for step in build_model_workflow(plan, commands)]
    if include_automation_flow:
        payload["automation_flow"] = build_operator_optimization_flow(plan, commands).to_dict()
    if include_tool_artifacts:
        payload["tool_artifacts"] = summarize_existing_tool_artifacts(Path.cwd())
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="run artifact directory containing optimization_result.json and experiments/")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--top-ops", type=int, default=5, help="number of evidence ops per candidate")
    parser.add_argument("--profile-report", type=Path, help="optional existing model_level_pipeline profile report to merge as read-only evidence")
    parser.add_argument("--commands", action="store_true", help="also print planned profile/verify/operator-drilldown commands")
    parser.add_argument("--workflow", action="store_true", help="print model-first workflow steps")
    parser.add_argument("--automation-flow", action="store_true", help="print the model-first optimization automation flow")
    parser.add_argument("--tool-artifacts", action="store_true", help="also read existing workspace verification/operator-drilldown artifacts")
    parser.add_argument("--model", help="model file for planned profile/verify commands")
    parser.add_argument("--module", help="Python module for planned profile/verify commands, e.g. transformers")
    parser.add_argument("--class-name", help="class name for planned profile/verify commands")
    parser.add_argument("--pretrained", help="pretrained path/name for planned profile/verify commands")
    parser.add_argument("--input-shape", default="1,2048", help="input shape for planned profile/verify commands")
    parser.add_argument("--dtype", default="float16", help="dtype for planned profile/verify commands")
    parser.add_argument("--backend", default="npu", choices=["auto", "triton", "cuda", "npu"], help="extract backend for planned commands")
    parser.add_argument("--top", type=int, default=5, help="number of kernels for planned extract command")
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise SystemExit(f"Run artifact dir does not exist: {args.run_dir}")

    plan = build_plan(args.run_dir, profile_report=args.profile_report)
    commands = None
    if args.commands or args.workflow or args.automation_flow:
        commands = build_tool_command_plan(
            repo_dir=Path.cwd(),
            model=args.model,
            class_name=args.class_name,
            pretrained=args.pretrained,
            module=args.module,
            input_shape=args.input_shape,
            dtype=args.dtype,
            backend=args.backend,
            top=args.top,
        )
    payload = _payload(
        plan=plan,
        commands=commands,
        include_tool_artifacts=args.tool_artifacts,
        include_automation_flow=args.automation_flow,
    )

    if args.json:
        print(json.dumps(payload if len(payload) > 1 else plan.to_dict(), indent=2, ensure_ascii=False))
        return

    print(format_plan(plan, top_ops=args.top_ops))
    if commands is not None and args.commands:
        print("\n## Planned tool commands")
        for name, item in commands.to_dict().items():
            print(f"- {name}: {' '.join(item['argv'])}")
    if commands is not None and args.workflow:
        print("\n" + format_workflow(build_model_workflow(plan, commands)))
    if args.automation_flow:
        print("\n" + format_operator_optimization_flow(build_operator_optimization_flow(plan, commands)))
    if args.tool_artifacts:
        print("\n## Existing tool artifact summary")
        print(json.dumps(payload["tool_artifacts"], indent=2, ensure_ascii=False))


__all__ = [
    "OptimizationCandidate",
    "PipelinePlan",
    "ToolCommandPlan",
    "WorkflowStep",
    "analyze_model",
    "attribute_hotspots",
    "build_operator_optimization_flow",
    "build_model_workflow",
    "build_plan",
    "build_plan_from_analysis",
    "build_plan_from_artifacts",
    "build_tool_command_plan",
    "format_plan",
    "format_operator_optimization_flow",
    "format_workflow",
    "op_to_trace_summary",
    "summarize_existing_tool_artifacts",
]


if __name__ == "__main__":
    main()
