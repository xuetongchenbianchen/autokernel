"""Configured model optimization flow with optional operator-level drilldown."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from model_level_pipeline.core.schema import PipelinePlan, ReusableAsset
from model_level_pipeline.executors.experiment_runner import ToolCommandPlan
from model_level_pipeline.strategies.operator import (
    model_level_targets,
    operator_drilldown_asset_names,
    operator_drilldown_commands,
    operator_drilldown_exit_criteria,
    operator_drilldown_steps,
    operator_drilldown_targets,
    operator_tool_assets,
)


@dataclass(frozen=True)
class AutomationPhase:
    name: str
    objective: str
    reuses: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    exit_criteria: tuple[str, ...] = ()
    commands: tuple[tuple[str, ...], ...] = ()
    candidate_targets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["commands"] = [list(command) for command in self.commands]
        return data


@dataclass(frozen=True)
class OperatorOptimizationFlow:
    name: str
    model_id: str
    reusable_assets: tuple[ReusableAsset, ...] = field(default_factory=tuple)
    phases: tuple[AutomationPhase, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_id": self.model_id,
            "reusable_assets": [asset.to_dict() for asset in self.reusable_assets],
            "phases": [phase.to_dict() for phase in self.phases],
            "notes": list(self.notes),
        }


def build_reusable_assets() -> tuple[ReusableAsset, ...]:
    """List existing repo components that the model-level flow should reuse."""

    return (
        ReusableAsset(
            "run_artifact_reader",
            "model_level_pipeline/tools/run_artifacts.py",
            "python_module",
            "direct_import",
            "Read optimization_result, experiment summaries, and trace summaries from model run dirs.",
        ),
        ReusableAsset(
            "full_model_profiler",
            "model_level_pipeline/tools/profile.py",
            "cli_and_module",
            "command_plan",
            "Plan the model_level_pipeline.tools.profile CLI and read workspace/profile_report.json as top-k op evidence.",
        ),
        ReusableAsset(
            "full_model_verifier",
            "model_level_pipeline/tools/verify.py",
            "cli_and_module",
            "command_plan",
            "Plan the full-model verify command and read full-model correctness/end-to-end latency results.",
        ),
        ReusableAsset(
            "npu_full_model_optimizer",
            "optimizer/npu_model_optimizer.py",
            "cli_and_module",
            "strategy_backend",
            "Reuse existing NPU fusion, parallel-plan, communication, and eval hooks where available.",
        ),
        ReusableAsset(
            "cost_and_parallel_tuners",
            "model_level_pipeline/tuners/",
            "python_module",
            "planning_backend",
            "Reuse the local roofline cost model; add KV-cache or parallel search here only when strategy code uses it.",
        ),
        ReusableAsset(
            "strategy_registry",
            "model_level_pipeline/strategies/",
            "python_module",
            "direct_import",
            "Map trace evidence to model, graph, memory, attention, KV, parallel, communication, quantization, and serving candidates.",
        ),
    )


def build_operator_optimization_flow(plan: PipelinePlan, commands: ToolCommandPlan | None = None) -> OperatorOptimizationFlow:
    """Build a reusable automation flow for a configured model optimization run."""

    drilldown_targets = operator_drilldown_targets(plan)
    non_drilldown_targets = model_level_targets(plan)
    profile_commands: tuple[tuple[str, ...], ...] = ()
    verify_commands: tuple[tuple[str, ...], ...] = ()
    if commands is not None:
        profile_commands = (tuple(commands.profile.argv),)
        verify_commands = (tuple(commands.verify.argv),)

    phases = (
        AutomationPhase(
            name="01_collect_evidence",
            objective="Collect evidence for the user-provided model before applying configured strategies.",
            reuses=("run_artifact_reader", "full_model_profiler"),
            steps=(
                "Read provided run artifacts first when they are available.",
                "Run or plan model_level_pipeline.tools.profile only when this configured run needs fresh evidence.",
                "Aggregate top_ops, selected_ops, and profile_report ops into a single hotspot list.",
            ),
            exit_criteria=("Hotspots have op names, durations, and source labels.",),
            commands=profile_commands,
        ),
        AutomationPhase(
            name="02_classify_and_plan",
            objective="Match evidence to configured optimization strategy candidates.",
            reuses=("strategy_registry",),
            steps=(
                "Classify hotspots into memory, attention, operator, KV-cache, parallel, communication, graph, quantization, or serving targets.",
                "Keep only candidates allowed by the configured strategy list.",
                "Mark only stable op-level hotspots for strategy-owned operator drilldown.",
            ),
            exit_criteria=("Each candidate has evidence ops, a rationale, and a next action.",),
            candidate_targets=tuple(candidate.target for candidate in plan.candidates),
        ),
        AutomationPhase(
            name="03_apply_model_level_passes",
            objective="Try model-level fixes before writing or tuning custom kernels.",
            reuses=("npu_full_model_optimizer", "cost_and_parallel_tuners", "full_model_verifier"),
            steps=(
                "Prefer copy/cast cleanup, module rewrite, NPU fused attention, fused RMSNorm/SwiGLU/Rotary, KV layout fixes, or parallel planning when they match the evidence.",
                "Apply one focused model-level patch at a time.",
                "Verify full-model correctness and latency after each patch.",
                "Keep only patches that pass correctness and improve end-to-end metrics.",
            ),
            exit_criteria=("No higher-priority model-level candidate remains untested, or a remaining hotspot requires operator drilldown.",),
            commands=verify_commands,
            candidate_targets=non_drilldown_targets,
        ),
        AutomationPhase(
            name="04_operator_drilldown_loop",
            objective="Use the old single-operator AutoKernel loop only for candidates that survive model-level cleanup.",
            reuses=operator_drilldown_asset_names(),
            steps=operator_drilldown_steps(),
            exit_criteria=operator_drilldown_exit_criteria(),
            commands=operator_drilldown_commands(commands) + verify_commands,
            candidate_targets=drilldown_targets,
        ),
        AutomationPhase(
            name="05_record_and_finish",
            objective="Persist the result and finish the configured run.",
            reuses=("full_model_verifier", "run_artifact_reader"),
            steps=(
                "Record before/after metrics, correctness, trace deltas, and patch summary.",
                "Write the final verdict for this configured strategy attempt.",
                "Leave any follow-up strategy selection to an explicitly requested new run.",
            ),
            exit_criteria=("The run directory has a machine-readable result and a human-readable report for the attempted patch set.",),
        ),
    )
    return OperatorOptimizationFlow(
        name="configured_model_optimization",
        model_id=plan.model_id,
        reusable_assets=(*build_reusable_assets(), *operator_tool_assets()),
        phases=phases,
        notes=(
            "The flow keeps full-model latency and correctness as the acceptance criteria.",
            "Single-operator optimization is a sub-loop, not the top-level scheduler.",
            "The configured strategy list controls which candidates are applied; the framework does not automatically keep mining new optimization points.",
        ),
    )


def format_operator_optimization_flow(flow: OperatorOptimizationFlow) -> str:
    lines = [
        f"# Automation flow: {flow.name}",
        f"model_id: {flow.model_id}",
        "",
        "## Reusable Assets",
    ]
    for asset in flow.reusable_assets:
        lines.append(f"- `{asset.path}` [{asset.reuse_mode}]: {asset.role}")
    lines.append("")
    lines.append("## Phases")
    for phase in flow.phases:
        targets = ", ".join(phase.candidate_targets) if phase.candidate_targets else "-"
        lines.append(f"### {phase.name}")
        lines.append(f"- objective: {phase.objective}")
        lines.append(f"- targets: {targets}")
        if phase.reuses:
            lines.append(f"- reuses: {', '.join(phase.reuses)}")
        if phase.steps:
            for step in phase.steps:
                lines.append(f"- step: {step}")
        if phase.commands:
            for command in phase.commands:
                lines.append(f"- cmd: {' '.join(command)}")
        if phase.exit_criteria:
            for criterion in phase.exit_criteria:
                lines.append(f"- exit: {criterion}")
    if flow.notes:
        lines.append("")
        lines.append("## Notes")
        lines.extend(f"- {note}" for note in flow.notes)
    return "\n".join(lines)
