"""Operator-level drilldown strategy for model-first optimization."""

from __future__ import annotations

from model_level_pipeline.core.decision import should_drilldown
from model_level_pipeline.core.schema import PipelinePlan
from model_level_pipeline.executors.experiment_runner import ToolCommandPlan
from model_level_pipeline.strategies.operator.tools import build_operator_bench_command, build_operator_extract_command
from model_level_pipeline.strategies.operator.drilldown_tools import build_orchestrate_next_command, build_orchestrate_record_command


def _command_tuple(command: list[str] | None) -> tuple[str, ...]:
    return tuple(command or ())


def operator_drilldown_asset_names() -> tuple[str, ...]:
    return (
        "single_operator_extractor",
        "single_operator_bench",
        "single_operator_orchestrator",
        "npu_starter_kernels",
    )


def operator_drilldown_targets(plan: PipelinePlan) -> tuple[str, ...]:
    return tuple(candidate.target for candidate in plan.candidates if should_drilldown(candidate))


def model_level_targets(plan: PipelinePlan) -> tuple[str, ...]:
    return tuple(candidate.target for candidate in plan.candidates if not should_drilldown(candidate))


def operator_drilldown_commands(
    commands: ToolCommandPlan | None,
    *,
    backend: str = "npu",
    top: int = 5,
) -> tuple[tuple[str, ...], ...]:
    if commands is None:
        return ()
    extract = build_operator_extract_command(repo_dir=commands.profile.cwd, backend=backend, top=top)
    bench = build_operator_bench_command(repo_dir=commands.profile.cwd)
    next_command = build_orchestrate_next_command(repo_dir=commands.profile.cwd)
    record_command = build_orchestrate_record_command(repo_dir=commands.profile.cwd)
    return (
        _command_tuple(extract.argv),
        _command_tuple(next_command.argv),
        _command_tuple(bench.argv),
        _command_tuple(record_command.argv),
    )


def operator_drilldown_steps() -> tuple[str, ...]:
    return (
        "Extract only the selected hotspot shape/op after model-level evidence confirms it is still material.",
        "Run the single-op loop through the strategy-owned drilldown commands: hypothesize, patch, bench, keep or revert.",
        "Use the strategy-owned orchestrator state to decide continue, revisit, or done inside the extracted-op scope.",
        "Do not accept a single-op speedup until the optimized path can be integrated and verified at full-model level.",
    )


def operator_drilldown_exit_criteria() -> tuple[str, ...]:
    return ("Optimized op passes operator bench evidence and the integrated model passes full-model verification with end-to-end improvement.",)
