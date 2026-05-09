"""Operator-level tool assets used by the drilldown strategy."""

from __future__ import annotations

from pathlib import Path

from model_level_pipeline.core.schema import ReusableAsset
from model_level_pipeline.strategies.operator.drilldown_tools import BenchCommand, ExtractCommand, build_bench_command, build_extract_command


def operator_tool_assets() -> tuple[ReusableAsset, ...]:
    return (
        ReusableAsset(
            "single_operator_extractor",
            "model_level_pipeline/strategies/operator/drilldown_tools.py",
            "cli_and_module",
            "operator_drilldown",
            "Plan operator extraction inside the model-level strategy tree only when evidence justifies drilldown.",
        ),
        ReusableAsset(
            "single_operator_bench",
            "model_level_pipeline/strategies/operator/drilldown_tools.py",
            "cli_and_module",
            "operator_drilldown",
            "Plan operator bench commands and parse run.log during the single-op loop.",
        ),
        ReusableAsset(
            "single_operator_orchestrator",
            "model_level_pipeline/strategies/operator/drilldown_tools.py",
            "cli",
            "operator_drilldown",
            "Plan next/record commands inside the strategy-owned single-op sub-loop.",
        ),
        ReusableAsset(
            "npu_starter_kernels",
            "kernels/npu/",
            "source_templates",
            "operator_drilldown",
            "Seed custom NPU kernel experiments for extracted op targets.",
        ),
    )


def build_operator_extract_command(
    *,
    repo_dir: Path,
    backend: str = "npu",
    top: int = 5,
    runner: list[str] | None = None,
) -> ExtractCommand:
    return build_extract_command(repo_dir=repo_dir, top=top, backend=backend, runner=runner)


def build_operator_bench_command(
    *,
    repo_dir: Path,
    runner: list[str] | None = None,
) -> BenchCommand:
    return build_bench_command(repo_dir=repo_dir, sizes="large", quick=True, log_path="run.log", runner=runner)
