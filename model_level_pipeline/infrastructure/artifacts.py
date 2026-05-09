"""Artifact readers for model-level pipeline status views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_level_pipeline.strategies.operator.drilldown_tools import load_bench_log, load_optimization_plan
from model_level_pipeline.tools.verify import load_verification_json


def summarize_existing_tool_artifacts(repo_dir: Path) -> dict[str, Any]:
    """Read existing verify/operator-drilldown outputs, if present, for a model-level status view."""

    verification = load_verification_json(repo_dir / "workspace" / "verification_result.json")
    extract_plan = load_optimization_plan(repo_dir / "workspace" / "operator_drilldown_plan.json")
    bench = load_bench_log(repo_dir / "run.log")
    return {
        "verification": {
            "correctness": verification.correctness,
            "speedup": verification.end_to_end_speedup,
            "optimized_latency_ms": verification.optimized_latency_ms,
            "notes": verification.notes,
        },
        "extract": {
            "targets": len(extract_plan.kernels_to_optimize),
            "covered_device_time_pct": extract_plan.covered_device_time_pct,
            "notes": extract_plan.notes,
        },
        "bench": {
            "kernel_type": bench.kernel_type,
            "correctness": bench.correctness,
            "speedup_vs_pytorch": bench.speedup_vs_pytorch,
            "notes": bench.notes,
        },
    }
