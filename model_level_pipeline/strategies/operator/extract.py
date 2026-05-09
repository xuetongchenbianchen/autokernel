"""CLI for model-level operator drilldown extraction.

The extractor consumes a model-level ``profile_report.json`` and writes a small
operator drilldown plan. It is intentionally lightweight; full-model evidence
and final acceptance stay in the model-level pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from model_level_pipeline.tools.profile import classify_kernel


def _load_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Profile report does not exist: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"Profile report must be a JSON object: {path}")
    return data


def _profile_ops(report: dict[str, Any]) -> list[dict[str, Any]]:
    ops = report.get("top_kernels") or report.get("kernels") or report.get("bottleneck_kernels") or []
    return [op for op in ops if isinstance(op, dict)]


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_operator_drilldown_plan(
    report: dict[str, Any],
    *,
    top: int,
    kernel_type: str | None = None,
    backend: str = "npu",
) -> dict[str, Any]:
    targets: list[dict[str, Any]] = []
    for op in _profile_ops(report):
        name = str(op.get("name") or op.get("kernel_name") or op.get("op") or "")
        op_type = str(op.get("op_type") or classify_kernel(name))
        if kernel_type and op_type != kernel_type:
            continue
        rank = len(targets) + 1
        targets.append(
            {
                "rank": rank,
                "file": f"workspace/operator_drilldown/kernel_{op_type}_{rank}.py",
                "op_type": op_type,
                "name": name,
                "device_time_ms": _to_float(op.get("device_time_ms") or op.get("total_device_time_ms")),
                "pct_total": _to_float(op.get("pct_total")),
                "shape_info": str(op.get("shape_info") or op.get("shape") or ""),
                "backend": backend,
            }
        )
        if len(targets) >= top:
            break

    covered = sum(item["pct_total"] or 0.0 for item in targets)
    return {
        "schema_version": 2,
        "source": "model_level_pipeline.strategies.operator.extract",
        "backend": backend,
        "total_optimization_targets": len(targets),
        "covered_device_time_pct": covered,
        "kernels_to_optimize": targets,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("workspace/profile_report.json"))
    parser.add_argument("--output", type=Path, default=Path("workspace/operator_drilldown_plan.json"))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--kernel-type")
    parser.add_argument("--backend", default="npu", choices=["auto", "npu"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = _load_report(args.report)
    plan = build_operator_drilldown_plan(report, top=args.top, kernel_type=args.kernel_type, backend=args.backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"operator_drilldown_plan: {args.output}")
    print(f"targets: {plan['total_optimization_targets']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
