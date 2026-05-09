"""Operator drilldown command builders and artifact readers.

This module owns the model-level pipeline's single-operator sub-loop metadata.
It does not call the removed root AutoKernel harness scripts; commands target
importable model_level_pipeline modules and artifact readers consume existing
JSON/log files when present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExtractCommand:
    argv: list[str]
    cwd: Path
    reads: list[Path] = field(default_factory=list)
    writes: list[Path] = field(default_factory=list)

    def shell_display(self) -> str:
        return " ".join(self.argv)


@dataclass(frozen=True)
class BenchCommand:
    argv: list[str]
    cwd: Path
    reads: list[Path] = field(default_factory=list)
    writes: list[Path] = field(default_factory=list)

    def shell_display(self) -> str:
        return " ".join(self.argv)


@dataclass(frozen=True)
class OrchestrateCommand:
    argv: list[str]
    cwd: Path
    reads: list[Path] = field(default_factory=list)
    writes: list[Path] = field(default_factory=list)

    def shell_display(self) -> str:
        return " ".join(self.argv)


@dataclass(frozen=True)
class ExtractedKernelTarget:
    rank: int
    file: str
    op_type: str
    model_shape: dict[str, int] = field(default_factory=dict)
    device_time_ms: float | None = None
    pct_total: float | None = None
    estimated_speedup_potential: str = ""


@dataclass(frozen=True)
class ExtractPlanData:
    path: Path
    kernels_to_optimize: list[ExtractedKernelTarget] = field(default_factory=list)
    total_optimization_targets: int = 0
    covered_device_time_pct: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BenchResultSummary:
    source: str = ""
    kernel_type: str = ""
    correctness: str = "UNKNOWN"
    throughput_tflops: float | None = None
    speedup_vs_pytorch: float | None = None
    pct_peak_compute: float | None = None
    pct_peak_bandwidth: float | None = None
    bench_time_seconds: float | None = None
    latency_us: float | None = None
    latency_ms: float | None = None
    bandwidth_gb_s: float | None = None
    peak_vram_mb: float | None = None
    pytorch_latency_us: float | None = None
    pytorch_latency_ms: float | None = None
    kernel_latency_us: float | None = None
    kernel_latency_ms: float | None = None
    kernel_tflops: float | None = None
    bottleneck: str = ""
    raw: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.endswith(("x", "%")):
        text = text[:-1]
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _module_command(runner: list[str] | None, module: str) -> list[str]:
    argv = list(runner or ["python"])
    argv.extend(["-m", module])
    return argv


def build_extract_command(
    *,
    repo_dir: Path,
    report: str | Path | None = None,
    top: int | None = None,
    kernel_type: str | None = None,
    backend: str = "npu",
    runner: list[str] | None = None,
) -> ExtractCommand:
    """Build the model-level operator extractor command without executing it."""

    argv = _module_command(runner, "model_level_pipeline.strategies.operator.extract")
    report_path = Path(report) if report is not None else repo_dir / "workspace" / "profile_report.json"
    if report is not None:
        argv.extend(["--report", str(report_path)])
    if top is not None:
        argv.extend(["--top", str(top)])
    if kernel_type:
        argv.extend(["--kernel-type", kernel_type])
    if backend:
        argv.extend(["--backend", backend])
    return ExtractCommand(
        argv=argv,
        cwd=repo_dir,
        reads=[report_path],
        writes=[repo_dir / "workspace" / "operator_drilldown_plan.json"],
    )


def build_bench_command(
    *,
    repo_dir: Path,
    kernel: str | None = None,
    sizes: str = "all",
    quick: bool = False,
    profile: bool = False,
    log_path: str | Path | None = None,
    runner: list[str] | None = None,
) -> BenchCommand:
    """Build the model-level operator bench command without executing it."""

    argv = _module_command(runner, "model_level_pipeline.strategies.operator.bench")
    if kernel:
        argv.extend(["--kernel", kernel])
    if sizes:
        argv.extend(["--sizes", sizes])
    if quick:
        argv.append("--quick")
    if profile:
        argv.append("--profile")

    reads = [repo_dir / "kernel.py"]
    writes: list[Path] = []
    if log_path is not None:
        log = Path(log_path)
        writes.append(log if log.is_absolute() else repo_dir / log)
    if profile:
        writes.append(repo_dir / "traces" / "operator_kernel_trace.json")
    return BenchCommand(argv=argv, cwd=repo_dir, reads=reads, writes=writes)


def build_orchestrate_next_command(*, repo_dir: Path, runner: list[str] | None = None) -> OrchestrateCommand:
    argv = _module_command(runner, "model_level_pipeline.strategies.operator.orchestrate")
    argv.append("next")
    state = repo_dir / "workspace" / "operator_drilldown_state.json"
    return OrchestrateCommand(argv=argv, cwd=repo_dir, reads=[state], writes=[state])


def build_orchestrate_record_command(
    *,
    repo_dir: Path,
    kernel_file: str = "<kernel_file>",
    metric: str = "<metric>",
    verdict: str = "keep|revert",
    description: str = "<description>",
    runner: list[str] | None = None,
) -> OrchestrateCommand:
    argv = _module_command(runner, "model_level_pipeline.strategies.operator.orchestrate")
    argv.extend(["record", kernel_file, metric, verdict, description])
    state = repo_dir / "workspace" / "operator_drilldown_state.json"
    return OrchestrateCommand(argv=argv, cwd=repo_dir, reads=[state], writes=[state])


def load_optimization_plan(path: str | Path) -> ExtractPlanData:
    """Load an operator drilldown plan without importing execution code."""

    plan_path = Path(path)
    if not plan_path.exists():
        return ExtractPlanData(path=plan_path, notes=[f"Operator drilldown plan missing: {plan_path}"])
    try:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ExtractPlanData(path=plan_path, notes=[f"Failed to parse operator drilldown plan {plan_path}: {exc}"])
    if not isinstance(data, dict):
        return ExtractPlanData(path=plan_path, notes=[f"Operator drilldown plan is not a JSON object: {plan_path}"])

    targets: list[ExtractedKernelTarget] = []
    for idx, item in enumerate(data.get("kernels_to_optimize") or [], 1):
        if not isinstance(item, dict):
            continue
        shape = item.get("model_shape") if isinstance(item.get("model_shape"), dict) else {}
        targets.append(
            ExtractedKernelTarget(
                rank=int(item.get("rank") or idx),
                file=str(item.get("file") or ""),
                op_type=str(item.get("op_type") or "unknown"),
                model_shape={str(key): int(value) for key, value in shape.items() if isinstance(value, (int, float))},
                device_time_ms=_to_float(item.get("device_time_ms")),
                pct_total=_to_float(item.get("pct_total")),
                estimated_speedup_potential=str(item.get("estimated_speedup_potential") or ""),
            )
        )

    return ExtractPlanData(
        path=plan_path,
        kernels_to_optimize=targets,
        total_optimization_targets=int(data.get("total_optimization_targets") or len(targets)),
        covered_device_time_pct=_to_float(data.get("covered_device_time_pct")),
        raw=data,
    )


def parse_bench_output(text: str, *, source: str = "") -> BenchResultSummary:
    """Parse structured ``key: value`` lines emitted by operator bench logs."""

    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key:
            raw[key] = value

    if not raw:
        return BenchResultSummary(source=source, notes=["No operator bench key-value metrics found"], raw=raw)

    return BenchResultSummary(
        source=source,
        kernel_type=raw.get("kernel_type", ""),
        correctness=raw.get("correctness", "UNKNOWN"),
        throughput_tflops=_to_float(raw.get("throughput_tflops")),
        speedup_vs_pytorch=_to_float(raw.get("speedup_vs_pytorch")),
        pct_peak_compute=_to_float(raw.get("pct_peak_compute")),
        pct_peak_bandwidth=_to_float(raw.get("pct_peak_bandwidth")),
        bench_time_seconds=_to_float(raw.get("bench_time_seconds")),
        latency_us=_to_float(raw.get("latency_us")),
        latency_ms=_to_float(raw.get("latency_ms")),
        bandwidth_gb_s=_to_float(raw.get("bandwidth_gb_s")),
        peak_vram_mb=_to_float(raw.get("peak_vram_mb")),
        pytorch_latency_us=_to_float(raw.get("pytorch_latency_us")),
        pytorch_latency_ms=_to_float(raw.get("pytorch_latency_ms")),
        kernel_latency_us=_to_float(raw.get("kernel_latency_us")),
        kernel_latency_ms=_to_float(raw.get("kernel_latency_ms")),
        kernel_tflops=_to_float(raw.get("kernel_tflops")),
        bottleneck=raw.get("bottleneck", ""),
        raw=raw,
    )


def load_bench_log(path: str | Path) -> BenchResultSummary:
    """Load and parse an operator drilldown bench log."""

    log_path = Path(path)
    if not log_path.exists():
        return BenchResultSummary(source=str(log_path), notes=[f"Operator bench log missing: {log_path}"])
    return parse_bench_output(log_path.read_text(encoding="utf-8", errors="replace"), source=str(log_path))
