"""Read-only readers for per-model AutoKernel run artifacts."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelRunMetrics:
    baseline_latency_s: float | None = None
    current_best_latency_s: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    decode_tokens_per_s: float | None = None
    cosine_similarity: float | None = None
    correctness: str | None = None

    @property
    def speedup(self) -> float | None:
        if not self.baseline_latency_s or not self.current_best_latency_s:
            return None
        return self.baseline_latency_s / self.current_best_latency_s


@dataclass(frozen=True)
class TraceOpSummary:
    name: str
    duration_ms: float
    source: str


@dataclass(frozen=True)
class ModelRunArtifacts:
    """``read_model_run_artifacts`` 返回的标准化规划证据。

    数据结构形状：
        ModelRunArtifacts(
            run_dir=Path(...),                 # 输入的 run artifact 目录
            model_id="...",                    # 模型 id/slug；没有时回退到 run_dir.name
            status="...",                      # .status.json 里的 autokernel.status 或 result status
            current_best_experiment="...",     # optimization.best_experiment 或 summary best_experiment
            metrics=ModelRunMetrics(...),      # latency、TTFT/TPOT、吞吐、正确性等指标
            trace_ops=[TraceOpSummary(...)],   # top_ops_ms/selected_ops_ms 归一化后的热点 op 行
            notes=["..."],                     # 读取过程中的提示，比如缺少 trace 证据
        )
    """

    run_dir: Path
    model_id: str
    status: str
    current_best_experiment: str | None
    metrics: ModelRunMetrics
    trace_ops: list[TraceOpSummary] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def get_num(obj: dict[str, Any] | None, key: str) -> float | None:
    if not obj:
        return None
    value = obj.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse {path}: {exc}") from exc
    return data if isinstance(data, dict) else None


def _best_experiment_name(result: dict[str, Any], summary: dict[str, Any]) -> str | None:
    optimization = _as_mapping(result.get("optimization"))
    name = optimization.get("best_experiment") or summary.get("best_experiment")
    return str(name) if name else None


def _run_status(status_doc: dict[str, Any], result: dict[str, Any]) -> str:
    autokernel = _as_mapping(status_doc.get("autokernel"))
    return str(autokernel.get("status") or result.get("status") or "unknown")


def _model_run_id(run_dir: Path, result: dict[str, Any], summary: dict[str, Any], status_doc: dict[str, Any]) -> str:
    return str(
        result.get("model_id")
        or summary.get("model_id")
        or status_doc.get("model_id")
        or status_doc.get("slug")
        or run_dir.name
    )


def _model_run_metrics(result: dict[str, Any], summary: dict[str, Any], best_name: str | None) -> ModelRunMetrics:
    before = _as_mapping(result.get("before"))
    after = _as_mapping(result.get("after"))
    comparison = _as_mapping(result.get("comparison"))

    best_exp: dict[str, Any] = {}
    for exp in summary.get("experiments") or []:
        if isinstance(exp, dict) and (best_name is None or exp.get("name") == best_name):
            best_exp = exp
            if exp.get("name") == best_name:
                break

    baseline_ref = _as_mapping(summary.get("baseline_reference"))
    baseline_latency = get_num(before, "latency_s") or get_num(baseline_ref, "fresh_original_before_latency_s")
    current_latency = get_num(after, "latency_s") or get_num(best_exp, "latency_s")

    return ModelRunMetrics(
        baseline_latency_s=baseline_latency,
        current_best_latency_s=current_latency,
        ttft_ms=get_num(after, "ttft_ms") or get_num(best_exp, "ttft_ms"),
        tpot_ms=get_num(after, "tpot_ms") or get_num(best_exp, "tpot_ms"),
        decode_tokens_per_s=get_num(after, "decode_tokens_per_s") or get_num(best_exp, "decode_tokens_per_s"),
        cosine_similarity=get_num(comparison, "cosine_similarity") or get_num(best_exp, "cosine_similarity"),
        correctness=str(comparison.get("correctness") or best_exp.get("correctness") or result.get("status") or "") or None,
    )


def trace_ops_from_summary(trace_summary: dict[str, Any], *, source: str) -> list[TraceOpSummary]:
    totals: Counter[str] = Counter()
    for item in trace_summary.get("top_ops_ms") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        duration = get_num(item, "duration_ms")
        if name and duration is not None:
            totals[name] += duration

    selected = trace_summary.get("selected_ops_ms") or {}
    if isinstance(selected, dict):
        for name, value in selected.items():
            try:
                duration = float(value)
            except (TypeError, ValueError):
                continue
            totals[str(name)] = max(totals.get(str(name), 0.0), duration)

    return [TraceOpSummary(name, round(duration, 3), source) for name, duration in totals.most_common()]


def trace_ops_from_trace_file(path: Path, *, source: str | None = None) -> list[TraceOpSummary]:
    data = load_json(path)
    if not data:
        return []

    totals: Counter[str] = Counter()
    for event in data.get("traceEvents", []):
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        name = str(event.get("name") or "")
        try:
            duration_us = float(event.get("dur") or 0.0)
        except (TypeError, ValueError):
            duration_us = 0.0
        if name:
            totals[name] += duration_us / 1000.0

    label = source or str(path)
    return [TraceOpSummary(name, round(duration, 3), label) for name, duration in totals.most_common()]


def _experiment_doc(run_dir: Path, best_name: str | None) -> dict[str, Any] | None:
    exp_dir = run_dir / "experiments"
    if best_name:
        data = load_json(exp_dir / f"{best_name}.json")
        if data:
            return data
    if not exp_dir.exists():
        return None
    for path in sorted(exp_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        data = load_json(path)
        if data:
            return data
    return None


def read_model_run_artifacts(run_dir: Path) -> ModelRunArtifacts:
    """Read the per-model run directory into the ``ModelRunArtifacts`` shape above."""

    result = load_json(run_dir / "optimization_result.json") or {}
    summary = load_json(run_dir / "optimization_experiments_summary.json") or {}
    status_doc = load_json(run_dir / ".status.json") or {}
    best_name = _best_experiment_name(result, summary)

    notes: list[str] = []
    trace_ops: list[TraceOpSummary] = []
    exp_doc = _experiment_doc(run_dir, best_name)
    if exp_doc:
        trace_summary = exp_doc.get("trace_summary") or {}
        if isinstance(trace_summary, dict):
            source = str(exp_doc.get("experiment") or best_name or "experiment")
            trace_ops = trace_ops_from_summary(trace_summary, source=source)

    if not trace_ops and summary:
        for exp in summary.get("experiments") or []:
            if not isinstance(exp, dict):
                continue
            selected = exp.get("selected_ops_ms")
            if isinstance(selected, dict):
                source = str(exp.get("name") or "summary")
                rows: list[TraceOpSummary] = []
                for name, value in selected.items():
                    try:
                        rows.append(TraceOpSummary(str(name), float(value), source))
                    except (TypeError, ValueError):
                        pass
                trace_ops = rows
                break

    if not trace_ops:
        notes.append("No trace_summary/selected_ops_ms hotspots found; run or import a traced model experiment first.")

    """``read_model_run_artifacts`` 返回的标准化规划证据。

    Shape：
        ModelRunArtifacts(
            run_dir=Path(...),                 # 输入的 run artifact 目录
            model_id="...",                    # 模型 id/slug；没有时回退到 run_dir.name
            status="...",                      # .status.json 里的 autokernel.status 或 result status
            current_best_experiment="...",     # optimization.best_experiment 或 summary best_experiment
            metrics=ModelRunMetrics(...),      # latency、TTFT/TPOT、吞吐、正确性等指标
            trace_ops=[TraceOpSummary(...)],   # top_ops_ms/selected_ops_ms 归一化后的热点 op 行
            notes=["..."],                     # 读取过程中的提示，比如缺少 trace 证据
        )
    """
    return ModelRunArtifacts(
        run_dir=run_dir,
        model_id=_model_run_id(run_dir, result, summary, status_doc),
        status=_run_status(status_doc, result),
        current_best_experiment=best_name,
        metrics=_model_run_metrics(result, summary, best_name),
        trace_ops=trace_ops,
        notes=notes,
    )
