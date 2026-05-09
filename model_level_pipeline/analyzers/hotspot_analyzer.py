"""Hotspot loading and aggregation for model-level optimization planning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_level_pipeline.analyzers.trace_analyzer import TraceAnalyzer
from model_level_pipeline.core.schema import (
    AnalysisReport,
    AnalysisSource,
    Direction,
    Hotspot,
    Metric,
    OpGroupStat,
    Phase,
    Scenario,
    TraceSummary,
)
from model_level_pipeline.tools.profile import load_profile_report
from model_level_pipeline.tools.run_artifacts import ModelRunArtifacts, TraceOpSummary, read_model_run_artifacts


def hotspot_severity(ratio: float) -> str:
    if ratio >= 0.20:
        return "high"
    if ratio >= 0.08:
        return "medium"
    return "low"


def op_to_trace_summary(op: Any) -> TraceOpSummary:
    return TraceOpSummary(str(op.name), float(op.duration_ms), str(op.source))


def merge_profile_report(artifacts: ModelRunArtifacts, profile_report: Path) -> ModelRunArtifacts:
    """Merge an existing model_level_pipeline profile report into per-model run evidence."""

    profile = load_profile_report(profile_report)
    return ModelRunArtifacts(
        run_dir=artifacts.run_dir,
        model_id=artifacts.model_id,
        status=artifacts.status,
        current_best_experiment=artifacts.current_best_experiment,
        metrics=artifacts.metrics,
        trace_ops=[*artifacts.trace_ops, *(op_to_trace_summary(op) for op in profile.ops)],
        notes=[*artifacts.notes, *profile.notes],
    )


def load_hotspot_artifacts(run_dir: Path, *, profile_report: Path | None = None) -> ModelRunArtifacts:
    """Load all read-only evidence used by the model-level planner."""

    artifacts = read_model_run_artifacts(run_dir)
    if profile_report is None:
        return artifacts
    # 两个来源artifacts和profile_report——maybe 优化？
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
    return merge_profile_report(artifacts, profile_report)


def group_to_hotspot(group: OpGroupStat) -> Hotspot:
    return Hotspot(
        target=group.group,
        ratio=group.ratio,
        phase=group.phase,
        ops=tuple(op.name for op in group.ops[:8]),
        severity=hotspot_severity(group.ratio),
        evidence_ops=tuple(op.name for op in group.ops[:8]),
    )


def select_hotspots(trace_summary: TraceSummary, *, min_ratio: float = 0.03) -> tuple[Hotspot, ...]:
    """Select decision-worthy hotspot targets from grouped trace/profile data."""

    hotspots = [
        group_to_hotspot(group)
        for group in trace_summary.hot_groups
        if group.ratio >= min_ratio and group.group != "small_ops"
    ]
    return tuple(sorted(hotspots, key=lambda item: item.ratio, reverse=True))


def metrics_from_artifacts(artifacts: ModelRunArtifacts) -> dict[str, Metric]:
    metrics: dict[str, Metric] = {}
    if artifacts.metrics.current_best_latency_s is not None:
        metrics["latency_s"] = Metric("latency_s", artifacts.metrics.current_best_latency_s, "s", Direction.LOWER_IS_BETTER)
    if artifacts.metrics.ttft_ms is not None:
        metrics["ttft_ms"] = Metric("ttft_ms", artifacts.metrics.ttft_ms, "ms", Direction.LOWER_IS_BETTER, phase=Phase.PREFILL)
    if artifacts.metrics.tpot_ms is not None:
        metrics["tpot_ms"] = Metric("tpot_ms", artifacts.metrics.tpot_ms, "ms", Direction.LOWER_IS_BETTER, phase=Phase.DECODE)
    if artifacts.metrics.decode_tokens_per_s is not None:
        metrics["decode_tokens_per_s"] = Metric(
            "decode_tokens_per_s",
            artifacts.metrics.decode_tokens_per_s,
            "tokens/s",
            Direction.HIGHER_IS_BETTER,
            phase=Phase.DECODE,
        )
    if artifacts.metrics.cosine_similarity is not None:
        metrics["cosine"] = Metric("cosine", artifacts.metrics.cosine_similarity, "", Direction.HIGHER_IS_BETTER)
    return metrics


def scenario_from_artifacts(artifacts: ModelRunArtifacts, scenario: Scenario | None = None) -> Scenario:
    return scenario or Scenario(model_name=artifacts.model_id)


def build_analysis_report(
    artifacts: ModelRunArtifacts,
    *,
    scenario: Scenario | None = None,
    profile_id: str | None = None,
    min_hotspot_ratio: float = 0.03,
    trace_analyzer: TraceAnalyzer | None = None,
) -> AnalysisReport:
    """Build the structured analysis object consumed by decision.py."""

    analyzer = trace_analyzer or TraceAnalyzer()
    total_ms = artifacts.metrics.current_best_latency_s * 1000.0 if artifacts.metrics.current_best_latency_s is not None else None
    trace_summary = analyzer.analyze(
        artifacts.trace_ops,
        source_id=profile_id or str(artifacts.run_dir),
        total_time_ms=total_ms,
    )
    hotspots = select_hotspots(trace_summary, min_ratio=min_hotspot_ratio)
    metrics = metrics_from_artifacts(artifacts)
    current_scenario = scenario_from_artifacts(artifacts, scenario)
    facts = set(trace_summary.facts)
    facts.add(f"model:{artifacts.model_id}")
    facts.add(f"status:{artifacts.status}")
    facts.add(f"device:{current_scenario.device}")
    facts.add(f"dtype:{current_scenario.dtype}")
    if artifacts.metrics.tpot_ms is not None:
        facts.add("metric:tpot")
    if artifacts.metrics.ttft_ms is not None:
        facts.add("metric:ttft")
    return AnalysisReport(
        profile_id=profile_id or str(artifacts.run_dir),
        scenario=current_scenario,
        metrics=metrics,
        total_latency_ms=total_ms,
        ttft_ms=artifacts.metrics.ttft_ms,
        tpot_ms=artifacts.metrics.tpot_ms,
        top_ops=trace_summary.top_ops,
        hot_groups=trace_summary.hot_groups,
        hotspots=hotspots,
        facts=frozenset(facts),
        notes=tuple(artifacts.notes),
        source=AnalysisSource(
            stage="unknown",
            run_dir=str(artifacts.run_dir),
            profile_report_path=profile_id if profile_id and profile_id != str(artifacts.run_dir) else None,
            optimization_result_path=str(artifacts.run_dir / "optimization_result.json"),
            experiments_dir=str(artifacts.run_dir / "experiments"),
        ),
    )


def analyze_hotspots(run_dir: Path, *, profile_report: Path | None = None, scenario: Scenario | None = None) -> AnalysisReport:
    """Load run/profile evidence and produce a structured AnalysisReport without bottleneck classification."""

    artifacts = load_hotspot_artifacts(run_dir, profile_report=profile_report)
    return build_analysis_report(artifacts, scenario=scenario, profile_id=str(profile_report or run_dir))
