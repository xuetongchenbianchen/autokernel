"""Map low-level trace/profile hotspots to model-level optimization targets."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from model_level_pipeline.tools.run_artifacts import TraceOpSummary

from model_level_pipeline.analyzers.hotspot_analyzer import analyze_hotspots
from model_level_pipeline.analyzers.op_grouping_trace_analyzer import grouped_trace_summaries
from model_level_pipeline.core.schema import AnalysisReport, Bottleneck, Candidate, Hotspot, OptimizationCandidate, Phase, Scenario
from model_level_pipeline.strategies import all_candidates


def _matches(name: str, tokens: Iterable[str]) -> bool:
    lower = name.lower()
    return any(token.lower() in lower for token in tokens)


# 优化方案候选项是预定义的，包含在策略注册表中，每个候选项都定义了它匹配的热点特征（match_tokens）和相关的优化建议（rationale, suggested_action等）。BottleneckClassifier 的 classify_bottlenecks 方法会根据分析报告中的热点数据，计算出不同类型的瓶颈（如 attention_decode、copy_cast 等）的严重程度（ratio）和置信度（confidence），并将符合条件的候选项转换为 OptimizationCandidate 对象，最终返回一个按优先级排序的瓶颈列表。
def _candidate_from_registry(candidate: Candidate, evidence: list[TraceOpSummary]) -> OptimizationCandidate:
    return OptimizationCandidate(
        target=candidate.strategy_target or candidate.id,
        priority=candidate.strategy_priority,
        duration_ms=round(sum(h.duration_ms for h in evidence), 3),
        evidence_ops=sorted(evidence, key=lambda h: h.duration_ms, reverse=True)[:12],
        rationale=candidate.rationale,
        suggested_action=candidate.suggested_action,
        op_level_drilldown=candidate.op_level_drilldown,
        strategy_family=candidate.category,
        phase=candidate.strategy_phase or candidate.phase.value,
        tool_hooks=candidate.tool_hooks,
    )


def attribute_hotspots(hotspots: Iterable[TraceOpSummary], *, min_duration_ms: float = 1.0) -> list[OptimizationCandidate]:
    """Group trace/profile ops into higher-level optimization candidates."""
    
    # hot_list 是一个列表，里面装的是汇总后的标准摘要对象：
    # [
    #   TraceOpSummary(name="Conv2D", duration_ms=450.5, source="grouped_trace"),
    #   TraceOpSummary(name="Add",    duration_ms=120.2, source="grouped_trace"),
    #   ... (按耗时从大到小排序)
    # ]
    hot_list = grouped_trace_summaries(hotspots)
    candidates: list[OptimizationCandidate] = []
    for candidate in all_candidates():
        if not candidate.match_tokens or not candidate.strategy_target:
            continue
        evidence = [h for h in hot_list if h.duration_ms >= min_duration_ms and _matches(h.name, candidate.match_tokens)]
        if evidence:
            candidates.append(_candidate_from_registry(candidate, evidence))
    return sorted(candidates, key=lambda c: (c.priority, -c.duration_ms))


def _max_ratio(hotspots: Iterable[Hotspot], target: str, phase: Phase | None = None) -> float:
    values = [
        hotspot.ratio
        for hotspot in hotspots
        if hotspot.target == target and (phase is None or hotspot.phase == phase)
    ]
    return max(values) if values else 0.0


def _evidence_ops(hotspots: Iterable[Hotspot], target: str, limit: int = 6) -> tuple[str, ...]:
    ops: list[str] = []
    for hotspot in hotspots:
        if hotspot.target == target:
            ops.extend(hotspot.evidence_ops or hotspot.ops)
    return tuple(dict.fromkeys(ops[:limit]))


def _bottleneck(
    *,
    bottleneck_type: str,
    phase: Phase,
    ratio: float,
    confidence: float,
    evidence: Iterable[str],
    candidate_tags: Iterable[str],
) -> Bottleneck:
    return Bottleneck(
        type=bottleneck_type,
        phase=phase,
        severity=round(ratio, 6),
        confidence=round(confidence, 3),
        evidence=tuple(evidence),
        candidate_tags=tuple(candidate_tags),
    )


class BottleneckClassifier:
    """Rule-based MVP classifier for model-level optimization planning."""

    def classify(self, analysis: AnalysisReport) -> AnalysisReport:
        bottlenecks = self.classify_bottlenecks(analysis)
        facts = set(analysis.facts)
        facts.update(f"bottleneck:{item.type}" for item in bottlenecks)
        facts.update(f"candidate_tag:{tag}" for item in bottlenecks for tag in item.candidate_tags)
        return replace(
            analysis,
            bottlenecks=tuple(sorted(bottlenecks, key=lambda item: item.score, reverse=True)),
            facts=frozenset(facts),
        )

    def classify_bottlenecks(self, analysis: AnalysisReport) -> list[Bottleneck]:
        hotspots = analysis.hotspots
        bottlenecks: list[Bottleneck] = []

        attention_decode = _max_ratio(hotspots, "attention", Phase.DECODE)
        attention_e2e = _max_ratio(hotspots, "attention", Phase.E2E)
        attention_prefill = _max_ratio(hotspots, "attention", Phase.PREFILL)
        copy_cast = _max_ratio(hotspots, "copy_cast")
        layout = _max_ratio(hotspots, "layout_transform")
        kv_cache = _max_ratio(hotspots, "kv_cache")
        communication = _max_ratio(hotspots, "communication")
        swiglu = _max_ratio(hotspots, "swiglu")
        rmsnorm = _max_ratio(hotspots, "rmsnorm")
        rotary = _max_ratio(hotspots, "rotary")
        matmul = _max_ratio(hotspots, "matmul")
        quantization = _max_ratio(hotspots, "quantization")
        serving = _max_ratio(hotspots, "serving")

        if attention_decode >= 0.20:
            bottlenecks.append(_bottleneck(
                bottleneck_type="attention_decode",
                phase=Phase.DECODE,
                ratio=attention_decode,
                confidence=0.82,
                evidence=(f"decode attention ratio={attention_decode:.2%}", *_evidence_ops(hotspots, "attention")),
                candidate_tags=("fused_attention", "decode_path", "attention_layout"),
            ))
        elif attention_prefill >= 0.20 or attention_e2e >= 0.20:
            ratio = max(attention_prefill, attention_e2e)
            phase = Phase.PREFILL if attention_prefill >= attention_e2e else Phase.E2E
            bottlenecks.append(_bottleneck(
                bottleneck_type="attention_prefill" if phase == Phase.PREFILL else "attention",
                phase=phase,
                ratio=ratio,
                confidence=0.78,
                evidence=(f"attention ratio={ratio:.2%}", *_evidence_ops(hotspots, "attention")),
                candidate_tags=("fused_attention", "attention_layout", "graph_fusion", "torch_compile"),
            ))

        if copy_cast >= 0.08:
            bottlenecks.append(_bottleneck(
                bottleneck_type="copy_cast",
                phase=Phase.E2E,
                ratio=copy_cast,
                confidence=0.88,
                evidence=(f"copy/cast ratio={copy_cast:.2%}", *_evidence_ops(hotspots, "copy_cast")),
                candidate_tags=("copy_cast_cleanup", "dtype_policy", "layout_cleanup"),
            ))

        if layout >= 0.08:
            bottlenecks.append(_bottleneck(
                bottleneck_type="layout_transform",
                phase=Phase.E2E,
                ratio=layout,
                confidence=0.75,
                evidence=(f"layout transform ratio={layout:.2%}", *_evidence_ops(hotspots, "layout_transform")),
                candidate_tags=("layout_cleanup", "attention_layout", "graph_fusion"),
            ))

        if kv_cache >= 0.08:
            confidence = 0.78 if analysis.scenario.output_len > 1 or "decode:kv_cache_seen" in analysis.facts else 0.62
            bottlenecks.append(_bottleneck(
                bottleneck_type="kv_cache_memory",
                phase=Phase.DECODE,
                ratio=kv_cache,
                confidence=confidence,
                evidence=(f"KV cache ratio={kv_cache:.2%}", *_evidence_ops(hotspots, "kv_cache")),
                candidate_tags=("paged_cache", "cache_layout", "decode_path", "kv_cache_quant"),
            ))

        if communication >= 0.05:
            confidence = 0.82 if analysis.scenario.tp_size > 1 or "parallel:communication_seen" in analysis.facts else 0.55
            bottlenecks.append(_bottleneck(
                bottleneck_type="communication",
                phase=Phase.E2E,
                ratio=communication,
                confidence=confidence,
                evidence=(f"communication ratio={communication:.2%}", *_evidence_ops(hotspots, "communication")),
                candidate_tags=("allreduce_overlap", "allgather_overlap", "hccl_tuning", "tensor_parallel"),
            ))

        if swiglu >= 0.05:
            bottlenecks.append(_bottleneck(
                bottleneck_type="mlp_swiglu",
                phase=Phase.E2E,
                ratio=swiglu,
                confidence=0.76,
                evidence=(f"SwiGLU ratio={swiglu:.2%}", *_evidence_ops(hotspots, "swiglu")),
                candidate_tags=("fused_swiglu", "module_rewrite_mlp", "graph_fusion"),
            ))

        if rmsnorm >= 0.04:
            bottlenecks.append(_bottleneck(
                bottleneck_type="rmsnorm",
                phase=Phase.E2E,
                ratio=rmsnorm,
                confidence=0.72,
                evidence=(f"RMSNorm ratio={rmsnorm:.2%}", *_evidence_ops(hotspots, "rmsnorm")),
                candidate_tags=("fused_rmsnorm", "fused_add_rmsnorm"),
            ))

        if rotary >= 0.04:
            bottlenecks.append(_bottleneck(
                bottleneck_type="rope",
                phase=Phase.E2E,
                ratio=rotary,
                confidence=0.70,
                evidence=(f"RoPE ratio={rotary:.2%}", *_evidence_ops(hotspots, "rotary")),
                candidate_tags=("fused_rope", "rotary_cache", "attention_layout"),
            ))

        if matmul >= 0.20:
            bottlenecks.append(_bottleneck(
                bottleneck_type="op_level_kernel",
                phase=Phase.E2E,
                ratio=matmul,
                confidence=0.68,
                evidence=(f"matmul/op-level ratio={matmul:.2%}", *_evidence_ops(hotspots, "matmul")),
                candidate_tags=("custom_kernel", "op_replacement", "tensor_parallel"),
            ))

        if quantization >= 0.03:
            bottlenecks.append(_bottleneck(
                bottleneck_type="dtype_quantization",
                phase=Phase.E2E,
                ratio=quantization,
                confidence=0.58,
                evidence=(f"quant/dequant ratio={quantization:.2%}", *_evidence_ops(hotspots, "quantization")),
                candidate_tags=("dtype_policy", "weight_quant", "kv_cache_quant"),
            ))

        if serving >= 0.03 or analysis.ttft_ms is not None or analysis.tpot_ms is not None:
            ratio = max(serving, 0.03)
            evidence = [f"serving/scheduler ratio={serving:.2%}"]
            if analysis.ttft_ms is not None:
                evidence.append(f"TTFT={analysis.ttft_ms:.3f} ms")
            if analysis.tpot_ms is not None:
                evidence.append(f"TPOT={analysis.tpot_ms:.3f} ms")
            bottlenecks.append(_bottleneck(
                bottleneck_type="serving_latency",
                phase=Phase.E2E,
                ratio=ratio,
                confidence=0.52,
                evidence=tuple(evidence),
                candidate_tags=("batching", "scheduler", "ttft_tpot_policy"),
            ))

        return bottlenecks


def classify_analysis(analysis: AnalysisReport) -> AnalysisReport:
    return BottleneckClassifier().classify(analysis)


def analyze_model(run_dir: Path, *, profile_report: Path | None = None, scenario: Scenario | None = None) -> AnalysisReport:
    """Full analyzer entry: artifacts/profile -> hotspots -> bottlenecks."""

    return classify_analysis(analyze_hotspots(run_dir, profile_report=profile_report, scenario=scenario))
