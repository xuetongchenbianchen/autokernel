"""Trace-op aggregation helpers for top_ops, selected_ops, and profile reports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from model_level_pipeline.tools.run_artifacts import TraceOpSummary


@dataclass(frozen=True)
class GroupedTraceOp:
    name: str
    duration_ms: float
    sources: tuple[str, ...] = field(default_factory=tuple)
    count: int = 0

    # 还原从GroupedTraceOp对象还原回TraceOpSummary对象
    def to_trace_summary(self, *, source: str = "grouped_trace") -> TraceOpSummary:
        return TraceOpSummary(self.name, self.duration_ms, source)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def group_trace_ops(hotspots: Iterable[TraceOpSummary]) -> list[GroupedTraceOp]:
    """Aggregate duplicate trace/profile ops by name while preserving sources."""
    
    # 类型注解，访问一个尚未存在过的名字，自动给一个默认值（float的默认值是0.0，set的默认值是一个空集合，int的默认值是0），并且在访问时自动创建这个名字。
    totals: dict[str, float] = defaultdict(float)
    sources: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    for hotspot in hotspots:
        totals[hotspot.name] += float(hotspot.duration_ms)
        sources[hotspot.name].add(str(hotspot.source))
        counts[hotspot.name] += 1

    grouped = [
        GroupedTraceOp(
            name=name,
            duration_ms=round(duration_ms, 3),
            sources=tuple(sorted(sources[name])),
            count=counts[name],
        )
        for name, duration_ms in totals.items()
    ]
    return sorted(grouped, key=lambda op: op.duration_ms, reverse=True)


def grouped_trace_summaries(hotspots: Iterable[TraceOpSummary], *, source: str = "grouped_trace") -> list[TraceOpSummary]:
    """Return grouped ops in the existing TraceOpSummary shape."""
    
    return [op.to_trace_summary(source=source) for op in group_trace_ops(hotspots)]
