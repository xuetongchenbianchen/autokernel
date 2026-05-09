"""Trace normalization, phase tagging, and op grouping."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from model_level_pipeline.core.schema import OpGroupStat, OpStat, Phase, TraceSummary
from model_level_pipeline.tools.run_artifacts import TraceOpSummary


@dataclass(frozen=True)
class TraceAnalyzerConfig:
    small_op_ms: float = 1.0


_GROUP_TOKENS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("communication", ("allreduce", "all_reduce", "allgather", "all_gather", "reduce_scatter", "hccl", "hcom", "communication")),
    ("copy_cast", ("aten::to", "aten::_to_copy", "aten::copy_", "aclnncast", "dtype_cast", "memcpy", "inplacecopy")),
    ("kv_cache", ("kv_cache", "past_key", "past_value", "key_cache", "value_cache", "index_select", "index_copy", "gather", "scatter")),
    ("attention", ("scaled_dot_product_attention", "npu_fusion_attention", "flash_attention", "flashattentionscore", "attention", "softmax")),
    ("rmsnorm", ("npu_rms_norm", "rms_norm", "rmsnorm", "powtensorscalar", "aten::pow", "aclnnpow", "aten::mean", "aclnnmean", "aten::rsqrt", "aclnnrsqrt")),
    ("swiglu", ("npu_swiglu", "fused_mlp", "swiglu", "aten::silu", "aclnnsilu", "silu", "swish")),
    ("rotary", ("npu_rotary_mul", "rotary", "rope", "repeatinterleave")),
    ("layout_transform", ("contiguous", "transpose", "permute", "reshape", "view", "as_strided", "clone")),
    ("matmul", ("aten::linear", "aten::matmul", "aten::bmm", "addmm", "aclnnmatmul", "gemm")),
    ("quantization", ("int8", "int4", "quant", "dequant", "fake_quant")),
    ("serving", ("ttft", "tpot", "batch", "scheduler", "queue", "prefill", "decode")),
)


def canonicalize_op_name(name: str) -> str:
    lower = name.lower()
    for group, tokens in _GROUP_TOKENS:
        if any(token in lower for token in tokens):
            return group
    return "small_ops"


def infer_phase(name: str, source: str = "") -> Phase:
    text = f"{name} {source}".lower()
    if "prefill" in text or "ttft" in text:
        return Phase.PREFILL
    if "decode" in text or "tpot" in text or "kv_cache" in text or "past_key" in text or "past_value" in text:
        return Phase.DECODE
    return Phase.E2E


def trace_op_to_stat(op: TraceOpSummary | Any, *, total_time_ms: float | None = None) -> OpStat:
    name = str(getattr(op, "name", ""))
    source = str(getattr(op, "source", ""))
    time_ms = float(getattr(op, "duration_ms", 0.0))
    count = int(getattr(op, "call_count", 1) or 1)
    avg_us = float(getattr(op, "avg_time_us", 0.0) or ((time_ms * 1000.0 / count) if count else 0.0))
    shape = str(getattr(op, "shape_info", "") or getattr(op, "shape", "") or "")
    total = total_time_ms if total_time_ms is not None else time_ms
    ratio = time_ms / total if total > 0 else 0.0
    return OpStat(
        name=name,
        canonical_name=canonicalize_op_name(name),
        phase=infer_phase(name, source),
        time_ms=round(time_ms, 3),
        ratio=round(ratio, 6),
        count=count,
        avg_us=round(avg_us, 3),
        shapes=(shape,) if shape else (),
        source=source,
    )


def group_op_stats(ops: Iterable[OpStat], *, total_time_ms: float) -> tuple[OpGroupStat, ...]:
    buckets: dict[tuple[str, Phase], list[OpStat]] = defaultdict(list)
    for op in ops:
        buckets[(op.canonical_name, op.phase)].append(op)

    groups: list[OpGroupStat] = []
    for (group_name, phase), group_ops in buckets.items():
        time_ms = sum(op.time_ms for op in group_ops)
        count = sum(op.count for op in group_ops)
        avg_us = (time_ms * 1000.0 / count) if count else 0.0
        groups.append(
            OpGroupStat(
                group=group_name,
                phase=phase,
                time_ms=round(time_ms, 3),
                ratio=round(time_ms / total_time_ms, 6) if total_time_ms > 0 else 0.0,
                count=count,
                avg_us=round(avg_us, 3),
                ops=tuple(sorted(group_ops, key=lambda item: item.time_ms, reverse=True)),
            )
        )

    return tuple(sorted(groups, key=lambda item: item.ratio, reverse=True))


class TraceAnalyzer:
    """Convert raw trace/profile rows into TraceSummary."""

    def __init__(self, config: TraceAnalyzerConfig | None = None):
        self.config = config or TraceAnalyzerConfig()

    def analyze(
        self,
        ops: Iterable[TraceOpSummary | Any],
        *,
        source_id: str = "trace",
        total_time_ms: float | None = None,
    ) -> TraceSummary:
        materialized = list(ops)
        inferred_total = total_time_ms if total_time_ms is not None else sum(float(getattr(op, "duration_ms", 0.0)) for op in materialized)
        top_ops = tuple(
            sorted(
                (trace_op_to_stat(op, total_time_ms=inferred_total) for op in materialized),
                key=lambda item: item.time_ms,
                reverse=True,
            )
        )
        hot_groups = group_op_stats(top_ops, total_time_ms=inferred_total)
        facts = self._facts(top_ops, hot_groups)
        return TraceSummary(
            source_id=source_id,
            total_time_ms=round(inferred_total, 3),
            top_ops=top_ops,
            hot_groups=hot_groups,
            facts=frozenset(facts),
        )

    def _facts(self, top_ops: tuple[OpStat, ...], hot_groups: tuple[OpGroupStat, ...]) -> set[str]:
        facts: set[str] = set()
        if any(op.phase == Phase.PREFILL for op in top_ops):
            facts.add("phase:prefill_seen")
        if any(op.phase == Phase.DECODE for op in top_ops):
            facts.add("phase:decode_seen")
        if any(group.group == "communication" and group.ratio >= 0.05 for group in hot_groups):
            facts.add("parallel:communication_seen")
        if any(group.group == "kv_cache" for group in hot_groups):
            facts.add("decode:kv_cache_seen")
        if any(group.group == "copy_cast" and group.ratio >= 0.05 for group in hot_groups):
            facts.add("memory:copy_cast_seen")
        return facts
