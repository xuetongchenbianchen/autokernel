"""Shared data structures for model-level optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from model_level_pipeline.tools.run_artifacts import TraceOpSummary


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)
    return str(value)


class Direction(str, Enum):
    """
    指标优化方向枚举。

    属性:
        LOWER_IS_BETTER (str): 数值越低越好的指标方向，如 latency、memory。
        HIGHER_IS_BETTER (str): 数值越高越好的指标方向，如 throughput、accuracy。
        PASS_FAIL (str): 只关注是否通过的布尔类指标方向，如 correctness。

    功能:
        为 Metric.improvement_over 和验收逻辑提供统一的方向语义。
    """

    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"
    PASS_FAIL = "pass_fail"


class Phase(str, Enum):
    """
    模型执行阶段枚举。

    属性:
        PREFILL (str): Prefill 阶段，通常对应首轮上下文处理。
        DECODE (str): Decode 阶段，通常对应逐 token 生成。
        E2E (str): 端到端阶段，覆盖完整推理流程。

    功能:
        为指标、热点、瓶颈和候选策略标记所属执行阶段。
    """

    PREFILL = "prefill"
    DECODE = "decode"
    E2E = "e2e"


class Verdict(str, Enum):
    """
    优化实验裁决枚举。

    属性:
        KEEP (str): 接受并保留本次优化。
        REVERT (str): 回滚本次优化。
        MOVE_ON (str): 不保留当前尝试，继续尝试其他候选。
        STOP (str): 停止当前优化流程。

    功能:
        表示 apply、verify、measure、after-analysis 后的最终处理决策。
    """

    KEEP = "keep"
    REVERT = "revert"
    MOVE_ON = "move_on"
    STOP = "stop"


class ExperimentStatus(str, Enum):
    """
    实验生命周期状态枚举。

    属性:
        CREATED (str): 实验已创建但尚未运行。
        RUNNING (str): 实验正在执行。
        SUCCEEDED (str): 实验执行成功。
        FAILED (str): 实验执行失败。
        REVERTED (str): 实验已回滚。

    功能:
        为 Experiment 提供可序列化的运行状态标记。
    """

    CREATED = "created"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REVERTED = "reverted"

# 场景：正在以 BatchSize=4、运行在单张 NPU 上、处理 2048 长度输入
@dataclass(frozen=True)
class Scenario:
    """
    模型推理场景封装类。

    属性:
        model_name (str): 模型名称或模型标识。
        device (str): 执行设备，默认使用 npu。
        dtype (str): 推理数据类型，默认 float16。
        batch_size (int): 推理 batch size。
        input_len (int): 输入序列长度。
        output_len (int): 输出序列长度。
        tp_size (int): Tensor Parallel 并行规模。
        pp_size (int): Pipeline Parallel 并行规模。

    功能:
        描述一次 profile、verify 或 measure 共享的模型运行上下文。
    """

    model_name: str
    device: str = "npu"
    dtype: str = "float16"
    batch_size: int = 1
    input_len: int = 2048
    output_len: int = 1
    tp_size: int = 1
    pp_size: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Metric:
    """
    性能度量指标封装类。

    属性:
        name (str): 指标名称（如: throughput, latency）。
        value (float): 具体的数值。
        unit (str): 物理单位（如: tokens/s, ms）。
        direction (Direction): 优化方向（LOWER_IS_BETTER、HIGHER_IS_BETTER 或 PASS_FAIL）。
        phase (Phase): 所属执行阶段，默认为端到端（E2E）。
        noise (float): 测量波动/噪声阈值。

    功能:
        提供 improvement_over 方法自动根据优化方向计算两个指标间的提升比例。
    """

    name: str
    value: float
    unit: str
    direction: Direction
    phase: Phase = Phase.E2E
    noise: float = 0.0

    def improvement_over(self, before: "Metric") -> float:
        if before.value == 0:
            return 0.0
        if self.direction == Direction.LOWER_IS_BETTER:
            return (before.value - self.value) / before.value
        if self.direction == Direction.HIGHER_IS_BETTER:
            return (self.value - before.value) / before.value
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["direction"] = self.direction.value
        data["phase"] = self.phase.value
        return data


@dataclass(frozen=True)
class OpStat:
    """
    单个算子统计信息封装类。

    属性:
        name (str): 原始算子名称。
        canonical_name (str): 归一化后的算子名称，用于匹配和分组。
        phase (Phase): 算子出现的执行阶段。
        time_ms (float): 算子总耗时，单位为毫秒。
        ratio (float): 算子耗时占总耗时的比例。
        count (int): 算子调用次数。
        avg_us (float): 单次调用平均耗时，单位为微秒。
        shapes (tuple[str, ...]): 采集到的输入/输出 shape 描述。
        source (str): 统计来源标识。

    功能:
        作为 trace/profile 中 top op 的标准化记录，支撑热点归因和策略匹配。
    """

    name: str
    canonical_name: str
    phase: Phase
    time_ms: float
    ratio: float
    count: int = 1
    avg_us: float = 0.0
    shapes: tuple[str, ...] = ()
    # 感觉这个没有必要
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        return data


@dataclass(frozen=True)
class OpGroupStat:
    """
    算子分组统计信息封装类。

    属性:
        group (str): 算子分组名称，如 attention、copy/cast、norm。
        phase (Phase): 分组所属执行阶段。
        time_ms (float): 分组内算子累计耗时，单位为毫秒。
        ratio (float): 分组耗时占总耗时的比例。
        count (int): 分组内算子调用总次数。
        avg_us (float): 分组内算子平均单次耗时，单位为微秒。
        ops (tuple[OpStat, ...]): 分组下的具体算子统计。

    功能:
        聚合低层算子统计，帮助模型级 pipeline 识别热点类别。
    """

    group: str
    phase: Phase
    time_ms: float
    ratio: float
    count: int = 0
    avg_us: float = 0.0
    ops: tuple[OpStat, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "phase": self.phase.value,
            "time_ms": self.time_ms,
            "ratio": self.ratio,
            "count": self.count,
            "avg_us": self.avg_us,
            "ops": [op.to_dict() for op in self.ops],
        }


@dataclass(frozen=True)
class Hotspot:
    """
    模型级热点封装类。

    属性:
        target (str): 热点目标或优化目标名称。
        ratio (float): 热点耗时或影响占比。
        phase (Phase): 热点所属执行阶段，默认为端到端（E2E）。
        ops (tuple[str, ...]): 关联的原始算子名称。
        severity (str): 热点严重程度，如 low、medium、high。
        evidence_ops (tuple[str, ...]): 支撑该热点判断的证据算子。

    功能:
        将 trace/profile 证据抽象成可供候选策略匹配的模型级热点。
    """

    target: str
    ratio: float
    phase: Phase = Phase.E2E
    ops: tuple[str, ...] = ()
    severity: str = "low"
    evidence_ops: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        return data


@dataclass(frozen=True)
class Bottleneck:
    """
    瓶颈归因结果封装类。

    属性:
        type (str): 瓶颈类型，如 attention、kv_cache、copy_cast。
        phase (Phase): 瓶颈所属执行阶段。
        severity (float): 瓶颈严重程度分值。
        confidence (float): 归因置信度。
        evidence (tuple[str, ...]): 支撑瓶颈判断的证据说明。
        candidate_tags (tuple[str, ...]): 可匹配候选策略的标签。

    功能:
        通过 score 属性将严重程度和置信度合成为排序分数。
    """

    type: str
    phase: Phase
    severity: float
    # 置信度（为何）
    confidence: float
    evidence: tuple[str, ...] = ()
    candidate_tags: tuple[str, ...] = ()

    @property
    def score(self) -> float:
        return self.severity * self.confidence

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        data["score"] = self.score
        return data


@dataclass(frozen=True)
class TraceSummary:
    """
    Trace 汇总信息封装类。

    属性:
        source_id (str): trace 或 profile 数据来源标识。
        total_time_ms (float): trace 覆盖范围内的总耗时，单位为毫秒。
        top_ops (tuple[OpStat, ...]): 排名前列的热点算子统计。
        hot_groups (tuple[OpGroupStat, ...]): 聚合后的热点分组统计。
        facts (frozenset[str]): 从 trace 中抽取出的事实标签。

    功能:
        承载 trace 聚合结果，作为 AnalysisReport 的重要证据输入。
    """

    source_id: str
    total_time_ms: float
    top_ops: tuple[OpStat, ...] = ()
    hot_groups: tuple[OpGroupStat, ...] = ()
    facts: frozenset[str] = frozenset()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "total_time_ms": self.total_time_ms,
            "top_ops": [op.to_dict() for op in self.top_ops],
            "hot_groups": [group.to_dict() for group in self.hot_groups],
            "facts": sorted(self.facts),
        }


@dataclass(frozen=True)
class ProfileReport:
    """
    Profile 报告封装类。

    属性:
        scenario (Scenario): 本次 profile 对应的模型运行场景。
        metrics (dict[str, Metric]): profile 采集到的指标字典。
        hotspots (list[Hotspot]): profile 归纳出的热点列表。
        raw_path (str | None): 原始 profile 报告路径。

    功能:
        提供 hotspot_ratio 方法按目标和阶段查询热点占比，并支持标准化序列化。
    """

    scenario: Scenario
    metrics: dict[str, Metric]
    hotspots: list[Hotspot]
    raw_path: str | None = None

    def hotspot_ratio(self, target: str, phase: Phase | None = None) -> float:
        ratios = [
            hotspot.ratio
            for hotspot in self.hotspots
            if hotspot.target == target and (phase is None or hotspot.phase == phase)
        ]
        return max(ratios) if ratios else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.to_dict(),
            "metrics": {name: metric.to_dict() for name, metric in self.metrics.items()},
            "hotspots": [hotspot.to_dict() for hotspot in self.hotspots],
            "raw_path": self.raw_path,
        }


@dataclass(frozen=True)
class AnalysisSource:
    """
    分析输入来源封装类。

    属性:
        stage (str): 分析阶段，如 before、after 或 unknown。
        run_dir (str | None): 只读 run artifact 目录。
        profile_report_path (str | None): profile_report.json 路径。
        optimization_result_path (str | None): optimization_result.json 路径。
        experiments_dir (str | None): 实验 artifact 目录。

    功能:
        记录 AnalysisReport 的证据来源，便于 recorder 写入可追溯记录。
    """

    stage: str = "unknown"
    run_dir: str | None = None
    profile_report_path: str | None = None
    optimization_result_path: str | None = None
    experiments_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisReport:
    """
    模型级分析报告封装类。

    属性:
        profile_id (str): 分析报告或 profile 的唯一标识。
        scenario (Scenario): 分析对应的模型运行场景。
        metrics (dict[str, Metric]): 分析得到的指标集合。
        total_latency_ms (float | None): 端到端总延迟，单位为毫秒。
        ttft_ms (float | None): 首 token 延迟，单位为毫秒。
        tpot_ms (float | None): 每输出 token 延迟，单位为毫秒。
        peak_memory_gb (float | None): 峰值显存/内存占用，单位为 GB。
        top_ops (tuple[OpStat, ...]): 热点算子统计。
        hot_groups (tuple[OpGroupStat, ...]): 热点算子分组统计。
        hotspots (tuple[Hotspot, ...]): 模型级热点列表。
        bottlenecks (tuple[Bottleneck, ...]): 瓶颈归因结果。
        facts (frozenset[str]): 分析阶段提取的事实标签。
        notes (tuple[str, ...]): 分析补充说明。
        source (AnalysisSource | None): 分析输入来源。

    功能:
        作为决策层的核心输入，并可转换为 ProfileReport 兼容结构。
    """

    profile_id: str
    scenario: Scenario
    metrics: dict[str, Metric]
    total_latency_ms: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    peak_memory_gb: float | None = None
    top_ops: tuple[OpStat, ...] = ()
    hot_groups: tuple[OpGroupStat, ...] = ()
    hotspots: tuple[Hotspot, ...] = ()
    bottlenecks: tuple[Bottleneck, ...] = ()
    facts: frozenset[str] = frozenset()
    notes: tuple[str, ...] = ()
    source: AnalysisSource | None = None

    def to_profile_report(self) -> ProfileReport:
        return ProfileReport(
            scenario=self.scenario,
            metrics=self.metrics,
            hotspots=list(self.hotspots),
            raw_path=self.profile_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "scenario": self.scenario.to_dict(),
            "metrics": {name: metric.to_dict() for name, metric in self.metrics.items()},
            "total_latency_ms": self.total_latency_ms,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "peak_memory_gb": self.peak_memory_gb,
            "top_ops": [op.to_dict() for op in self.top_ops],
            "hot_groups": [group.to_dict() for group in self.hot_groups],
            "hotspots": [hotspot.to_dict() for hotspot in self.hotspots],
            "bottlenecks": [bottleneck.to_dict() for bottleneck in self.bottlenecks],
            "facts": sorted(self.facts),
            "notes": list(self.notes),
            "source": self.source.to_dict() if self.source is not None else None,
        }


@dataclass(frozen=True)
class Objective:
    """
    优化目标配置封装类。

    属性:
        primary_metric (str): 主要验收指标名称。
        min_gain (float): 接受优化所需的最小提升比例。
        max_constraints (dict[str, float]): 指标上限约束，如最大 latency。
        min_constraints (dict[str, float]): 指标下限约束，如最低 accuracy。
        max_rounds (int): 最大优化轮数。
        max_no_gain_rounds (int): 连续无收益轮数上限。

    功能:
        定义闭环优化的验收门槛和停止条件。
    """

    primary_metric: str
    min_gain: float = 0.01
    max_constraints: dict[str, float] = field(default_factory=dict)
    min_constraints: dict[str, float] = field(default_factory=dict)
    max_rounds: int = 20
    max_no_gain_rounds: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReusableAsset:
    """
    可复用资产描述类。

    属性:
        name (str): 资产名称。
        path (str): 资产路径。
        kind (str): 资产类型，如 patch、script、profile、kernel。
        reuse_mode (str): 复用方式或复用策略。
        role (str): 资产在流程中的角色。

    功能:
        描述可被策略、执行器或 recorder 引用的外部/已有资产。
    """

    name: str
    path: str
    kind: str
    reuse_mode: str
    role: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionSpec:
    """
    动作规格描述类。

    属性:
        action_id (str): 动作唯一标识，与 Candidate.action_id 对齐。
        owner (str): 动作负责模块或策略所有者。
        status (str): 动作实现状态，如 planned、implemented。
        apply_ref (str | None): apply 入口或实现引用。
        revert_ref (str | None): revert 入口或实现引用。
        verify_ref (str | None): verify 入口或实现引用。
        notes (tuple[str, ...]): 动作补充说明。

    功能:
        记录策略动作 registry 中的执行入口和实现状态。
    """

    action_id: str
    owner: str
    status: str = "planned"
    apply_ref: str | None = None
    revert_ref: str | None = None
    verify_ref: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OptimizationCandidate:
    """
    只读规划阶段优化候选封装类。

    属性:
        target (str): 优化目标名称。
        priority (int): 候选优先级，数值越小优先级越高。
        duration_ms (float): 相关热点耗时，单位为毫秒。
        evidence_ops (list[TraceOpSummary]): 支撑候选的 trace 算子证据。
        rationale (str): 推荐该候选的原因。
        suggested_action (str): 建议执行的动作说明。
        op_level_drilldown (bool): 是否建议进入单算子下钻。
        strategy_family (str): 候选所属策略族。
        phase (str): 候选对应阶段文本。
        tool_hooks (tuple[str, ...]): 可调用工具或子流程钩子。

    功能:
        为 PipelinePlan 输出轻量候选，并通过 severity 属性给出严重程度分级。
    """

    target: str
    priority: int
    duration_ms: float
    evidence_ops: list[TraceOpSummary] = field(default_factory=list)
    rationale: str = ""
    suggested_action: str = ""
    op_level_drilldown: bool = False
    strategy_family: str = ""
    phase: str = ""
    tool_hooks: tuple[str, ...] = ()

    @property
    def severity(self) -> str:
        if self.priority <= 1 or self.duration_ms >= 250:
            return "high"
        if self.priority <= 3 or self.duration_ms >= 75:
            return "medium"
        return "low"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity
        return data


@dataclass(frozen=True)
class Candidate:
    """
    策略 registry 中的标准候选封装类。

    属性:
        id (str): 候选唯一标识。
        name (str): 候选展示名称。
        category (str): 候选类别，如 memory、attention、operator。
        target (str): 具体优化目标。
        phase (Phase): 候选主要作用阶段。
        action_id (str): 分发到 ActionDispatcher 的动作标识。
        expected_local_speedup (float): 预期局部加速比。
        risk (float): 风险估计值。
        cost (float): 实施成本估计值。
        dependencies (tuple[str, ...]): 依赖的候选或能力。
        conflicts (tuple[str, ...]): 冲突的候选或能力。
        prerequisites (tuple[str, ...]): 执行前置条件。
        unlocks (tuple[str, ...]): 执行后可能解锁的后续候选。
        tags (tuple[str, ...]): 候选标签。
        match_tokens (tuple[str, ...]): 用于 evidence 匹配的 token。
        strategy_target (str): 策略层目标名称。
        strategy_priority (int): 策略层优先级。
        strategy_phase (str): 策略层阶段文本。
        rationale (str): 候选依据说明。
        suggested_action (str): 建议动作说明。
        op_level_drilldown (bool): 是否需要单算子下钻。
        tool_hooks (tuple[str, ...]): 候选关联工具钩子。

    功能:
        作为决策、组合搜索和 patch dispatch 的统一候选元数据。
    """

    id: str
    name: str
    category: str
    target: str
    phase: Phase
    action_id: str
    expected_local_speedup: float = 1.2
    risk: float = 0.2
    cost: float = 0.2
    dependencies: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    unlocks: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    match_tokens: tuple[str, ...] = ()
    strategy_target: str = ""
    strategy_priority: int = 5
    strategy_phase: str = ""
    rationale: str = ""
    suggested_action: str = ""
    op_level_drilldown: bool = False
    tool_hooks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        return data


@dataclass(frozen=True)
class Variant:
    """
    候选变体封装类。

    属性:
        id (str): 变体唯一标识。
        family (str): 变体所属策略族。
        candidate (Candidate): 变体对应的标准候选。
        score (float): 决策层计算出的排序分数。
        expected_gain (float): 预期收益比例。
        rank (int): 变体排序名次。
        reason (str): 选择或排序该变体的原因。

    功能:
        表示从 Candidate registry 派生出的有限搜索选择，并暴露 candidate_id 便捷属性。
    """

    id: str
    family: str
    candidate: Candidate
    score: float
    expected_gain: float
    rank: int = 0
    reason: str = ""

    @property
    def candidate_id(self) -> str:
        return self.candidate.id

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "candidate_id": self.candidate.id,
            "candidate": self.candidate.to_dict(),
            "score": self.score,
            "expected_gain": self.expected_gain,
            "rank": self.rank,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BeamState:
    """
    Beam 搜索状态封装类。

    属性:
        id (str): beam 状态唯一标识。
        variants (tuple[Variant, ...]): 当前组合中的候选变体。
        score (float): 当前组合的综合分数。
        expected_gain (float): 当前组合的预期收益比例。
        parent_id (str | None): 父 beam 状态标识。

    功能:
        表示决策层探索的一组候选组合，并提供 candidate_ids、variant_ids、families 便捷属性。
    """

    id: str
    variants: tuple[Variant, ...] = ()
    score: float = 0.0
    expected_gain: float = 0.0
    parent_id: str | None = None

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(variant.candidate.id for variant in self.variants)

    @property
    def variant_ids(self) -> tuple[str, ...]:
        return tuple(variant.id for variant in self.variants)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(variant.family for variant in self.variants)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "variants": [variant.to_dict() for variant in self.variants],
            "variant_ids": list(self.variant_ids),
            "candidate_ids": list(self.candidate_ids),
            "families": list(self.families),
            "score": self.score,
            "expected_gain": self.expected_gain,
            "parent_id": self.parent_id,
        }


@dataclass(frozen=True)
class CombinationPlan:
    """
    组合计划封装类。

    属性:
        id (str): 组合计划唯一标识。
        beam_state (BeamState): 组合计划对应的 beam 状态。
        rank (int): 组合排序名次。
        reason (str): 生成或选择该组合的原因。
        truncated (bool): 搜索结果是否被截断。
        rejected (tuple[dict[str, Any], ...]): 被拒绝组合或变体的原因记录。

    功能:
        保存受限 beam 组合搜索证据，并提供 variants、candidates 便捷访问属性。
    """

    id: str
    beam_state: BeamState
    rank: int = 0
    reason: str = ""
    truncated: bool = False
    rejected: tuple[dict[str, Any], ...] = ()

    @property
    def variants(self) -> tuple[Variant, ...]:
        return self.beam_state.variants

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return tuple(variant.candidate for variant in self.variants)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "beam_state": self.beam_state.to_dict(),
            "rank": self.rank,
            "reason": self.reason,
            "truncated": self.truncated,
            "rejected": [dict(item) for item in self.rejected],
        }


@dataclass(frozen=True)
class Plan:
    """
    单次优化执行计划封装类。

    属性:
        id (str): 计划唯一标识。
        candidates (tuple[Candidate, ...]): 本计划要尝试的候选集合。
        reason (str): 选择该计划的原因。
        expected_gain (float): 预期收益比例。
        expected_risk (float): 预期风险分值。
        expected_cost (float): 预期实施成本分值。
        variants (tuple[Variant, ...]): 计划包含的候选变体。
        beam_state (BeamState | None): 计划来源的 beam 状态。
        combination (CombinationPlan | None): 组合搜索计划证据。
        experiment_kind (str): 实验类型，如 candidate 或 combination。

    功能:
        作为 OptimizationPipeline apply 阶段的直接输入，描述本轮要执行的候选策略。
    """

    id: str
    candidates: tuple[Candidate, ...]
    reason: str
    expected_gain: float
    expected_risk: float
    expected_cost: float
    variants: tuple[Variant, ...] = ()
    beam_state: BeamState | None = None
    combination: CombinationPlan | None = None
    experiment_kind: str = "candidate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "reason": self.reason,
            "expected_gain": self.expected_gain,
            "expected_risk": self.expected_risk,
            "expected_cost": self.expected_cost,
            "variants": [variant.to_dict() for variant in self.variants],
            "variant_ids": [variant.id for variant in self.variants],
            "beam_state": self.beam_state.to_dict() if self.beam_state is not None else None,
            "combination": self.combination.to_dict() if self.combination is not None else None,
            "experiment_kind": self.experiment_kind,
        }


@dataclass(frozen=True)
class PipelinePlan:
    """
    只读 pipeline 规划结果封装类。

    属性:
        run_dir (str): 输入 run artifact 目录。
        model_id (str): 计划对应的模型标识。
        status (str): 当前规划状态。
        baseline_latency_s (float | None): baseline 延迟，单位为秒。
        current_best_latency_s (float | None): 当前最优延迟，单位为秒。
        current_best_experiment (str | None): 当前最优实验标识。
        speedup (float | None): 当前整体加速比。
        candidates (list[OptimizationCandidate]): 从证据中识别出的优化候选。
        notes (list[str]): 规划补充说明。

    功能:
        面向 CLI/commands 模式输出模型级优化规划摘要。
    """

    run_dir: str
    # 记录这是为哪个模型（如 Qwen, Llama）做的计划。
    model_id: str
    status: str
    baseline_latency_s: float | None
    current_best_latency_s: float | None
    current_best_experiment: str | None
    speedup: float | None
    candidates: list[OptimizationCandidate]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidates"] = [candidate.to_dict() for candidate in self.candidates]
        return data


@dataclass(frozen=True)
class ExperimentSpec:
    """
    实验规格描述类。

    属性:
        name (str): 实验名称。
        target (str): 实验目标。
        phase (str): 实验所属阶段。
        hypothesis (str): 实验假设。
        command (list[str] | None): 建议或计划执行的命令。
        writes (list[str]): 预计写入的路径列表。

    功能:
        描述一个可执行或可展示的实验计划片段。
    """

    name: str
    target: str
    phase: str
    hypothesis: str = ""
    command: list[str] | None = None
    writes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Result:
    """
    优化实验结果封装类。

    属性:
        experiment_id (str): 实验唯一标识。
        candidate_ids (tuple[str, ...]): 本次实验涉及的候选 ID。
        correctness_pass (bool): 全模型正确性是否通过。
        correctness_metrics (dict[str, Metric]): 正确性验证指标。
        before_metrics (dict[str, Metric]): 优化前性能指标。
        after_metrics (dict[str, Metric]): 优化后性能指标。
        after_metrics_valid (bool): after 指标是否有效。
        after_metrics_source (str | None): after 指标来源说明。
        error (str | None): 通用错误信息。
        measure_error (str | None): measure 阶段错误信息。
        analysis_after_error (str | None): after-analysis 阶段错误信息。
        revert_error (str | None): revert 阶段错误信息。
        failure_stage (str | None): 失败发生阶段。
        failure_scope (str | None): 失败影响范围。
        retryable (bool): 是否可重试。
        verdict (Verdict | None): 本次实验最终裁决。
        verdict_reason (str | None): 裁决原因说明。
        artifacts (dict[str, Any]): 与本次实验相关的证据和产物引用。

    功能:
        记录 apply、verify、measure、after-analysis、revert 的最终结果，并提供主指标提升计算。
    """

    experiment_id: str
    candidate_ids: tuple[str, ...]
    correctness_pass: bool
    correctness_metrics: dict[str, Metric]
    before_metrics: dict[str, Metric]
    after_metrics: dict[str, Metric]
    after_metrics_valid: bool = True
    after_metrics_source: str | None = None
    error: str | None = None
    measure_error: str | None = None
    analysis_after_error: str | None = None
    revert_error: str | None = None
    failure_stage: str | None = None
    failure_scope: str | None = None
    retryable: bool = False
    verdict: Verdict | None = None
    verdict_reason: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)

    def primary_improvement(self, metric_name: str) -> float:
        before = self.before_metrics.get(metric_name)
        after = self.after_metrics.get(metric_name)
        if before is None or after is None:
            return 0.0
        return after.improvement_over(before)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "candidate_ids": list(self.candidate_ids),
            "correctness_pass": self.correctness_pass,
            "correctness_metrics": {name: metric.to_dict() for name, metric in self.correctness_metrics.items()},
            "before_metrics": {name: metric.to_dict() for name, metric in self.before_metrics.items()},
            "after_metrics": {name: metric.to_dict() for name, metric in self.after_metrics.items()},
            "after_metrics_valid": self.after_metrics_valid,
            "after_metrics_source": self.after_metrics_source,
            "error": self.error,
            "measure_error": self.measure_error,
            "analysis_after_error": self.analysis_after_error,
            "revert_error": self.revert_error,
            "failure_stage": self.failure_stage,
            "failure_scope": self.failure_scope,
            "retryable": self.retryable,
            "verdict": self.verdict.value if self.verdict is not None else None,
            "verdict_reason": self.verdict_reason,
            "artifacts": _jsonable(self.artifacts),
        }


@dataclass
class Experiment:
    """
    优化实验运行实例封装类。

    属性:
        id (str): 实验唯一标识。
        parent_state_id (str): 父状态标识，用于串联状态机。
        plan (Plan): 本实验执行的优化计划。
        scenario (Scenario): 本实验对应的模型运行场景。
        status (ExperimentStatus): 实验当前状态。
        result (Result | None): 实验结果，未完成时为空。
        workspace (str | None): 实验工作目录。

    功能:
        将计划、场景、状态和结果绑定为一次可记录的实验实体。
    """

    id: str
    parent_state_id: str
    plan: Plan
    scenario: Scenario
    status: ExperimentStatus = ExperimentStatus.CREATED
    result: Result | None = None
    workspace: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_state_id": self.parent_state_id,
            "plan": self.plan.to_dict(),
            "scenario": self.scenario.to_dict(),
            "status": self.status.value,
            "result": self.result.to_dict() if self.result is not None else None,
            "workspace": self.workspace,
        }


@dataclass(frozen=True)
class WorkflowStep:
    """
    工作流步骤描述类。

    属性:
        phase (str): 工作流阶段名称。
        name (str): 步骤名称。
        target (str): 步骤目标。
        rationale (str): 执行该步骤的原因。
        command (list[str] | None): 建议执行命令。
        execute_by_default (bool): 是否默认执行。
        reads (list[str]): 该步骤读取的路径或资产。
        writes (list[str]): 该步骤写入的路径或资产。

    功能:
        描述 pipeline CLI 或报告中可展示的流程步骤和读写边界。
    """

    phase: str
    name: str
    target: str
    rationale: str
    command: list[str] | None = None
    execute_by_default: bool = False
    reads: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
