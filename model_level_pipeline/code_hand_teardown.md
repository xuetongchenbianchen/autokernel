# model_level_pipeline 代码手撕记录

> 读法按用户指定主线执行：先 schema，再 analyzers，再 strategy registry/action registry，再 decision，再 pipeline，再 executors，再 recorder，最后 profile 和 real_session_runner。  
> 这里的“一句一句”按 Python 语义语句拆：导入、类、字段、函数、分支、关键赋值、返回值逐句解释；纯空行、长字符串常量、候选 registry 的重复字段按结构合并，不机械复刻源码。

## 0. 主线心智模型

```text
run artifacts / profile / trace
  -> AnalysisReport
  -> Candidate registry
  -> DecisionEngine chooses Plan
  -> ActionDispatcher applies Candidate.action_id
  -> verify correctness
  -> measure / after_analysis
  -> judge KEEP / MOVE_ON / REVERT
  -> recorder writes evidence
```

一句话版：这套代码不是“看到某个算子慢就直接改算子”，而是先把运行证据归一成 `AnalysisReport`，再从统一的 `Candidate` 注册表里选一个可执行计划，执行一个明确 patch，最后用全模型 correctness 和端到端指标决定保留还是回滚。

## 1. `core/schema.py`: 全部数据结构

### 1.1 模块头和 `_jsonable`

- `"""Shared data structures for model-level optimization."""`：说明这个文件只放共享数据结构，不承载执行逻辑。
- `from __future__ import annotations`：延迟类型注解求值，让类里能引用之后才定义的类型，也减少运行时导入问题。
- `from dataclasses import asdict, dataclass, field`：引入 dataclass 能力，`asdict` 用于转 JSON 前的 dict 化，`field(default_factory=...)` 用于安全创建列表/字典默认值。
- `from enum import Enum`：引入枚举基类，后面的方向、阶段、裁决、实验状态都用枚举表达。
- `from pathlib import Path`：路径字段可以直接是 `Path`，序列化时再转字符串。
- `from typing import Any`：为任意结构的 artifact、metadata、metrics 做宽类型兜底。
- `from model_level_pipeline.tools.run_artifacts import TraceOpSummary`：把老式 run artifact 里的 trace 摘要类型引入 schema，给只读规划候选使用。
- `def _jsonable(value: Any) -> Any:`：定义内部序列化兜底函数，把复杂对象转成 JSON 友好的值。
- `if value is None or isinstance(value, (str, int, float, bool)):`：基础 JSON 类型原样返回。
- `if isinstance(value, Enum): return value.value`：枚举转成它的字符串值，避免 JSON 里出现 Python Enum 对象。
- `if isinstance(value, Path): return str(value)`：路径转字符串，保证可落盘。
- `if hasattr(value, "to_dict") and callable(value.to_dict):`：如果对象自己定义了 `to_dict()`，优先尊重对象自己的序列化逻辑。
- `return _jsonable(value.to_dict())`：`to_dict()` 的结果可能还含有 Path/Enum，所以递归清洗。
- `if isinstance(value, dict):`：字典需要逐项处理。
- `return {str(key): _jsonable(item) for key, item in value.items()}`：JSON key 强制转字符串，value 继续清洗。
- `if isinstance(value, (list, tuple)):`：列表和元组都转成 JSON list。
- `if isinstance(value, (set, frozenset)):`：集合无序，序列化前排序，保证输出稳定。
- `return str(value)`：所有未知对象最后转字符串，避免 recorder 因不可序列化中断。

### 1.2 基础枚举

- `class Direction(str, Enum):`：定义指标方向枚举，同时继承 `str`，让枚举值天然是字符串语义。
- `LOWER_IS_BETTER = "lower_is_better"`：延迟、内存这类越低越好的指标用这个方向。
- `HIGHER_IS_BETTER = "higher_is_better"`：吞吐、准确率、cosine 这类越高越好的指标用这个方向。
- `PASS_FAIL = "pass_fail"`：布尔通过类指标用这个方向，当前提升计算里返回 0。
- `class Phase(str, Enum):`：定义模型执行阶段枚举。
- `PREFILL = "prefill"`：首轮上下文阶段。
- `DECODE = "decode"`：逐 token 生成阶段。
- `E2E = "e2e"`：端到端总流程阶段。
- `class Verdict(str, Enum):`：定义一次 patch 实验的裁决。
- `KEEP = "keep"`：验证和性能收益过关，保留 patch。
- `REVERT = "revert"`：正确性失败、指标退化或基础设施失败，需要回滚。
- `MOVE_ON = "move_on"`：没有达到收益阈值但不一定是严重失败，标记试过然后换下一个候选。
- `STOP = "stop"`：停止闭环。
- `class ExperimentStatus(str, Enum):`：定义实验生命周期状态。
- `CREATED/RUNNING/SUCCEEDED/FAILED/REVERTED`：分别表示创建、运行中、运行成功、运行失败、已回滚，主要供 recorder 输出。

### 1.3 运行场景和指标

- `@dataclass(frozen=True)`：把 `Scenario` 做成不可变值对象，防止运行场景被中途改写。
- `class Scenario:`：描述一次 profile/verify/measure 的模型运行上下文。
- `model_name: str`：模型名或模型 ID，是场景的主标识。
- `device: str = "npu"`：默认设备是 Ascend NPU。
- `dtype: str = "float16"`：默认推理数据类型是 FP16。
- `batch_size/input_len/output_len`：描述输入输出形状，给分析和 session slug 使用。
- `tp_size/pp_size`：记录 tensor parallel 和 pipeline parallel 规模，给通信/并行判断使用。
- `def to_dict(self)`：把场景直接 `asdict()`，因为字段都是简单值。

- `@dataclass(frozen=True)`：把 `Metric` 做成不可变指标对象。
- `class Metric:`：统一表示性能、正确性或资源指标。
- `name/value/unit`：分别记录指标名、数值和单位。
- `direction: Direction`：决定收益计算方向。
- `phase: Phase = Phase.E2E`：默认指标属于端到端阶段。
- `noise: float = 0.0`：记录测量噪声，验收时可把阈值抬高。
- `def improvement_over(self, before: "Metric") -> float:`：计算当前指标相对 before 的收益比例。
- `if before.value == 0: return 0.0`：防止除零，零基线无法计算收益。
- `if self.direction == Direction.LOWER_IS_BETTER:`：越低越好时，收益是 `(before - after) / before`。
- `if self.direction == Direction.HIGHER_IS_BETTER:`：越高越好时，收益是 `(after - before) / before`。
- `return 0.0`：PASS_FAIL 或未知方向不计算连续收益。
- `def to_dict(self)`：序列化指标。
- `data = asdict(self)`：先展开字段。
- `data["direction"] = self.direction.value`：枚举转字符串。
- `data["phase"] = self.phase.value`：阶段枚举转字符串。

### 1.4 算子、分组、热点、瓶颈

- `class OpStat:`：表示归一化后的单个算子统计。
- `name`：原始算子名。
- `canonical_name`：归一化组名，例如 attention、copy_cast、rmsnorm。
- `phase`：该算子属于 prefill、decode 还是 e2e。
- `time_ms`：算子累计耗时。
- `ratio`：算子耗时占总时间比例。
- `count`：调用次数。
- `avg_us`：单次平均耗时。
- `shapes`：采集到的形状信息。
- `source`：数据来自哪个 trace/profile 文件或实验。
- `to_dict()`：把 `phase` 转字符串，其他字段直接展开。

- `class OpGroupStat:`：表示一组算子的聚合结果。
- `group`：组名，例如 communication、copy_cast、attention。
- `phase`：分组所属阶段。
- `time_ms/ratio/count/avg_us`：该组总耗时、占比、调用总数和平均耗时。
- `ops`：组内具体 `OpStat` 列表，排序后保留证据。
- `to_dict()`：显式展开字段，并把 `ops` 每个元素调用 `op.to_dict()`。

- `class Hotspot:`：把低层 op group 抽象成模型级热点。
- `target`：热点目标名，通常等于 group 名或优化目标名。
- `ratio`：热点占比。
- `phase`：热点阶段，默认 e2e。
- `ops`：关联原始算子名。
- `severity`：low/medium/high 文本严重度。
- `evidence_ops`：支持该热点判断的证据算子。
- `to_dict()`：展开字段并把阶段转字符串。

- `class Bottleneck:`：表示规则分类后的瓶颈归因。
- `type`：瓶颈类型，比如 `copy_cast`、`attention_decode`。
- `phase`：瓶颈阶段。
- `severity`：严重程度分值，通常来自热点 ratio。
- `confidence`：规则归因置信度。
- `evidence`：人能读懂的证据短句。
- `candidate_tags`：可匹配 `Candidate.tags` 的标签。
- `score` property：用 `severity * confidence` 给瓶颈排序。
- `to_dict()`：展开字段，附加 `score`，阶段转字符串。

### 1.5 Trace、Profile、Analysis

- `class TraceSummary:`：承载 trace 聚合结果。
- `source_id`：trace/profile 来源标识。
- `total_time_ms`：总时间。
- `top_ops`：排序后的热点算子。
- `hot_groups`：按 canonical group 聚合后的热点。
- `facts`：从 trace 中抽出来的事实标签，例如 `memory:copy_cast_seen`。
- `to_dict()`：把 ops、groups、facts 都转成稳定 JSON。

- `class ProfileReport:`：旧决策接口使用的 profile 结构。
- `scenario`：场景。
- `metrics`：指标字典。
- `hotspots`：热点列表。
- `raw_path`：原始 profile 路径。
- `hotspot_ratio(target, phase)`：按目标和可选阶段查最大热点占比。
- `ratios = [...]`：遍历热点，只保留 target 相同且 phase 匹配的 ratio。
- `return max(ratios) if ratios else 0.0`：有匹配取最大，没有匹配返回 0。
- `to_dict()`：场景、指标、热点分别调用自己的 `to_dict()`。

- `class AnalysisSource:`：记录分析输入来源。
- `stage`：before/after/unknown。
- `run_dir`：只读 run artifact 目录。
- `profile_report_path`：额外 profile report。
- `optimization_result_path`：run artifact 中的 optimization_result。
- `experiments_dir`：run artifact 中的 experiments 目录。
- `to_dict()`：直接 `asdict()`，供 recorder 写来源证据。

- `class AnalysisReport:`：决策层最核心输入。
- `profile_id`：本次分析的 ID 或来源路径。
- `scenario`：模型运行场景。
- `metrics`：当前性能/正确性指标。
- `total_latency_ms/ttft_ms/tpot_ms/peak_memory_gb`：常用端到端和服务指标。
- `top_ops/hot_groups/hotspots/bottlenecks`：从底层到模型级的证据链。
- `facts`：可被决策器用来加分或满足 prerequisite 的事实集合。
- `notes`：分析过程说明。
- `source`：证据来源。
- `to_profile_report()`：把新 `AnalysisReport` 转成旧 `ProfileReport`，兼容老的 scoring 接口。
- `to_dict()`：把所有 evidence、metrics、source 转成 recorder 可写 JSON。

### 1.6 目标、动作、候选、变体、组合

- `class Objective:`：定义闭环优化的验收目标。
- `primary_metric`：主验收指标，例如 latency_s。
- `min_gain`：保留 patch 所需最小收益。
- `max_constraints/min_constraints`：额外上限/下限约束。
- `max_rounds/max_no_gain_rounds`：控制闭环最多尝试多少轮、连续无收益多少轮停止。
- `to_dict()`：直接展开。

- `class ReusableAsset:`：描述可复用外部资产，如 patch、script、profile、kernel。
- `class ActionSpec:`：描述 action registry 里的动作实现状态和入口。
- `action_id`：必须和 `Candidate.action_id` 对齐。
- `owner`：动作归属模块。
- `status`：planned 或 implemented。
- `apply_ref/revert_ref/verify_ref`：实现位置说明，不直接执行。
- `notes`：补充说明。

- `class OptimizationCandidate:`：只读 CLI 规划使用的轻量候选。
- `target/priority/duration_ms`：目标、优先级、证据耗时。
- `evidence_ops`：来自 `TraceOpSummary` 的证据列表。
- `rationale/suggested_action`：解释为什么优化、建议怎么改。
- `op_level_drilldown`：是否需要进入单算子下钻。
- `strategy_family/phase/tool_hooks`：策略族、阶段、可调用工具。
- `severity` property：用 priority 和 duration_ms 粗分 high/medium/low。
- `to_dict()`：输出时附加 severity。

- `class Candidate:`：真正的策略 registry 元数据，是新主线统一候选。
- `id/name/category/target/phase/action_id`：唯一 ID、展示名、策略族、目标、阶段、分发动作 ID。
- `expected_local_speedup`：局部预期加速比，用 Amdahl 风格估端到端收益。
- `risk/cost`：风险和实施成本，参与打分惩罚。
- `dependencies/conflicts/prerequisites/unlocks`：依赖、冲突、前置事实和解锁关系。
- `tags/match_tokens`：用于和 bottleneck tag、trace op 名匹配。
- `strategy_target/strategy_priority/strategy_phase`：给只读规划输出使用。
- `rationale/suggested_action/op_level_drilldown/tool_hooks`：人类解释、动作建议、下钻标记、工具入口。
- `to_dict()`：展开字段并把 `phase` 转字符串。

- `class Variant:`：表示一个候选在某个 family 下的排序结果。
- `family`：组合搜索时避免同 family 重复选择。
- `candidate`：对应原始 Candidate。
- `score/expected_gain/rank/reason`：决策器生成的分数、预期收益、名次和原因。
- `candidate_id` property：便捷返回 `candidate.id`。
- `to_dict()`：输出 variant 和内嵌 candidate 的完整证据。

- `class BeamState:`：组合搜索中的一个 beam 状态。
- `variants`：当前组合里的变体。
- `score`：组合分数累加。
- `expected_gain`：组合收益按独立收益公式合成。
- `parent_id`：父 beam ID。
- `candidate_ids/variant_ids/families`：从 variants 派生出的便捷 tuple。
- `to_dict()`：把组合状态完整落盘。

- `class CombinationPlan:`：把一个 beam state 包成可记录的组合计划。
- `variants` property：直接返回 beam 中的 variants。
- `candidates` property：从 variants 中取出 candidates。
- `to_dict()`：输出 beam、rank、reason、truncated、rejected。

- `class Plan:`：`OptimizationPipeline.apply_fn()` 的直接输入。
- `id`：计划 ID。
- `candidates`：本轮要执行的候选集合。
- `reason`：为什么选这个计划。
- `expected_gain/risk/cost`：预期收益、风险、成本。
- `variants/beam_state/combination`：如果来自 variant/beam 搜索，保留搜索证据。
- `experiment_kind`：candidate、variant 或 combination。
- `to_dict()`：把候选、变体、beam、组合全量序列化。

### 1.7 只读规划、实验和结果

- `class PipelinePlan:`：CLI 只读规划输出，不一定执行 patch。
- `run_dir/model_id/status`：输入证据目录、模型 ID、run 状态。
- `baseline_latency_s/current_best_latency_s/current_best_experiment/speedup`：历史 run 指标摘要。
- `candidates`：从 trace 归因出的 `OptimizationCandidate`。
- `notes`：读 artifact 时生成的说明。
- `to_dict()`：候选逐个调用 `to_dict()`。

- `class ExperimentSpec:`：描述一个可展示或可执行的实验片段。
- `name/target/phase/hypothesis/command/writes`：实验名、目标、阶段、假设、命令和写入路径。

- `class Result:`：一次优化实验的最终结果对象。
- `experiment_id/candidate_ids`：关联实验和候选。
- `correctness_pass/correctness_metrics`：正确性是否通过及指标。
- `before_metrics/after_metrics`：patch 前后指标。
- `after_metrics_valid/after_metrics_source`：after 指标是否可信及来源。
- `error/measure_error/analysis_after_error/revert_error`：不同失败阶段的错误。
- `failure_stage/failure_scope/retryable`：失败阶段、影响范围、是否可重试。
- `verdict/verdict_reason`：最终 KEEP/REVERT/MOVE_ON 和原因。
- `artifacts`：apply handle、analysis source、verification command 等证据。
- `primary_improvement(metric_name)`：从 before/after metrics 里找主指标并计算收益。
- `if before is None or after is None: return 0.0`：缺指标时收益视为 0。
- `return after.improvement_over(before)`：真正收益计算委托给 Metric。
- `to_dict()`：把所有指标、枚举、artifacts 转成 JSON。

- `class Experiment:`：把计划、场景、状态、结果绑定成一次实验。
- `id/parent_state_id/plan/scenario/status/result/workspace`：描述实验身份、父状态、执行计划、运行场景、生命周期、结果和工作目录。
- `to_dict()`：把 plan/scenario/result 都转成 dict。

- `class WorkflowStep:`：给 CLI/report 展示的流程步骤。
- `phase/name/target/rationale/command/execute_by_default/reads/writes`：记录步骤阶段、名称、目标、原因、命令、是否默认执行、读写路径。

## 2. `analyzers`: run/profile/trace 如何变成 `AnalysisReport`

### 2.1 `tools/run_artifacts.py`: 只读 run 目录读取

- `ModelRunMetrics`：保存历史 run 的 baseline/current latency、TTFT、TPOT、吞吐、cosine、correctness。
- `speedup` property：如果 baseline 或 current 缺失则返回 None，否则返回 baseline/current。
- `TraceOpSummary`：老式 trace 证据的最小形态，只有 `name/duration_ms/source`。
- `ModelRunArtifacts`：把一个 run_dir 读成模型 ID、状态、最优实验、指标、trace ops 和 notes。
- `_as_mapping(value)`：非 dict 输入转空 dict，避免 `.get()` 崩。
- `get_num(obj, key)`：从 dict 里取数并转 float，失败返回 None。
- `load_json(path)`：文件不存在返回 None，JSON 解析失败抛 ValueError，非对象 JSON 返回 None。
- `_best_experiment_name(result, summary)`：优先从 `optimization.best_experiment` 取最优实验名，再从 summary 取。
- `_run_status(status_doc, result)`：优先读 `.status.json` 里的 `autokernel.status`，再读 result.status。
- `_model_run_id(...)`：从 result、summary、status 或目录名推导模型 ID。
- `_model_run_metrics(...)`：组合 result、summary 和 best experiment，提取 baseline/current/TTFT/TPOT/cosine。
- `trace_ops_from_summary(trace_summary, source)`：从 `top_ops_ms` 和 `selected_ops_ms` 里抽取算子耗时。
- `totals: Counter[str] = Counter()`：同名 op 耗时累加。
- `selected_ops_ms` 分支：如果 selected 里有同名值，用 `max` 保留较大证据。
- `trace_ops_from_trace_file(path)`：读 Chrome trace 的 `traceEvents`，把 `ph == "X"` 的事件 dur 从 us 累加成 ms。
- `_experiment_doc(run_dir, best_name)`：优先读最优实验 JSON，找不到就读最新实验 JSON。
- `read_model_run_artifacts(run_dir)`：主入口，把 `optimization_result.json`、summary、status、experiment trace 汇成 `ModelRunArtifacts`。
- `if not trace_ops: notes.append(...)`：没有 trace 证据时明确记录提示，后续 plan 会把它带出去。

### 2.2 `analyzers/trace_analyzer.py`: 原始 op 归一化

- `TraceAnalyzerConfig.small_op_ms = 1.0`：配置小算子阈值，当前代码保留但没有强使用。
- `_GROUP_TOKENS`：定义 op 名 token 到 canonical group 的映射。
- `canonicalize_op_name(name)`：把 op 名转小写后按 token 匹配 group。
- `return "small_ops"`：没有命中任何组时归到 small_ops。
- `infer_phase(name, source)`：从 op 名和 source 文本中推断 prefill/decode/e2e。
- `"prefill" or "ttft"`：命中则认为是 PREFILL。
- `"decode" or "tpot" or "kv_cache" ...`：命中则认为是 DECODE。
- `trace_op_to_stat(op, total_time_ms=None)`：把 `TraceOpSummary` 或类似对象转 `OpStat`。
- `getattr(op, "...", default)`：兼容不同来源对象，不强依赖具体类。
- `avg_us = ...`：优先读原始 avg，否则用 `time_ms * 1000 / count` 算。
- `ratio = time_ms / total`：计算占比，总时间为 0 则占比 0。
- `round(...)`：输出保留稳定小数，减少 JSON 噪声。
- `group_op_stats(ops, total_time_ms)`：按 `(canonical_name, phase)` 聚合 `OpStat`。
- `buckets[(op.canonical_name, op.phase)].append(op)`：同组同阶段放一个桶。
- `time_ms/count/avg_us`：桶内求和再算平均。
- `ops=tuple(sorted(...))`：组内 op 按耗时降序，便于证据展示。
- `return tuple(sorted(groups, key=lambda item: item.ratio, reverse=True))`：热点组按占比降序输出。
- `TraceAnalyzer.__init__`：没有传配置就创建默认配置。
- `TraceAnalyzer.analyze(...)`：完整转换入口。
- `materialized = list(ops)`：先实体化 iterable，避免生成器被消费多次。
- `inferred_total = total_time_ms or sum(duration_ms)`：总时间优先用外部端到端 latency，否则用 op 耗时和。
- `top_ops = tuple(sorted(...))`：每个原始 op 转 `OpStat` 后按耗时降序。
- `hot_groups = group_op_stats(...)`：生成模型级 group。
- `facts = self._facts(...)`：从 op/group 里提取事实标签。
- `_facts(...)`：出现 prefill/decode、communication、kv_cache、copy_cast 时添加相应事实。

### 2.3 `analyzers/op_grouping_trace_analyzer.py`: 重复热点聚合

- `GroupedTraceOp`：表示按 op name 聚合后的耗时。
- `to_trace_summary()`：把聚合对象还原成旧 `TraceOpSummary`，保持下游兼容。
- `group_trace_ops(hotspots)`：按 name 合并多个 trace/profile 来源的同名热点。
- `totals/sources/counts = defaultdict(...)`：分别累计耗时、来源集合、出现次数。
- `for hotspot in hotspots:`：逐条证据累加。
- `grouped = [...]`：把 dict 聚合结果转成 `GroupedTraceOp` 列表。
- `return sorted(... duration_ms reverse=True)`：按耗时降序。
- `grouped_trace_summaries(...)`：直接返回下游需要的 `TraceOpSummary` 形态。

### 2.4 `analyzers/hotspot_analyzer.py`: run/profile 合成 `AnalysisReport`

- `hotspot_severity(ratio)`：0.20 以上 high，0.08 以上 medium，否则 low。
- `op_to_trace_summary(op)`：把 profile report 里的 op 对象转成 `TraceOpSummary`。
- `merge_profile_report(artifacts, profile_report)`：把额外 profile_report 的 ops 和 notes 合入 run artifacts。
- `profile = load_profile_report(profile_report)`：只读 profile JSON，不导入 torch。
- `trace_ops=[*artifacts.trace_ops, *(...)]`：原 run trace 和 profile op 证据合并。
- `load_hotspot_artifacts(run_dir, profile_report=None)`：读取 run artifacts，可选合并 profile_report。
- `group_to_hotspot(group)`：把 `OpGroupStat` 转成模型级 `Hotspot`。
- `ops/evidence_ops=tuple(op.name for op in group.ops[:8])`：只保留前 8 个 op 作为证据，避免报告太大。
- `select_hotspots(trace_summary, min_ratio=0.03)`：选出占比足够且不是 small_ops 的热点。
- `metrics_from_artifacts(artifacts)`：把 run metrics 转成标准 `Metric`。
- `latency_s`：越低越好，E2E。
- `ttft_ms`：越低越好，PREFILL。
- `tpot_ms`：越低越好，DECODE。
- `decode_tokens_per_s`：越高越好，DECODE。
- `cosine`：越高越好。
- `scenario_from_artifacts(...)`：外部给 scenario 就用外部，否则用 model_id 创建默认场景。
- `build_analysis_report(...)`：核心构造函数。
- `analyzer = trace_analyzer or TraceAnalyzer()`：允许注入自定义 analyzer。
- `total_ms = current_best_latency_s * 1000`：有端到端 latency 时用它作为 ratio 分母。
- `trace_summary = analyzer.analyze(...)`：把 trace ops 转成 top_ops/hot_groups/facts。
- `hotspots = select_hotspots(...)`：从 group 里取决策热点。
- `metrics = metrics_from_artifacts(...)`：准备决策和验收用指标。
- `facts = set(trace_summary.facts)`：从 trace facts 起步。
- `facts.add(f"model:{...}")` 等：补充模型、状态、设备、dtype、指标存在性。
- `return AnalysisReport(...)`：输出结构化分析报告，但此时还没有 bottlenecks。
- `source=AnalysisSource(...)`：把 run_dir、profile_report、optimization_result、experiments 记录下来，后续 recorder 落证据。
- `analyze_hotspots(...)`：入口函数，执行 load + build，但不做瓶颈分类。

### 2.5 `analyzers/bottleneck_classifier.py`: 规则瓶颈分类

- `_matches(name, tokens)`：op 名转小写后检查是否包含任意 token。
- `_candidate_from_registry(candidate, evidence)`：把标准 `Candidate` 和命中证据转成只读 `OptimizationCandidate`。
- `duration_ms=sum(h.duration_ms for h in evidence)`：同一候选命中的证据耗时求和。
- `evidence_ops=sorted(... )[:12]`：只保留前 12 条证据。
- `attribute_hotspots(hotspots, min_duration_ms=1.0)`：把低层 trace ops 归因到策略候选。
- `hot_list = grouped_trace_summaries(hotspots)`：先把同名 op 聚合。
- `for candidate in all_candidates():`：遍历唯一 Candidate registry。
- `if not candidate.match_tokens or not candidate.strategy_target: continue`：没有匹配 token 或只读策略目标的候选不参与 artifact 归因。
- `evidence = [...]`：找出耗时过阈值且 op 名命中 candidate token 的证据。
- `if evidence: candidates.append(...)`：有证据才生成只读候选。
- `return sorted(candidates, key=lambda c: (c.priority, -c.duration_ms))`：优先级越小越前，同优先级耗时越大越前。
- `_max_ratio(hotspots, target, phase=None)`：查某类热点最大占比。
- `_evidence_ops(hotspots, target, limit=6)`：提取某类热点的证据 op，去重并限长。
- `_bottleneck(...)`：创建 `Bottleneck`，统一 round severity/confidence。
- `BottleneckClassifier.classify(analysis)`：主分类入口，返回带 bottlenecks 的新 AnalysisReport。
- `bottlenecks = self.classify_bottlenecks(analysis)`：先跑规则。
- `facts.update(f"bottleneck:{item.type}"...)`：把瓶颈类型写入 facts。
- `facts.update(f"candidate_tag:{tag}"...)`：把候选标签写入 facts。
- `replace(analysis, ...)`：dataclass 不直接原地改，而是复制一份新 analysis。
- `classify_bottlenecks(...)`：按热点 ratio 生成 attention、copy/cast、KV、通信、SwiGLU、RMSNorm、RoPE、matmul、quant、serving 等瓶颈。
- `attention_decode >= 0.20`：decode attention 占比超过 20% 时归为 attention_decode。
- `copy_cast >= 0.08`：copy/cast 占比超过 8% 时归为 copy_cast，置信度较高。
- `kv_cache >= 0.08`：KV cache 热点时结合 output_len 或 fact 调整置信度。
- `communication >= 0.05`：通信热点阈值更低，并结合 tp_size 或 communication fact 调整置信度。
- `serving >= 0.03 or ttft/tpot exists`：只要服务指标存在，也生成 serving_latency 瓶颈，提醒 TTFT/TPOT 策略。
- `classify_analysis(analysis)`：便捷函数，实例化 classifier 后分类。
- `analyze_model(run_dir, profile_report, scenario)`：完整分析入口，执行 artifacts/profile -> hotspots -> bottlenecks。

## 3. `strategies/candidates.py` + `strategies/actions.py`: 候选策略和 action registry

### 3.1 `strategies/candidates.py`

- `CANDIDATES: tuple[Candidate, ...] = (...)`：全项目唯一 Candidate registry，所有决策候选都在这里声明。
- 每个 `Candidate(...)` 的 `id`：候选唯一标识，也是 recorder 和 state 追踪的主键。
- 每个 `Candidate(...)` 的 `action_id`：执行分发键，必须能在 `ACTION_REGISTRY` 找到。
- `memory.copy_cast_cleanup`：已实现 patch-based handler，处理重复 `.to()`、copy、cast、layout 转换问题。
- `memory.layout_cleanup`：规划候选，处理 contiguous/transpose/reshape 等 layout churn。
- `attention.attention_layout`：注意力布局审计候选，可解锁 fused attention 和 KV cache layout。
- `attention.npu_fusion_attention`：计划中的 NPU 融合注意力动作，依赖 attention layout，和 torch_compile 冲突。
- `attention.mask_cache`：已实现 patch-based handler，用显式 patch 缓存 attention mask 构造/转换。
- `operator.fused_rmsnorm`：RMSNorm 融合候选，低风险 operator fusion 入口。
- `operator.fused_swiglu`：SwiGLU 融合候选，标记可进入 operator drilldown。
- `operator.fused_rope`：RoPE 融合候选，关注 rotary/cos/sin 中间张量。
- `operator.custom_kernel`：稳定单算子热点下钻候选，不是默认第一选择。
- `operator.op_replacement`：计划中的算子替换候选。
- `kv_cache.cache_layout/decode_path/paged_cache`：KV cache 布局、decode 路径、paged cache 相关候选。
- `communication.allreduce_overlap/hccl_tuning`：多卡通信 overlap 和 HCCL 调优候选。
- `parallel.tensor_parallel/pipeline_parallel`：并行策略候选，风险和成本较高。
- `graph.module_rewrite/graph_fusion/torch_compile`：模型/图级改写候选。
- `quantization.dtype_policy/weight_quant/kv_cache_quant`：dtype 和量化策略候选。
- `serving.batching/scheduler`：服务调度和 batching 策略候选。
- `all_candidates()`：返回整个 tuple，不复制元素。
- `get_candidate(candidate_id)`：线性查找候选 ID，找到返回 `Candidate`，否则 None。

### 3.2 `strategies/actions.py`

- `ACTION_REGISTRY: dict[str, ActionSpec] = {...}`：所有 action_id 到动作规格的映射。
- `memory.copy_cast_cleanup`：状态是 `implemented`，apply/revert 指到 `CopyCastCleanupHandler`。
- `attention.mask_cache`：状态是 `implemented`，apply/revert 指到 `AttentionMaskCacheHandler`。
- 其他 action：多为 planned，仅记录 apply_ref 指向候选或 drilldown 模块，不表示能真实修改文件。
- `all_actions()`：返回 registry 的浅拷贝，避免调用方误改全局 dict。
- `get_action(action_id)`：按 action_id 返回 `ActionSpec` 或 None。

### 3.3 `strategies/registry.py`

- `validate_registry(candidates=None, actions=None)`：检查 Candidate 和 Action registry 的一致性。
- `candidate_list = candidates or all_candidates()`：允许测试传入自定义候选。
- `action_map = actions or all_actions()`：允许测试传入自定义 action map。
- `duplicate_ids`：找重复 candidate id。
- `if not candidate.action_id`：候选必须有 action_id。
- `elif candidate.action_id not in action_map`：候选 action_id 必须注册。
- `if not candidate.tags`：候选必须有 tag，保证能被分析/决策解释。
- `for dependency/conflict`：依赖和冲突必须引用已存在 candidate id。
- `for action_id in action_map`：每个 action 必须至少有一个 candidate 引用。
- `return errors`：空列表表示 registry 有效。

## 4. `core/decision.py`: 怎么选下一个 patch

### 4.1 配置和入口

- `DecisionConfig`：控制决策打分权重和搜索规模。
- `risk_weight/cost_weight`：风险和成本惩罚系数。
- `unlock_weight/confidence_weight`：解锁后续候选和瓶颈置信度的加分系数。
- `min_expected_gain`：低于该预期收益的候选不进入计划。
- `variant_top_k/beam_width/max_combination_size`：限制每类候选数、beam 宽度、组合大小。
- `enable_beam_search`：默认 False；真实 session runner 会打开。
- `DecisionEngine.__init__`：保存 objective 和 config，没有 config 就用默认值。

### 4.2 生成计划

- `propose_next(state, profile, registry)`：旧 profile 接口，先 rank variants，再转 plan。
- `propose_next_from_analysis(state, analysis, registry)`：新接口，从 `AnalysisReport` 选择下一候选。
- `rank_variants(...)`：基于 `ProfileReport.hotspots` 打分。
- `_select_relevant_candidates(profile, registry)`：先按 hotspot target 选相关 candidate，低风险 memory/dtype/layout 也可兜底进入。
- `_candidate_searchable(candidate, state)`：过滤已经 applied/reverted/moved_on、冲突或 prerequisite 不满足的候选。
- `score_candidate(candidate, profile)`：用热点占比和局部加速比估端到端收益，再减风险成本。
- `if expected_gain < min_expected_gain: continue`：预期收益太低就不试。
- `_family_for_candidate(candidate)`：用 strategy_target/target/category 决定 family，组合搜索避免同 family 重复。
- `Variant(...)`：把候选、score、gain、reason 包成排序对象。
- `_bounded_family_variants(scored_by_family)`：每个 family 只保留 top-k，整体再按 score 降序。

- `rank_variants_from_analysis(...)`：基于新 `AnalysisReport` 打分。
- `_select_analysis_candidates(...)`：候选可通过 bottleneck candidate_tags、hot target、低风险兜底三种方式入选。
- `_best_bottleneck_for_candidate(...)`：找和 candidate 最匹配、score 最高的瓶颈。
- `score_candidate_from_analysis(...)`：用 hotspot ratio 或 bottleneck severity 算收益，并加 confidence/fact/unlock bonus。
- `_build_analysis_reason(...)`：生成 “choose candidate: bottleneck=..., evidence=...” 的可读原因。

### 4.3 Beam 组合搜索

- `build_beam(variants, state, initial_states=())`：做受限组合搜索，避免全笛卡尔爆炸。
- `width = self._beam_width()`：beam 宽度限制在 1 到 2。
- `max_size = self._max_combination_size()`：组合大小限制在 1 到 3。
- `beams = initial_states or (BeamState(id="beam_root"),)`：没有初始 beam 就从空 root 开始。
- `selected_by_key`：用候选 ID 排序 tuple 去重组合。
- `rejected`：记录被拒绝扩展的原因，供 evidence 使用。
- 外层 `for _depth in range(max_size)`：逐层扩展组合。
- `if variant.candidate.id in beam.candidate_ids`：同一候选不能重复进组合。
- `if variant.family in beam.families`：同 family 不能重复组合。
- `if candidate_key in seen`：同一组合不重复搜索。
- `_variant_can_extend(...)`：检查 blocked、conflict、dependency、prerequisite。
- `next_score = beam.score + variant.score`：组合 score 简单累加。
- `_combined_expected_gain(...)`：组合收益按 `1 - (1-a)(1-b)` 合成。
- `CombinationPlan(...)`：把扩展结果包成可落盘计划。
- `expansions.sort(... reverse=True)`：每层只保留最高分扩展。
- `truncated = True`：如果扩展数超过 beam width，记录搜索被截断。
- `return tuple(CombinationPlan(... rank=index ...))`：输出排序后的组合计划。

### 4.4 验收判断

- `judge_result(result)`：根据 correctness、constraints、primary metric 决定 KEEP/REVERT/MOVE_ON。
- `if not result.correctness_pass: return REVERT`：正确性失败直接回滚，不看性能。
- `for max_constraints`：after 指标超过最大约束就回滚。
- `for min_constraints`：正确性或 after 指标低于最小约束就回滚。
- `primary = self.objective.primary_metric`：取主指标名。
- `improvement = result.primary_improvement(primary)`：计算主指标收益。
- `noise_margin`：before 和 after 的 noise 相加。
- `required_gain = max(min_gain, noise_margin * 2)`：验收阈值至少是配置阈值，也至少覆盖两倍噪声。
- `if improvement >= required_gain: KEEP`：收益达标保留。
- `if improvement < -required_gain: REVERT`：显著退化回滚。
- `return MOVE_ON`：收益不够但也没显著退化，标记 move_on。

### 4.5 内部筛选和打分 helper

- `_plan_from_variants(...)`：把 variants 转成 `Plan`。
- `if self.config.enable_beam_search`：打开 beam 时优先尝试组合计划。
- `applicable_variants = tuple(... state.can_apply(...))`：最终再用状态机过滤可应用候选。
- `best = max(... key=score)`：默认贪心选最高分单候选。
- `Plan(id=f"plan_{uuid...}")`：生成唯一计划 ID。
- `_plan_from_combination(combination)`：组合计划转执行计划，风险取平均、成本求和。
- `_variant_can_extend(...)`：组合扩展时检查已 blocked、冲突、依赖、prerequisite。
- `_candidate_searchable(...)`：单候选搜索时检查已应用、已回滚、已 move_on、冲突、prerequisite。
- `_candidate_matches_tags(...)`：把 candidate 的 id/name/category/target/action_id/tags 和瓶颈 tags 做匹配。
- `_tag_matches_candidate(...)`：先精确匹配，再用 aliases 映射做语义匹配。
- `_target_from_bottleneck_type(...)`：把瓶颈类型映射回 candidate target。
- `_fact_bonus(...)`：通信/并行、KV、memory、attention 在对应事实存在时加小分。
- `choose_next_candidate(plan, completed_targets=None)`：老式只读 PipelinePlan helper，选第一个未完成 target。
- `should_drilldown(candidate)`：老式 helper，直接返回 `candidate.op_level_drilldown`。

## 5. `core/state.py`: 状态机

- `OptimizationStatus = Literal[...]`：限制状态文本集合。
- `OptimizationState`：记录当前 session 的候选尝试状态。
- `state_id/model_id`：状态和模型身份。
- `baseline_experiment_id/current_experiment_id`：baseline 和当前实验 ID。
- `applied_candidates`：已保留候选列表。
- `reverted_candidates`：已回滚候选及原因。
- `moved_on_candidates`：已 move_on 候选及原因。
- `experiments`：实验 ID 到 `Experiment` 的映射。
- `current_metrics`：当前保留状态的指标。
- `facts`：设备、dtype、trace 事实，用于 prerequisite。
- `no_gain_rounds`：连续无收益轮数。
- `status`：当前状态机状态。
- `can_apply(candidate)`：判断候选是否能应用。
- 已 applied/reverted/moved_on 的候选都不能再应用。
- 任一 dependency 不在 applied_candidates 中则不能应用。
- 任一 conflict 已 applied 则不能应用。
- 任一 prerequisite 不在 facts 中则不能应用。
- `register_experiment(experiment)`：把实验写入状态映射。
- `transition(experiment_id, result, verdict, reason)`：按裁决更新状态。
- `KEEP`：候选加入 applied，当前实验和指标更新，no_gain 清零，状态转 recording。
- `REVERT`：候选写入 reverted，no_gain 加一，状态回 executing。
- `MOVE_ON`：候选写入 moved_on，no_gain 加一，状态回 planning。
- `STOP`：状态转 completed。
- `to_dict()`：把状态机完整转 JSON，metrics 也尽量调用 `to_dict()`。

## 6. `core/pipeline.py`: 闭环主流程

### 6.1 文件入口和类型别名

- 模块 docstring：说明这是模型级 planner 和 closed-loop runner。
- `ProfileFn/AnalysisFn/ApplyFn/...`：把闭环依赖定义成函数类型，core 不直接依赖具体工具。
- `_ControlledPipelineFailure`：内部哨兵异常，表示失败已经转成 `Result`，不要再当未知异常处理。

### 6.2 只读规划函数

- `build_plan_from_artifacts(artifacts)`：直接从 run artifacts 构建只读 `PipelinePlan`。
- `candidates = attribute_hotspots(artifacts.trace_ops)`：低层 trace ops 归因成只读候选。
- `notes = list(artifacts.notes)`：保留 artifact reader 的提示。
- `if not candidates: notes.append(...)`：没有候选时提示人工看 trace 或补规则。
- `return PipelinePlan(...)`：把 run_dir、model_id、status、latency、speedup、candidates、notes 打包。

- `build_plan_from_analysis(analysis)`：从结构化 `AnalysisReport` 构建只读 `PipelinePlan`。
- `TraceOpSummary(op.name, op.time_ms, op.source or analysis.profile_id)`：把 `OpStat` 转回只读归因需要的老形态。
- `if analysis.bottlenecks:`：有瓶颈时把前 5 个瓶颈摘要写入 notes。
- `status=next((fact.removeprefix("status:") ...), "unknown")`：从 facts 中解析 status。
- `current_best_latency_s=(analysis.total_latency_ms / 1000.0)`：ms 转 s。
- `build_plan(run_dir, profile_report=None)`：外部只读入口，调用 `analyze_model` 后再 `build_plan_from_analysis`。

### 6.3 `OptimizationPipeline.__init__`

- 构造函数只保存参数：scenario、objective、state、decision、registry、workspace。
- `profile_fn/analysis_fn/after_analysis_fn`：提供 before/after 证据。
- `apply_fn/revert_fn/verify_fn/measure_fn/record_fn`：提供执行、回滚、验证、测量、记录。
- `current_profile/current_analysis`：缓存当前基线或已保留状态的分析结果。

### 6.4 `OptimizationPipeline.run()`

- `self.workspace.mkdir(...)`：确保工作目录存在。
- `self._ensure_baseline()`：先记录 baseline，保证 before_metrics 有来源。
- `for _round_idx in range(max_rounds)`：最多执行 objective 指定轮数。
- `if no_gain_rounds >= max_no_gain_rounds: break`：连续无收益到上限就停。
- `if analysis_fn is not None and current_analysis is None:`：优先使用结构化 analysis。
- `self.current_analysis = self.analysis_fn()`：生成 before analysis。
- `self.current_profile = self.current_analysis.to_profile_report()`：兼容旧 profile scoring。
- `elif self.current_profile is None: self.current_profile = self.profile_fn()`：没有 analysis_fn 时走旧 profile_fn。
- `decision_state = self._state_for_decision(self.current_analysis)`：把 analysis facts 临时合入 state 给决策用。
- `plan = propose_next_from_analysis(...) or propose_next(...)`：按证据类型生成下一计划。
- `if plan is None: break`：没有候选可尝试就结束。
- `experiment = self._create_experiment(plan)`：创建实验目录和 Experiment 对象。
- `self.state.register_experiment(experiment)`：把实验注册进状态机。
- 初始化 `patch_handle/result/verdict/reason/before_profile/before_analysis/after_analysis/stop_after_record`：给 try/finally 共用。

#### 正常执行分支

- `experiment.status = RUNNING`：标记实验开始。
- `patch_handle = self.apply_fn(plan)`：执行 patch apply，返回 ActionHandle 或 PlanHandle。
- `correctness_pass, correctness_metrics = self.verify_fn()`：执行正确性验证。
- `if not correctness_pass:`：正确性失败分支。
- `Result(... correctness_pass=False ...)`：构造失败结果。
- `before_metrics=before_profile.metrics`：失败时 after 指标回退到 before。
- `after_metrics_valid=False`：明确 after 指标无效。
- `failure_stage="verify"`：失败阶段标为 verify。
- `artifacts=self._experiment_artifacts(...)`：把 apply handle、before analysis source、plan 等放进证据。
- `verdict, reason = self.decision.judge_result(result)`：决策器会返回 REVERT。

#### measure 失败分支

- `if self.measure_fn is not None: self.measure_fn()`：正确性通过后才测量性能。
- `except Exception as exc:`：测量异常进入受控失败。
- `Result(... correctness_pass=True, measure_error=str(exc), failure_stage="measure")`：正确性通过但测量基础设施失败。
- `after_metrics=before_profile.metrics`：无有效 after 指标，回退。
- `verdict = REVERT`：测量失败必须回滚。
- `stop_after_record = True`：记录完后停止本次闭环。
- `raise _ControlledPipelineFailure`：跳到受控异常处理，避免继续 after-analysis。

#### after-analysis 失败分支

- `after_analysis = self.after_analysis_fn() if ... else None`：如果配置 after analysis，就从 after_run_dir 读新分析。
- `except Exception as exc:`：after analysis 失败。
- `Result(... analysis_after_error=str(exc), failure_stage="analysis_after")`：记录 after-analysis 失败。
- `verdict = REVERT`：after-analysis 无法确认时回滚。
- `stop_after_record = True`：记录后停止。
- `raise _ControlledPipelineFailure`：进入统一 finally。

#### 成功 measure + after-analysis 分支

- `after_profile = after_analysis.to_profile_report() if after_analysis else self.profile_fn()`：优先用 after analysis 的指标，否则重新 profile。
- `Result(... correctness_pass=True, before_metrics=..., after_metrics=...)`：构造成功执行结果。
- `verdict, reason = self.decision.judge_result(result)`：按主指标和约束决定 KEEP/MOVE_ON/REVERT。
- `if verdict == KEEP:`：保留 patch 时更新当前 profile/analysis。
- `else:`：不保留时 profile 回退到 before；analysis 缓存按配置保留或清空。
- `experiment.status = SUCCEEDED`：只表示流程执行完，不代表 patch 被 KEEP。

#### 异常和 finally

- `except _ControlledPipelineFailure:`：受控失败只把实验状态标 FAILED，不重建 Result。
- `except Exception as exc:`：未知异常，一般是 apply 或 execute 阶段失败。
- `failure_stage="apply" if patch_handle is None else "execute"`：还没拿到 handle 就认为 apply 失败。
- `finally:`：无论成功失败都处理 revert、state transition、record。
- `if patch_handle is not None:`：只有真正 apply 过或拿到 handle 才考虑回滚。
- `if verdict == KEEP:`：保留时给 handle 标记 final_status=kept。
- `else: self.revert_fn(patch_handle)`：否则调用回滚。
- `patch_handle = mark_final_status("reverted")`：回滚成功标记。
- `except Exception as exc:`：回滚失败。
- `revert_error = str(exc)`：保存回滚错误。
- `mark_final_status("revert_failed", revert_error=...)`：handle 标记回滚失败。
- `stop_after_record = True`：回滚失败后停止。
- `if result is not None:`：有结果才转状态和记录。
- `if revert_error is not None:`：回滚失败覆盖 failure_stage 为 revert，scope 为 safety，retryable False。
- `result.verdict = verdict`：写最终裁决。
- `result.verdict_reason = reason`：写裁决原因。
- `result.artifacts = self._experiment_artifacts(...)`：用最终 handle 状态刷新 artifacts。
- `self.state.transition(...)`：状态机根据 verdict 更新 applied/reverted/moved_on。
- `if revert_error is not None: self.state.status = "blocked"`：回滚失败强制 blocked。
- `self.record_fn(experiment, self.state)`：最后落盘证据。
- `if stop_after_record: break`：严重失败记录后退出 loop。
- `return self.state`：返回最终状态。

### 6.5 Baseline 和 artifact helper

- `_ensure_baseline()`：没有 baseline 时先记录一次 baseline 实验。
- `analysis = self.analysis_fn() if ... else None`：优先用 analysis。
- `profile = analysis.to_profile_report() if ... else self.profile_fn()`：保证有 baseline profile。
- `baseline_plan = Plan(id="baseline", candidates=(), ...)`：baseline 不含候选。
- `Experiment(... parent_state_id="root" ...)`：创建 baseline 实验。
- `state.baseline_experiment_id/current_experiment_id/current_metrics`：初始化状态。
- `record_fn(experiment, state)`：baseline 也要被 recorder 写入。

- `_create_experiment(plan)`：生成 `exp_xxxxxxxx`，创建 `workspace/experiments/<exp>`。
- `_apply_artifacts(apply_handle)`：把不同 handle 类型归入 `plan_handle/action_handle/apply_handle`。
- `_experiment_artifacts(...)`：统一把 apply handle、plan variant/beam/combination、before/after source、primary_metric、verification_command 打进 result artifacts。
- `_mark_apply_handle_final_status(...)`：如果 handle 支持 `mark_final_status` 就调用，否则原样返回。
- `_append_error(...)`：把 revert error 追加到已有 error 字符串。
- `_state_for_decision(analysis)`：复制 state，并把 analysis facts 合入 facts，只影响本轮决策，不污染原 state。

### 6.6 CLI/workflow

- `_command_step(...)`：把命令、读写路径包装成 `WorkflowStep`。
- `candidate_strategy_step(candidate)`：把只读候选变成策略步骤，不默认执行。
- `build_model_workflow(plan, commands)`：构造不执行的 profile -> strategy -> optional drilldown -> verify 工作流。
- `if should_drilldown(candidate)`：只有候选标记下钻才插入 operator extract/bench 步骤。
- `_payload(...)`：组装 JSON 输出，包括 plan、commands、workflow、automation_flow、tool_artifacts。
- `main()`：解析 CLI 参数，检查 run_dir，构建 plan 和可选 command plan，按 JSON 或文本输出。

## 7. `executors`: action 怎么 dispatch、patch 怎么 apply/revert

### 7.1 `executors/patch_executor.py`

- `PatchPlan`：描述一个动作计划修改的 target、files、description、commands。
- `describe_patch_plan(plan)`：把 patch plan 格式化成人类可读字符串。
- `ActionContext`：执行 action 时需要的 repo_dir、workspace、metadata。
- `ActionHandle`：一次 action apply 的返回句柄。
- `action_id/candidate_id/status`：标识动作、候选和状态。
- `patch_plan/artifacts/message/reversible`：记录计划、产物、说明和是否可回滚。
- `final_status/revert_error`：pipeline finally 后补充的最终状态和回滚错误。
- `mark_final_status(...)`：用 `dataclasses.replace` 返回一个带最终状态的新 handle。
- `to_dict()`：把 patch_plan、artifacts、final_status、revert_error 转 JSON。
- `PlanHandle`：多个 `ActionHandle` 的集合，对应一个 Plan。
- `PlanHandle.mark_final_status(...)`：批量给所有子 handle 标最终状态。
- `ActionDispatchError/ActionNotRegisteredError/ActionNotImplementedError`：分发层错误层级。
- `ActionHandler` Protocol：规定 handler 必须有 `apply()` 和 `revert()`。
- `PlannedActionHandler`：给 registered 但未实现 action 的保守 handler。
- `PlannedActionHandler.apply(... dry_run=True)`：dry-run 时返回 planned handle，不改文件。
- `PlannedActionHandler.apply(... dry_run=False)`：真实执行时抛 `ActionNotImplementedError`。
- `ActionDispatcher.__init__`：先给所有 action 装 planned handler，再用 default concrete handlers 覆盖 implemented action。
- `get_action(action_id)`：action_id 不注册就抛 `ActionNotRegisteredError`。
- `apply_candidate(candidate, context, dry_run=False)`：按 candidate.action_id 找 handler 并执行。
- `apply_plan(plan, context, dry_run=False)`：对 plan 里的每个 candidate 执行 apply，返回 `PlanHandle`。
- `revert(plan_handle, context)`：按 handles 逆序回滚，可逆 handle 才调用 handler.revert。
- `build_dispatch_apply_fn(...)`：给 pipeline 注入 `Plan -> PlanHandle` 的 apply 函数。
- `build_dispatch_revert_fn(...)`：给 pipeline 注入 handle -> revert 的函数。

### 7.2 `executors/patch_applier.py`

- `PatchApplyError/PatchRevertError`：patch 应用和回滚专用异常。
- `PatchApplyResult`：记录一次 git patch 应用结果。
- `relative_modified_files`：把绝对修改路径转成 repo_dir 相对路径。
- `artifacts()`：把 patch_file、source_patch、sha256、backup_dir、modified_files、repo_dir、cwd、apply/check 命令转成字符串字典。
- `PatchApplier.apply(repo_dir, patch_file, workspace)`：统一 patch 应用入口。
- `repo_dir/patch_file/workspace = ...resolve()`：先转绝对路径。
- `if not patch_file.exists(): raise`：没有 patch 文件直接失败。
- `modified_files = patch_targets(...)`：从 patch 的 `+++` 行解析目标文件。
- `workspace.mkdir(...)`：准备 action workspace。
- `applied_patch = workspace / "applied.patch"`：把原 patch 复制一份作为本次应用快照。
- `patch_sha256 = sha256(applied_patch)`：记录 patch 内容哈希。
- `apply_cwd, apply_command = git_apply_invocation(...)`：处理 repo_dir 是 git root 子目录的情况。
- `check_command = _check_command(apply_command)`：构造 `git apply --check`。
- `subprocess.run(check_command, cwd=apply_cwd, capture_output=True, text=True)`：先做 dry check，不改文件。
- `if check.returncode != 0: raise PatchApplyError(...)`：check 失败直接报错。
- `backup_dir = workspace / "backups"`：为被修改文件准备备份目录。
- `for target in modified_files:`：逐个目标文件备份。
- `if not target.exists(): raise`：当前不支持新增/删除文件 patch。
- `shutil.copy2(target, backup)`：保留原文件元数据复制。
- `applied = subprocess.run(apply_command, ...)`：真正执行 `git apply`。
- `if applied.returncode != 0:`：真实 apply 失败。
- `self.revert_artifacts(...)`：用备份恢复已备份文件。
- `return PatchApplyResult(...)`：返回可回滚证据。
- `revert(result)`：把 `PatchApplyResult` 中记录的备份恢复回 repo。
- `revert_artifacts(repo_dir, backup_dir, modified_files)`：按相对路径逐个从 backup copy 回 target。
- `if errors: raise PatchRevertError(...)`：任何文件恢复失败都整体报错。
- `patch_targets(patch_file, repo_dir)`：解析 unified diff 的 `+++` 目标文件。
- `if raw == "/dev/null": raise`：拒绝 create/delete patch。
- `if raw.startswith("b/"): raw = raw[2:]`：去掉 git diff 的 b/ 前缀。
- `if not target.is_relative_to(repo_dir): raise`：防止 patch 逃逸 repo。
- `git_apply_invocation(repo_dir, patch_file)`：如果 repo_dir 是 git root 子目录，就用 `--directory=<rel_dir>` 从 git root apply。
- `sha256(path)`：流式读取文件计算哈希。
- `_check_command(apply_command)`：在 `git apply` 后插入 `--check`。
- `_format_subprocess_error(...)`：优先返回 stderr，其次 stdout，最后 exit code。

### 7.3 `strategies/handlers/patch_based.py`

- `PatchBasedActionHandler`：显式 patch handler 基类。
- `__init__(patch_applier=None)`：默认使用 `PatchApplier`。
- `apply(candidate, context, dry_run=False)`：patch-based action 的统一 apply。
- `patch_file = self._resolve_patch_file(context)`：从 metadata 或 workspace 约定路径找 patch。
- `if patch_file missing and not dry_run:`：真实执行且没有显式 patch 时允许子类生成 patch。
- `_generate_patch(...)`：默认 None，子类可覆盖。
- `patch_plan = PatchPlan(...)`：生成计划，包括目标文件和 `git apply` 命令。
- `if dry_run:`：dry-run 只返回 planned handle，不改文件。
- `if patch_file is None or not exists:`：真实执行没有 patch 就抛 not implemented，提示三种 patch 来源。
- `action_ws = self._action_workspace(context)`：每个 action 有独立 workspace。
- `patch_result = self.patch_applier.apply(...)`：所有实际文件修改都委托给 PatchApplier。
- `except PatchApplyError as exc: raise ActionNotImplementedError`：把 patch apply 失败映射成 action 执行失败。
- `artifacts = patch_result.artifacts(); artifacts.update(generated_artifacts)`：合并应用证据和生成 patch 证据。
- `return ActionHandle(... status="applied", reversible=True)`：返回可回滚 handle。
- `revert(handle, context)`：从 handle.artifacts 取 backup_dir 和 modified_files，调用 PatchApplier 恢复。
- `_resolve_patch_file(context)`：优先 `metadata["patches"][action_id]`，其次 `metadata["patch_file"]`，最后 `workspace/patches/<action_id>.patch`。
- `_action_workspace(context)`：创建 `workspace/actions/<action_id>`。
- `_patch_targets(...)`：预解析 patch 目标文件，失败时转成 ActionNotImplementedError。

### 7.4 具体 handlers 和 patch actor

- `CopyCastCleanupHandler`：copy/cast cleanup 的具体 patch-based handler。
- `action_id = "memory.copy_cast_cleanup"`：和 Candidate/ActionSpec 对齐。
- `planned_description/applied_description`：dry-run 和 applied 状态的人类说明。
- `__init__(patch_actor=None)`：默认带 `CopyCastCleanupPatchActor`。
- `_generate_patch(...)`：如果 metadata 里有 patch_actor 配置，生成显式 patch。
- `_actor_metadata(context)`：支持 `metadata["patch_actors"][action_id]` 或通用 `metadata["patch_actor"]`。
- actor metadata 为 False/None 时不生成。
- actor metadata 不是 dict 时抛 ActionNotImplementedError。

- `AttentionMaskCacheHandler`：attention mask cache 的具体 patch-based handler。
- 它没有 patch actor，只能应用显式 patch 文件。

- `CopyCastCleanupPatchActor.generate(...)`：从人工审核的 literal replacement metadata 生成 git patch。
- `_replacements(metadata)`：解析 replacements 列表，要求 target_file、old、new 字符串。
- `_target_path(repo_dir, target_file)`：目标文件必须在 repo_dir 内。
- `count = current.count(replacement.old)`：检查旧文本出现次数。
- `if count == 0`：旧文本找不到，拒绝生成 patch。
- `if count > 1 and not allow_multiple`：旧文本歧义，拒绝生成 patch。
- `if old == new`：无变化，拒绝生成 patch。
- `current.replace(...)`：替换文本，允许单次或多次。
- `_location(...)`：记录文件、行号、函数、原因，给 recorder 的 patch_points 使用。
- `_patch_text(...)`：用 `difflib.unified_diff` 生成 git patch 文本。
- `patch_file.write_text(...)`：写出生成 patch。
- `GeneratedCopyCastCleanupPatch.artifacts()`：返回 generated_patch、patch_actor、patch_locations 等证据。

### 7.5 `executors/experiment_runner.py`

- `ToolCommandPlan`：包含 profile 命令和 verify 命令。
- `make_analysis_fn(run_dir, scenario, profile_report, profile_report_fn)`：返回一个闭包，调用时执行 `analyze_model(...)`。
- `profile_report_fn`：允许 measure 后动态提供最新 profile_report 路径。
- `build_optimization_pipeline(...)`：只做 wiring，不执行命令、不应用 patch。
- `next_state = state or OptimizationState(...)`：没有状态就创建 initial 状态。
- `next_decision = decision or DecisionEngine(objective)`：没有决策器就创建默认。
- `next_registry = registry or list(all_candidates())`：没有传 registry 就用全量候选。
- `next_analysis_fn = analysis_fn or make_analysis_fn(...)`：默认用 run_dir 构造 before analysis。
- `if after_analysis_fn is None and after_run_dir is not None:`：有 after_run_dir 时自动构造 after analysis。
- `if record_fn is None: build_json_record_fn(...)`：默认 JSON recorder。
- `return OptimizationPipeline(...)`：把所有函数注入 core pipeline。
- `run_experiment(**kwargs)`：组装并立即运行 pipeline。
- `build_tool_command_plan(...)`：只构造 profile/verify 命令，不执行。

## 8. `reports/recorder.py`: 结果怎么落盘

### 8.1 `infrastructure/workspace.py` 路径契约

- `WORKSPACE_SCHEMA_VERSION = 1`：workspace JSON schema 版本。
- `PipelineWorkspace`：旧/简单 workspace，有 plans、experiments、reports 三个目录。
- `SessionPaths`：真实 session 的稳定目录契约。
- `session_dir = root/model_slug/scenario_slug/session_id`：session 的根目录。
- `baseline/current/patches/experiments/reports`：把基线、当前指针、patch、实验、报告分区。
- `create()`：创建 baseline_artifacts、current、available/applied patches、experiments、reports。
- `to_dict()`：把所有关键路径输出到 `paths.json`。
- `write_session_files(metadata=None)`：创建目录，写 `session.json` 和 `paths.json`。
- `write_run_artifacts_manifest(...)`：在 before/after run_artifacts 目录写来源 manifest。
- `ExperimentPaths`：单个实验内的 before/apply/verify/measure/after/result/state 路径契约。
- `create()`：创建 before_artifacts、apply、backup、verify、measure、after_artifacts。

### 8.2 recorder 基础函数

- `PATCH_MANIFEST_SCHEMA_VERSION = 1`：patch manifest schema 版本。
- `RECORDED_AUTOMATION_PHASE = "05_record_and_finish"`：recorder 所属自动化阶段。
- `to_jsonable(value)`：把 Enum、Path、dataclass、to_dict 对象、集合等转 JSON。
- `write_json(path, payload)`：原子式写 JSON，先写 `.tmp` 再 replace。
- `_state_summary(state)`：只摘状态机关键字段，不把全部 experiment 深层结构重复写进 current state。
- `PATCH_POINT_STATUSES`：patch_points.md 允许出现的状态集合。

### 8.3 `JsonExperimentRecorder`

- `__init__(workspace, session_paths=None)`：没有 session_paths 时走 legacy workspace layout，有则走新 session layout。
- `__call__(experiment, state)`：record_fn 的调用入口。
- `if session_paths is not None: _record_session_layout(...)`：新布局优先。
- `_record_workspace_layout(...)`：旧布局写 `experiments/<id>/experiment.json`、plan、result、state、latest pointers。
- `_annotate_recording_phase(experiment)`：在 result.artifacts 里补 `automation_phase` 和 `recorded_phase`。
- `if not baseline: _write_workspace_patch_points_report()`：非 baseline 后刷新 patch_points。

### 8.4 session baseline 和实验记录

- `_record_session_layout(experiment, state)`：新 session 布局入口。
- `self.session_paths.create()`：确保 session 目录存在。
- `if _is_baseline_experiment(experiment): _record_session_baseline(...)`：baseline 单独记录。
- `exp_paths = self._experiment_paths(experiment)`：按 candidate slug 生成实验目录。
- `exp_paths.create()`：创建 before/apply/verify/measure/after 目录。
- 如果有 result：归档 patch、写 correctness、写 measure、写 analysis source。
- `write_json(exp_paths.experiment_dir / "experiment.json", experiment)`：写完整实验。
- `write_json(exp_paths.plan_json, experiment.plan)`：写本轮计划。
- `write_json(latest_plan_json, experiment.plan)`：更新 current 最新 plan。
- `write_json(exp_paths.result_json, experiment.result)`：写结果。
- `write_json(exp_paths.state_after_json, _state_summary(state))`：写实验后状态摘要。
- `_write_current_state(state)`：更新 current/state.json。
- `write_json(latest_experiment_json, _latest_pointer(...))`：更新 current/latest_experiment.json。
- `_update_session_timeline(...)`：更新 reports/timeline.json 和 summary.md。
- `_write_patch_points_report()`：刷新 reports/patch_points.md。

- `_record_session_baseline(...)`：baseline 只写 baseline/experiment.json、baseline/state.json、latest_plan 和 current state，并更新 timeline 的 baseline 节点。
- `_experiment_paths(experiment)`：取第一个 candidate id，当作目录名 slug 的一部分。
- `_latest_pointer(...)`：生成 latest_experiment.json，包含相对路径和绝对 debug 路径。

### 8.5 patch 快照和 manifest

- `_archive_patch_snapshots(experiment, exp_paths)`：从 result.artifacts 中找 action handles，并逐个归档 patch。
- `_iter_action_handles_from_artifacts(artifacts)`：统一支持 `plan_handle`、`action_handle`、`apply_handle` 三种来源。
- `_archive_single_action_patch(handle, ...)`：处理单个 action handle。
- `handle_artifacts = handle["artifacts"] or handle.artifacts`：兼容 dict 和对象。
- `patch_file_path/source_patch/patch_sha256/modified_files/...`：从 handle artifacts 取 patch 证据。
- `snapshot_dir = apply/actions/<candidate_slug>`：每个 candidate 一个 action 快照目录。
- `snapshot_patch = snapshot_dir / "patch.patch"`：记录本次 patch 快照。
- 如果 `patch_file` 存在：复制到 snapshot_patch，状态为 archived。
- 如果 action status 是 applied 但 patch_file 缺失：标记 missing_patch_artifact。
- 如果 source_patch 存在：从 source 复制，状态为 archived_from_source。
- `manifest = {...}`：写 action_id、candidate_id、source_patch、recorded_patch、sha、modified_files、backup_dir、commands、status、final_status、snapshot_status。
- `if patch_locations: manifest["patch_locations"] = ...`：把 patch actor 或 metadata 中的位置证据写进去。
- `_update_handle_snapshot_artifacts(...)`：把 recorded_patch、patch_manifest、snapshot_status 回写到 handle artifacts，保证 result.json 也能指到快照。

### 8.6 verify、measure、analysis source

- `_record_correctness_summary(...)`：写 `verify/correctness.json`。
- correctness payload 包含 experiment_id、candidate_ids、experiment_kind、variant_ids、automation_phase、correctness_pass、metrics、failure_stage、verdict。
- `_record_measure_summary(...)`：写 `measure/measure.json`。
- measure payload 包含 measure_status、measure_error、analysis_after_error、before/after_metrics、after_metrics_valid/source、failure_stage、verdict。
- `_measure_status(result)`：优先按 `failure_stage` 判断状态。
- `apply -> skipped_apply_failed`：apply 失败时 measure 根本没跑。
- `verify -> skipped_correctness_failed`：正确性失败跳过 measure。
- `measure -> failed`：测量阶段失败。
- `analysis_after -> analysis_after_failed`：after-analysis 失败。
- 否则 correctness 不通过也标 skipped_correctness_failed，最终默认 succeeded。

- `_record_analysis_sources(...)`：把 result.artifacts 里的 before/after analysis source 写到 before/after 目录。
- `before_analysis_source`：成功 before 分析来源。
- `after_analysis_source`：成功 after 分析来源。
- `after_run_artifacts_source`：after analysis 失败时的备选来源。
- `_record_single_analysis_source(...)`：写 `analysis_source.json` 和 `run_artifacts/manifest.json`。
- `_analysis_source_fields(...)`：保留 stage、run_dir、profile_report_path、optimization_result_path、experiments_dir。
- `_run_artifact_manifest_fields(...)`：补齐 run_dir 下常见 artifact 路径。

### 8.7 timeline、summary、patch_points

- `_update_session_baseline(...)`：把 baseline 实验指针写进 timeline。
- `_update_session_timeline(...)`：以 experiment_id upsert timeline entries。
- `_load_timeline()`：timeline 不存在或坏 JSON 时创建默认结构。
- `_write_timeline_and_summary(...)`：写 timeline.json，并生成 summary.md。
- `_timeline_entry(...)`：从 experiment/result/state/paths 生成一行 timeline。
- 它会提取 candidate_ids、action_ids、status、plan_id、phase、verdict、correctness、measure_status、failure_stage、primary metric、patch_snapshot_status、相关 JSON 路径。
- `_summary_markdown(timeline)`：把 timeline 转成 Markdown 表格。

- `_write_patch_points_markdown(path, experiments, session_dir)`：生成 patch_points.md。
- 文件头说明这是当前 session 所有 planned/applied/reverted/blocked/not implemented patch candidate 的索引。
- `_patch_point_entries(...)`：遍历实验 JSON，跳过 baseline，为每个 candidate 生成条目。
- `_patch_point_status(result, handle)`：根据 result、handle final_status、failure_stage 推断 planned/applied/kept/reverted/blocked/not_implemented。
- `_patch_point_entry(...)`：组装单个条目的字段。
- 每个条目包含 candidate id、target、status、experiment kind、variant evidence、automation phase、evidence source、hotspot、suggested patch location、forbidden locations、root cause、patch idea、expected gain、risk、verification command、related artifacts、final conclusion。
- `_suggested_patch_location(handle)`：优先用 patch_plan.files，其次 modified_files，其次 patch_locations，最后给出 ActionDispatcher 显式 patch 提示。
- `_final_conclusion(...)`：把 status 和 verdict_reason/error/message 压成一句结论。

## 9. `tools/profile.py`: 真实 profile 大件

### 9.1 数据结构和报告读取

- `DEFAULT_WARMUP_ITERS/DEFAULT_PROFILE_ITERS`：默认 warmup 5 次，profile 10 次。
- `DEFAULT_SUPPORTED_OP_TYPES`：定义当前认为 AutoKernel/优化较有价值的 op 类型。
- `_KERNEL_CLASSIFICATION`：kernel 名片段到 op_type 的映射表。
- `_ANOMALY_REQUIRED_ARTIFACTS`：外部异常分析需要的 profiler artifact 类型。
- `ProfileOptimizationSummary`：profile 报告里的优化摘要。
- `ProfileOp`：profile report 里的单个 op/kernal 行。
- `ProfileReportData`：load_profile_report 的轻量返回对象，不依赖 torch。
- `trace_ops()`：把 ops 转成 analyzer 可用的 dict 列表。
- `ProfileCommand`：只读命令计划。
- `DeviceSpec`：设备 kind、device 字符串、名称、数量、显存、峰值等。
- `ProfileConfig`：真实 profile 的完整配置。
- `KernelRecord`：profiler 捕获后的原始聚合 kernel 记录。
- `ProfileRunResult`：profile 执行结果，包含 report、输出路径、profiler 目录、trace、manifest。
- `_to_float(value)`：安全转 float。
- `_profile_kernels(data)`：兼容 top_kernels/kernels/bottleneck_kernels 三种字段。
- `_profile_optimization_summary(data)`：解析 optimization_summary。
- `load_profile_report(path)`：只读 profile_report.json，不导入 torch。
- 文件不存在、JSON 坏、非对象 JSON 都返回带 notes 的 `ProfileReportData`。
- 遍历 kernel 项时读取 `device_time_ms` / `total_device_time_ms`；当前 NPU schema 不再保留 `gpu_*` 字段兼容。
- 每个 op 生成 `ProfileOp`，op_type 不存在时调用 `classify_kernel(name)`。

### 9.2 命令构造和分析 preset

- `build_profile_command(...)`：构造 `python -m model_level_pipeline.tools.profile ...` 命令，不执行。
- 如果传 `pretrained`：使用 `--module transformers --class-name AutoModelForCausalLM --pretrained ...` 风格。
- 否则使用本地 `--model models/gpt2.py --class-name GPT2` 风格。
- `writes`：记录预计写出的 profile_report 路径。
- `apply_analysis_preset(config)`：根据 preset 改 profiler_level、record_shapes、export_trace。
- `standard`：不改。
- `anomaly`：至少 L1，开启 shapes 和 trace。
- `deep`：L2，开启 shapes 和 trace。

### 9.3 kernel 分类和 artifact manifest

- `classify_kernel(kernel_name)`：按 `_KERNEL_CLASSIFICATION` 把 kernel 名归类。
- 如果没有命中但名字里有独立 `mm`：归为 matmul。
- `_priority_label(pct)`：耗时占比 >=10 HIGH，>=3 MEDIUM，否则 LOW。
- `estimate_roofline_position(op_type, device_time_us)`：按 op_type 粗分 compute-bound 或 memory-bound。
- `_find_named_files(root, patterns)`：递归找指定 artifact 文件。
- `build_profile_artifact_manifest(...)`：给异常分析 skill 生成 artifact 清单。
- 它找 kernel_details、op_summary、trace_view、communication、profiler_info。
- `readiness["anomaly_ready"]`：kernel_details/op_summary/trace_view 都存在才 ready。
- 如果缺 artifact：recommendations 提示用 anomaly preset 或 L1+record-shapes。

### 9.4 设备、模型、输入

- `_import_torch()`：先防止 stdlib profile 被项目 profile.py 影子覆盖，再导入 torch。
- `_ensure_stdlib_profile_module()`：把 `sys.modules["profile"]` 指回 Python 标准库 profile.py，避免 torch_npu 导入异常。
- `_resolve_dtype(torch, dtype_text)`：把 float16/bfloat16/float32 文本映射成 torch dtype。
- `detect_device(prefer="auto", allow_cpu=False)`：优先探测 NPU，其次 CUDA，最后可选 CPU。
- NPU 分支：尝试 import torch_npu，并检查 `torch.npu.is_available()`。
- CUDA 分支：检查 `torch.cuda.is_available()`。
- 请求指定 npu/cuda 但不可用时抛 RuntimeError。
- `_synchronize(torch, device_kind)`：NPU/CUDA 分别调用对应 synchronize。
- `_load_model_from_file(model_path, class_name)`：从 Python 文件动态加载模型类并实例化。
- `_load_model_from_module(module_name, class_name, pretrained, trust_remote_code)`：从模块加载类，必要时调用 `from_pretrained`。
- 本地 pretrained path 下 transformers 会设置 `local_files_only=True`。
- `load_model(config)`：在 file model 和 module/pretrained model 两种路径之间分发。
- `_is_language_model(model)`：通过类名、config.vocab_size、forward 参数、embedding 子模块判断是否语言模型。
- `_vocab_size(model)`：从 config 或 embedding 找 vocab_size，找不到默认 32000。
- `generate_input(...)`：语言模型生成 `input_ids`，普通模型生成 `x` 张量。
- `_run_forward(model, inputs)`：兼容 `model(input_ids=...)`、`model(tensor)`、`model(**inputs)` 三种调用。
- `_dataset_inputs(...)`：如果提供 dataset_path，就加载 prompt、tokenizer 并 tokenization，返回真实 input_ids 和 manifest。
- `prepare_model_and_input(...)`：把模型移动到设备和 dtype，eval，准备 dataset 或随机输入。
- 随机输入分支会尝试原 batch、半 batch、batch=1，降低 OOM 风险。

### 9.5 profiler 捕获和报告生成

- `_build_npu_profile_kwargs(torch_npu, config)`：构造 torch_npu profiler 参数。
- L1/L2 会加入 CPU activity，L2 开 stack 和 memory。
- 使用 schedule，兼容没有 skip_first 参数的旧版本。
- `_build_torch_profile_kwargs(torch, config, device)`：构造 CUDA/CPU torch profiler 参数。
- `profile_model(model, inputs, config, device, torch_module, torch_npu)`：真实执行 warmup 和 profiler。
- warmup 循环：`torch.no_grad()` 下 forward 并 synchronize。
- NPU 使用 `torch_npu.profiler.profile`，CUDA/CPU 使用 `torch.profiler.profile`。
- profile 循环：执行 `total_steps` 次 forward，同步并 `prof.step()`。
- 如果要求 export_trace 且 profiler 支持：写 Chrome trace。
- `prof.key_averages(group_by_input_shape=True)`：从 profiler 聚合事件。
- `_event_device_time_us(evt, device.kind)`：兼容 NPU/CUDA/CPU 不同字段名。
- 没有 key_averages 记录且是 NPU：从 `kernel_details.csv` 兜底解析。
- 返回 `records` 和 artifacts。

- `_records_from_npu_kernel_details(...)`：扫描 profiler 输出下的 `kernel_details.csv`，按 Name 累计 Duration(us)。
- `build_profile_report(records, device, config, model_desc, artifacts)`：把 KernelRecord 转 `profile_report.json`。
- `total_time_us/ms`：计算总设备耗时。
- 给每条 record 补 `roofline` 和 `supported`。
- `top_kernels`：每个 kernel 写 rank、name、op_type、shape、time、call_count、avg、pct、cumulative、roofline、support、priority。
- `supported_pct/top5_pct`：统计支持优化类型耗时占比和 top5 占比。
- `amdahl_speedup`：假设 supported 部分 3x 局部加速，估算理论端到端上限。
- `generate_profile_report(config)`：完整 profile 入口。
- 先应用 analysis preset、探测设备、导入 torch、加载模型、准备输入、profile、生成 report。
- `build_profile_artifact_manifest(...)`：生成 profiler artifact manifest。
- 写 `profile_manifest.json` 和 `profile_report.json`。
- `print_report(report)`：终端打印 top kernels 摘要。
- `_parse_args/config_from_args/main`：CLI 参数解析、配置构造、异常打印和退出码。

## 10. `tools/verify.py` 和 `tools/source_patch_verify.py`

### 10.1 `tools/verify.py`

- `VerifyCommand`：保存 verify 命令、cwd、reads、writes。
- `shell_display()`：把 argv 拼成人类可读命令。
- `VerificationReportData`：只读 verification_result.json 后的结构化摘要。
- `build_verify_command(...)`：构造根目录 `verify.py` 命令，不执行。
- pretrained 分支：用 module/class/pretrained。
- 非 pretrained 分支：用 `--model` 本地文件。
- dataset/warmup/timed/diagnose/trust_remote_code 等参数按需追加。
- workspace 默认 `repo_dir/workspace`，输出默认 `workspace/verification_result.json`。
- `load_verification_json(path)`：读取 verify 结果 JSON，不导入 verifier runtime。
- 文件缺失、JSON 坏、非对象 JSON 都返回 notes。
- 它兼容 reference/optimized/verification/summary 四类字段，提取 correctness、latency、speedup、误差和替换 kernel 数。

### 10.2 `tools/source_patch_verify.py`

- 用途：验证源码 patch 前后输出一致性，不走旧单算子 optimized 文件。
- `SourcePatchVerifyConfig`：描述 repo、模型加载方式、输入、dtype、workspace、dataset、device、容差、禁用 patch 的环境变量。
- `build_source_patch_verify_command(...)`：构造 `python -m model_level_pipeline.tools.source_patch_verify` 命令。
- `run_source_patch_verify(config)`：主验证流程。
- 创建 workspace 下 reference/patched tensor 和 worker json 路径。
- `reference = _run_worker(... extra_env=disable_env ...)`：先在禁用 patch 的环境下跑 reference。
- reference 失败：写 failure report。
- `patched = _run_worker(... extra_env={} ...)`：再在启用 patch 的环境下跑 patched。
- patched 失败：写 failure report。
- `_compare_tensors(...)`：加载两个 `.pt` 输出，比较 shape 和数值。
- shape 不一致直接 FAIL。
- 转 float 后计算 max_abs_error、mean_abs_error。
- `_tolerances(dtype, custom_atol, custom_rtol)`：按 dtype 或自定义容差判断 allclose。
- `_worker_main(args)`：子进程加载模型、准备输入、forward、抽 tensor、保存输出。
- `_extract_tensor(output)`：从 tensor、dict、tuple、对象属性里抽可比较 tensor。

## 11. `executors/real_session_runner.py`: 真实模型 session

### 11.1 配置和模型准备

- `DEFAULT_MODELSCOPE_MODEL_ID = "01-ai/Yi-6B"`：默认真实 session 模型。
- `MODELSCOPE_MODEL_ID_FALLBACKS`：ModelScope ID 别名兜底。
- `DEFAULT_REAL_SESSION_CANDIDATES = ("memory.copy_cast_cleanup",)`：默认只跑已实现 copy/cast cleanup。
- `ModelDownloadResult`：记录模型来源、目录、状态、下载命令、尝试记录。
- `ModelDirInspection`：检查本地 Transformers 模型目录是否完整。
- `usable_for_transformers`：目录存在、有 config、有权重、没有缺失 shard 才可用。
- `has_tokenizer`：dataset replay 需要 tokenizer 文件。
- `missing_reason(require_tokenizer=False)`：给用户/记录输出缺什么。
- `RealSessionConfig`：真实 session 全部配置，包括 repo/workspace/model/source/input/dataset/dtype/device/patch_repo/candidates/objective/profile/verify runners/metadata。
- `RealSessionRun`：真实 session 完成后的指针集合，包含 state、paths、model、before/after run dirs/profile reports、latest experiment、timeline、result。
- `ensure_modelscope_model(...)`：如果本地目录完整就复用，否则用 modelscope download。
- 下载时按 `_modelscope_attempt_ids` 尝试主 ID 和 fallback ID。
- 每次下载后立刻 inspect 模型目录，不完整则记录 incomplete 并继续尝试。
- 所有尝试失败则抛 RuntimeError，错误里包含 returncode 和信息。
- `inspect_transformers_model_dir(model_dir)`：检查 config、sharded/single weight、tokenizer 文件。
- `_weight_files_from_index(index_path)`：读取 safetensors/bin index 的 weight_map，推导 shard 文件列表。

### 11.2 `run_real_session(config, ...)`

- `repo_dir/workspace/model_dir/patch_repo/paths`：解析真实路径。
- `before_run_dir = paths.baseline_artifacts`：before evidence 放 baseline/run_artifacts。
- `after_run_dir = paths.session_dir/current/after_run_artifacts`：measure 后 evidence 放 current/after_run_artifacts。
- `before_profile/after_profile`：before/after profile_report.json 路径。
- `profile_capture = profile_fn or _build_profile_capture(...)`：可注入 profile 函数，默认真实 profile。
- `model = _resolve_model(...)`：解析或下载模型。
- `model_inspection = inspect_transformers_model_dir(...)`：检查模型目录。
- `_validate_model_dir_for_session(...)`：无 model_path 时要求 Transformers 模型目录可用；dataset replay 时要求 tokenizer。
- `scenario = _scenario_from_config(config)`：从 input_shape、output_len、dtype、device 构造 Scenario。
- `paths.write_session_files(metadata={...})`：写 session.json/paths.json 和模型、patch、输入等元数据。
- `before_profile_config = _profile_config(...)`：构造 before profile 配置。
- `profile_capture(before_profile_config)`：捕获 before profile。
- `before_latency_s = write_run_artifacts_from_profile(...)`：把 profile_report 转成 analyzer 可读 run artifacts。
- `before_analysis = analyze_model(before_run_dir, profile_report=before_profile, scenario=scenario)`：生成 before AnalysisReport。
- `verify_state = {}`：让 verify 结果能被 measure 写 run artifact 时引用 correctness。
- `next_verify = verify_fn or _build_verify_fn(...)`：可注入 verify，否则构造真实 verify subprocess。
- `wrapped_verify()`：调用 verify，并把 passed/metrics 存到 verify_state。
- `measure()`：捕获 after profile，并把 after profile 转成 after run artifacts。
- `candidates = real_session_candidates(config.candidate_ids)`：只允许已实现 action 的 candidate。
- `runnable_candidates = [candidate for candidate in candidates if _candidate_has_analysis_evidence(...)]`：before analysis 没证据的候选不跑 patch。
- `dispatcher = ActionDispatcher()`：创建 action dispatcher。
- `action_metadata = {"patch_dir": paths.available_patches_dir}`：默认从 session patches/available 找显式 patch。
- 如果 extra_metadata 有 patches/patch_actors/patch_actor：透传给 handler。
- `context = ActionContext(repo_dir=patch_repo, workspace=paths.session_dir, metadata=action_metadata)`：patch 执行上下文。
- `verification_command = _verification_command_display(...)`：生成 verify 命令文本，供 recorder/patch_points 展示。
- `recorder = JsonExperimentRecorder(paths.session_dir, session_paths=paths)`：使用 session layout recorder。
- `record_with_verify_command(...)`：record 前把 verification_command 塞进 result.artifacts。
- `objective = Objective(...)`：真实 session 的验收目标。
- `decision = DecisionEngine(... enable_beam_search=True ...)`：真实 session 打开小 beam。
- `final_state = run_experiment(...)`：把 before/after analysis、apply/revert、verify、measure、record 全部注入 pipeline 并运行。
- `registry=runnable_candidates`：真实 session 只在有证据的 configured candidates 内选择。
- `if not runnable_candidates and candidates:`：如果配置候选没有证据，写一个 no-evidence MOVE_ON 记录。
- 读取 latest/result/timeline，调用 `_write_patch_experience(...)` 写人工经验 Markdown。
- 返回 `RealSessionRun` 指针。

### 11.3 真实 session helper

- `real_session_candidates(candidate_ids)`：按 ID 找 Candidate，并要求对应 ActionSpec.status 是 implemented。
- `_resolve_model(...)`：model_path 存在时跳过下载；本地目录完整就复用；local 且不完整时报错；modelscope 时下载。
- `_candidate_has_analysis_evidence(candidate, analysis)`：candidate target 命中热点、candidate tags 命中 bottleneck tags、或 copy_cast fact 存在时认为可跑。
- `_record_no_evidence_move_on(...)`：配置候选没有证据时，不应用 patch，生成 MOVE_ON 实验记录。
- `write_run_artifacts_from_profile(...)`：把 profile_report.json 转成 `optimization_result.json`、summary、status、experiments/<name>.json。
- `_profile_latency_s(profile)`：优先用 `total_device_time_ms`，再兜底 `latency_ms` 或 top ops 总和。
- `_profile_top_ops(profile)`：从 top_kernels 里抽 name 和 duration_ms。
- `_profile_config(...)`：把 RealSessionConfig 转成 ProfileConfig。
- `_build_profile_capture(...)`：根据 extra_metadata.profile_mode 决定 in-process 或 subprocess profile。
- `_generate_profile_report_subprocess(...)`：用 subprocess 跑 profile CLI，失败时把 stderr/stdout 放进 RuntimeError。
- `_profile_command_from_config(...)`：把 ProfileConfig 转 profile CLI argv。
- `_build_verify_fn(...)`：构造 verify 函数，subprocess 执行 verify command，读取 verification_result.json，返回 passed 和误差 metrics。
- `_build_real_verify_command(...)`：根据 `verify_mode` 选择 legacy root `verify.py` 或 source_patch_verify。
- `_write_patch_experience(...)`：把本次 session 的 patch 经验追加到 `model_level_pipeline/patch_experience`。
- `_format_experience_entry(...)`：经验条目包含模型、session、证据、patch idea、修改文件、verify、latency、verdict、failure、next step。
- `_parse_real_session_args/build_real_session_config_from_args/main`：CLI 参数、配置构造、异常时 blocker 记录。
- `_record_real_session_blocker(...)`：模型解析或环境失败时也写 session files、blocker.json 和 patch_experience，避免失败无证据。
- `_environment_probe()`：探测 modelscope、torch、torch_npu、npu-smi 是否可用。

## 12. 文件之间的关键调用链

1. `core/pipeline.build_plan()` 调 `analyzers.analyze_model()`。
2. `analyze_model()` 调 `hotspot_analyzer.analyze_hotspots()`，再调 `BottleneckClassifier.classify()`。
3. `analyze_hotspots()` 调 `tools.run_artifacts.read_model_run_artifacts()` 和可选 `tools.profile.load_profile_report()`。
4. `TraceAnalyzer.analyze()` 把 trace ops 变成 `top_ops/hot_groups/facts`。
5. `BottleneckClassifier` 把 `hotspots` 变成 `bottlenecks/candidate_tags`。
6. `DecisionEngine.propose_next_from_analysis()` 用 `AnalysisReport` 和 `strategies.candidates.CANDIDATES` 生成 `Plan`。
7. `OptimizationPipeline.run()` 把 `Plan` 交给注入的 `apply_fn`。
8. `build_dispatch_apply_fn()` 把 `Plan` 交给 `ActionDispatcher.apply_plan()`。
9. `ActionDispatcher` 用 `Candidate.action_id` 找 handler。
10. `PatchBasedActionHandler` 找显式 patch 或生成 patch，然后调用 `PatchApplier.apply()`。
11. `PatchApplier` 做 `git apply --check`、备份、`git apply`，返回 patch 证据。
12. pipeline 调 `verify_fn()`，正确性失败则跳过 measure。
13. 正确性通过后 pipeline 调 `measure_fn()` 和 `after_analysis_fn()`。
14. `DecisionEngine.judge_result()` 决定 KEEP、REVERT 或 MOVE_ON。
15. 非 KEEP 时 pipeline 调 `revert_fn()`，dispatcher 逆序回滚 handlers。
16. `JsonExperimentRecorder` 消费已经生成的 `Experiment/Result/State`，写 result、state、patch snapshot、verify、measure、analysis source、timeline、patch_points。

## 13. 读代码时最重要的边界

- `run_dir/before_run_dir/after_run_dir` 是只读证据目录，不是 patch 目标。
- `repo_dir/patch_repo` 才是 `git apply` 修改的仓库。
- `workspace/session_dir` 是 pipeline 写实验记录、patch 快照、reports 的地方。
- `model_source/model_dir` 原则上只读，真实 session 只加载模型，不直接改模型源。
- `core.pipeline` 只编排，不实现具体 patch。
- `reports.recorder` 只落盘已有证据，不重新分析、不重新 verify、不决定是否 revert。
- 当前真实可执行 patch-based actions 只有 `memory.copy_cast_cleanup` 和 `attention.mask_cache`。
- 其他 Candidate 可以被规划和打分，但真实非 dry-run 会被 PlannedActionHandler 拒绝。
- 单算子 drilldown 是策略分支，不能替代全模型 correctness 和端到端 metric 验收。
