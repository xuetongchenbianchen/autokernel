# Automated Model Inference Optimization Plan

本文档描述 `model_level_pipeline` 如何从当前单点闭环，演进为一个自动化模型推理优化系统：

```text
model/session evidence
  -> strategy-driven experiments
  -> standardized optimization points
  -> legal path search
  -> full-model path verification
  -> best optimization path
```

核心目标不是简单堆叠策略，而是让每个优化点都具备可组合、可比较、可重放的证据，然后基于这些证据搜索和验证最优路径。

## 1. Target Outcome

最终系统应支持：

1. 用户给定模型、运行场景、优化目标和策略集合。
2. pipeline 采集或读取 profile / trace / run artifacts。
3. analyzer 将证据归因到策略候选。
4. 每个 strategy 触发一个或多个受控单点实验。
5. 每个单点实验产出标准 `Result`，再沉淀为 `OptimizationPoint`。
6. path planner 基于 `OptimizationPoint`、依赖、冲突、风险和收益生成 Top-K 优化路径。
7. path runner 对候选路径逐条真实 apply / verify / measure。
8. 系统输出 `best_path.json`、实验证据、patch 索引和人类可读总结。

最终输出示例：

```text
Best path:
  memory.copy_cast_cleanup
  -> operator.fused_rmsnorm
  -> operator.fused_swiglu
  -> operator.fused_rope

Result:
  correctness: pass
  latency: 4.2174s -> 3.6055s
  speedup: 1.1697x
  verdict: keep
```

## 2. Non-Goals

当前阶段明确不做：

1. 不把单算子 bench 结果当成最终验收依据。
2. 不把多个优化混在一次单点实验里。
3. 不新增独立 strategy spec registry。
4. 不让 recorder 重新运行 analysis、verify 或 measure。
5. 不修改只读模型源目录或 run artifact 目录。
6. 不用单点预期收益简单相加替代组合路径真实测量。

## 3. Reverse Architecture

从最终实现倒推，系统需要 7 层能力。每一层都是下一层的输入来源。

```text
L7 Session Boundary
  -> L6 Evidence Capture
  -> L5 Candidate Generation and Ranking
  -> L4 Executable Strategy / Action
  -> L3 Standard Single-Point Experiment
  -> L2 OptimizationPoint Pool
  -> L1 Combination Path Search and Verification
  -> Final Best Path
```

### L1. Combination Path Search and Verification

这是最终目标的直接上一层。

职责：

1. 读取 `OptimizationPoint` 候选池。
2. 根据 `dependencies`、`conflicts`、`family`、`modified_files` 和 `base_state_id` 判断哪些点可以组合。
3. 生成候选优化路径。
4. 用 beam search 或受限贪心搜索保留 Top-K 路径。
5. 对每条路径按顺序真实执行。
6. 每一步都执行 full-model correctness 和 measure。
7. 记录失败位置、回滚状态和最终收益。
8. 输出当前最优路径。

输入：

```text
reports/optimization_points.json
strategies/candidates.py metadata
Objective
current OptimizationState
patch_repo
workspace
```

输出：

```text
reports/path_candidates.json
reports/best_path.json
path_experiments/<path_id>/
reports/path_summary.md
```

建议数据结构：

```json
{
  "path_id": "path_0001",
  "point_ids": [
    "point_memory.copy_cast_cleanup_001",
    "point_operator.fused_rmsnorm_002"
  ],
  "status": "verified",
  "final_verdict": "keep",
  "before_metrics": {"latency_s": 4.2174},
  "after_metrics": {"latency_s": 3.9051},
  "primary_improvement": 0.074,
  "failed_at": null,
  "artifacts": {
    "path_result": "path_experiments/path_0001/result.json"
  }
}
```

验收标准：

1. 能从至少 2 个 `OptimizationPoint` 生成合法路径。
2. 能过滤同 family 重复、依赖不满足、冲突、重复修改同一区域的组合。
3. 每条路径都重新跑 full-model verify / measure。
4. 失败路径可回滚并记录 `failed_at`。
5. `best_path.json` 的收益来自路径真实测量，不来自单点收益相加。

可能代码落点：

```text
model_level_pipeline/core/path_planner.py
model_level_pipeline/executors/path_runner.py
model_level_pipeline/reports/path_recorder.py
```

### L2. OptimizationPoint Pool

这是组合搜索的输入层。

职责：

1. 从标准单点实验产物中抽取优化点。
2. 将不同实验的结果归一成统一 schema。
3. 判断优化点是否 eligible for composition。
4. 汇总 session 内所有 optimization points。
5. 为组合搜索提供稳定、可审计的候选池。

每个 `OptimizationPoint` 必须回答：

```text
它是什么优化？
它基于什么状态产生？
它改了什么？
它如何重放？
它的真实收益是多少？
它是否 correctness pass？
它能和哪些优化组合？
它依赖谁、冲突谁？
```

建议字段：

```json
{
  "schema_version": 1,
  "point_id": "point_operator.fused_rmsnorm_002",
  "experiment_id": "exp_002",
  "candidate_id": "operator.fused_rmsnorm",
  "action_id": "operator.fused_rmsnorm",
  "family": "operator",
  "phase": "operator_fusion",
  "status": "eligible",
  "verdict": "keep",
  "base_state_id": "state_before_exp_002",
  "repo_commit": "abc123",
  "patch_file": "experiments/exp_002/apply/actions/operator.fused_rmsnorm/patch.patch",
  "patch_sha256": "...",
  "modified_files": ["modeling_xxx.py"],
  "touched_targets": ["rmsnorm"],
  "scenario": {
    "model_name": "Yi-1.5-34B-Chat",
    "device": "npu",
    "dtype": "float16",
    "batch_size": 1,
    "input_len": 2048,
    "output_len": 1
  },
  "correctness": {
    "pass": true,
    "cosine_similarity": 0.99991
  },
  "before_metrics": {
    "latency_s": 4.2174
  },
  "after_metrics": {
    "latency_s": 4.0312
  },
  "improvement": {
    "latency_s": 0.0441
  },
  "composition": {
    "dependencies": [],
    "conflicts": ["graph.torch_compile"],
    "unlocks": [],
    "risk": 0.15,
    "cost": 0.20,
    "eligible": true,
    "ineligible_reason": null
  },
  "replay": {
    "apply_command": "git apply ...",
    "verify_command": "python verify.py ...",
    "measure_command": "python -m model_level_pipeline.tools.profile ...",
    "artifacts": {
      "result_json": "experiments/exp_002/result.json",
      "state_after_json": "experiments/exp_002/state_after.json",
      "patch_manifest": "experiments/exp_002/apply/actions/operator.fused_rmsnorm/patch_manifest.json"
    }
  }
}
```

产物：

```text
experiments/<exp_id>/optimization_point.json
reports/optimization_points.json
```

验收标准：

1. `OptimizationPoint` 只从已有 evidence 抽取，不重新跑实验。
2. correctness 失败或 measure 缺失的点默认不可组合。
3. patch 文件、patch hash、modified files、result paths 必须完整。
4. 每个点可以被 path runner 重新 apply。
5. 候选池能稳定排序，并可按 scenario / family / verdict 过滤。

可能代码落点：

```text
model_level_pipeline/core/optimization_point.py
model_level_pipeline/reports/optimization_points.py
```

### L3. Standard Single-Point Experiment

这是产生 `OptimizationPoint` 的前置层。

职责：

1. 一个 experiment 只测试一个 focused candidate。
2. 固定执行生命周期。
3. 任何失败都产生明确 `Result.failure_stage`。
4. 产出足够证据供 `OptimizationPoint` 抽取。

标准生命周期：

```text
Candidate
  -> Plan
  -> ActionDispatcher
  -> apply patch
  -> verify correctness
  -> measure performance
  -> after-analysis
  -> DecisionEngine.judge_result
  -> keep / move_on / revert
  -> JsonExperimentRecorder
```

每次实验必须产出：

```text
experiments/<exp_id>/
  experiment.json
  result.json
  state_after.json
  apply/
    plan.json
    actions/<candidate_slug>/
      patch.patch
      patch_manifest.json
  verify/
    correctness.json
  measure/
    measure.json
  before/
    analysis_source.json
    run_artifacts/manifest.json
  after/
    analysis_source.json
    run_artifacts/manifest.json
```

失败语义：

```text
apply failed:
  failure_stage = "apply"
  skip verify / measure

verify failed:
  failure_stage = "verify"
  skip measure
  revert

measure failed:
  failure_stage = "measure"
  revert

after-analysis failed:
  failure_stage = "analysis_after"
  revert

revert failed:
  failure_stage = "revert"
  state = blocked
```

验收标准：

1. 一次实验只绑定一个 primary candidate。
2. `Result.candidate_ids`、`Plan.candidates`、action handle 对齐。
3. 所有失败路径都能被 recorder 记录。
4. recorder 不重新跑任何工具，只持久化已有证据。
5. `patch_points.md` 能索引 planned / applied / kept / reverted / blocked / not implemented 状态。

当前已有基础：

```text
core/pipeline.py
core/decision.py
executors/patch_executor.py
executors/patch_applier.py
reports/recorder.py
```

### L4. Executable Strategy / Action

这是让 Candidate 能变成真实实验的层。

每个 strategy 至少包含五类内容。

#### 1. Trigger Rule

说明什么证据触发该策略：

```text
trace op tokens
bottleneck candidate_tags
hotspot target
facts
phase
minimum ratio / severity / confidence
```

示例：

```text
operator.fused_rmsnorm:
  match_tokens:
    aten::pow
    aten::mean
    aten::rsqrt
    aclnnRsqrt
    rmsnorm
  candidate_tags:
    fused_rmsnorm
    rmsnorm
    operator_fusion
```

#### 2. Decision Metadata

用于排序和组合：

```text
expected_local_speedup
risk
cost
strategy_priority
strategy_phase
dependencies
conflicts
unlocks
prerequisites
```

#### 3. Action Binding

Candidate 必须绑定到 action：

```text
Candidate.id = "operator.fused_rmsnorm"
Candidate.action_id = "operator.fused_rmsnorm"
ActionSpec.action_id = "operator.fused_rmsnorm"
ActionDispatcher handler = FusedRmsNormHandler
```

#### 4. Patch Generation / Application

策略可以通过两种方式产生 patch：

```text
explicit patch:
  ActionContext.metadata["patches"][action_id]
  ActionContext.metadata["patch_file"]
  workspace/patches/<action_id>.patch

patch actor:
  strategy-owned actor generates a reviewed patch
  PatchApplier still owns git apply / revert
```

#### 5. Acceptance and Composition Semantics

每个策略要声明：

```text
correctness gate
metric gate
after trace expectation
dependencies
conflicts
whether it unlocks follow-up strategies
whether it can be included in combination search
```

验收标准：

1. Candidate registry 和 Action registry 一致。
2. `validate_registry()` 通过。
3. implemented action 有 handler。
4. planned action 在 dry-run / not-implemented 情况下能清楚记录。
5. 策略元数据足够支持组合搜索。

当前优先级：

```text
P0: memory.copy_cast_cleanup hardening
P0: attention.mask_cache hardening
P1: operator.fused_rmsnorm
P2: operator.fused_swiglu
P2: operator.fused_rope
P3: attention.npu_fusion_attention
P3: kv_cache.cache_layout
P4: graph / parallel / communication / quantization
```

代码落点：

```text
model_level_pipeline/strategies/candidates.py
model_level_pipeline/strategies/actions.py
model_level_pipeline/strategies/handlers/
model_level_pipeline/executors/patch_executor.py
```

### L5. Candidate Generation and Ranking

这是从证据到 Candidate 的归因层。

职责：

1. 读取 run artifacts、profile report、trace summary。
2. 归一化 op 名称和阶段。
3. 聚合 op group。
4. 识别 bottleneck。
5. 匹配 Candidate registry。
6. 给 Candidate 排序。
7. 输出可执行 Plan 或组合初始 beam。

输入：

```text
run_dir
profile_report.json
optimization_result.json
optimization_experiments_summary.json
experiments/*.json
trace summary
```

输出：

```text
AnalysisReport
PipelinePlan
ranked Variant list
Plan
```

示例归因：

```text
aten::to / aten::_to_copy / aclnnCast
  -> copy_cast bottleneck
  -> memory.copy_cast_cleanup

aten::pow / aten::mean / aten::rsqrt / rmsnorm
  -> rmsnorm chain
  -> operator.fused_rmsnorm

aten::silu / aten::mul / aten::cat
  -> swiglu chain
  -> operator.fused_swiglu

rotary / RepeatInterleave / slice / cat / mul
  -> rotary overhead
  -> operator.fused_rope

attention / transpose / contiguous / mask materialization
  -> attention layout or mask cache
  -> attention.attention_layout / attention.mask_cache
```

验收标准：

1. `AnalysisReport` 能保留证据链：top_ops -> hot_groups -> bottlenecks -> candidate_tags。
2. Candidate 触发原因可读。
3. 低置信度候选不会进入自动 apply，除非用户显式允许。
4. 排序考虑 severity、confidence、risk、cost、expected_gain。
5. 决策层能过滤已经尝试失败、已 keep、冲突或依赖未满足的候选。

代码落点：

```text
model_level_pipeline/analyzers/hotspot_analyzer.py
model_level_pipeline/analyzers/op_grouping_trace_analyzer.py
model_level_pipeline/analyzers/bottleneck_classifier.py
model_level_pipeline/core/decision.py
```

### L6. Evidence Capture

这是 Candidate 归因的输入层。

职责：

1. 建立稳定 baseline。
2. 采集 profile / trace。
3. 读取已有 run artifacts。
4. 统一 metric 口径。
5. 明确测量噪声。
6. 区分 before 和 after evidence。

必须固定：

```text
model
device
dtype
batch_size
input_len
output_len
dataset / prompts
warmup
repeat count
metric names
```

产物：

```text
baseline/
before/
after/
profile_report.json
run_artifacts/manifest.json
optimization_result.json
optimization_experiments_summary.json
trace summary
```

验收标准：

1. before / after 使用同一 scenario。
2. metrics 包含主指标和正确性相关指标。
3. profile 产物能被 `analyze_model()` 读取。
4. measure 失败不会伪造成性能退化，而是记录 `failure_stage = "measure"`。
5. after-analysis 失败不会隐藏，而是记录 `failure_stage = "analysis_after"`。

代码落点：

```text
model_level_pipeline/tools/profile.py
model_level_pipeline/tools/verify.py
model_level_pipeline/tools/run_artifacts.py
model_level_pipeline/executors/real_session_runner.py
```

### L7. Session Boundary

这是整套系统的最底层边界。

职责：

1. 定义一次优化任务的路径边界。
2. 管理 workspace 和 session layout。
3. 保证 patch 目标和 evidence 目录分离。
4. 定义 scenario 和 objective。
5. 保证所有输出可追踪。

路径约定：

```text
model_source:
  read-only model source

patch_repo / repo_dir:
  mutable git repository where patches are applied

run_dir:
  read-only input artifacts

before_run_dir:
  before evidence for one experiment

after_run_dir:
  after evidence refreshed by measure_fn

workspace:
  model_level_pipeline-owned session records
```

Session layout：

```text
workspace/model_level_runs/
  <model_slug>/
    <scenario_slug>/
      <session_id>/
        baseline/
        current/
        patches/
        experiments/
        reports/
```

验收标准：

1. 不 patch `model_source`。
2. 不 patch `run_dir`。
3. 所有 runtime artifacts 写入 workspace。
4. `current/state.json` 可恢复当前优化状态。
5. `current/latest_experiment.json` 和 `current/latest_plan.json` 指向最近一次尝试。

## 4. Forward Implementation Roadmap

倒推架构确定后，实际实现应按垂直闭环推进，而不是先搭一个庞大搜索框架。

### Phase 0. Contract Freeze

目标：

固定当前系统边界和数据合同，避免后续层互相污染。

任务：

1. 确认 `program.md`、`model_level_pipeline/README.md`、`HANDOFF.md` 的路径语义一致。
2. 确认 `Candidate` registry 是唯一策略元数据入口。
3. 确认 `ActionSpec` 和 `Candidate.action_id` 一一对齐。
4. 确认 recorder 只持久化 evidence，不 rerun。
5. 确认失败阶段语义完整。

交付：

```text
validate_registry() pass
pipeline tests pass
session output contract documented
```

### Phase 1. First Complete Vertical Strategy

目标：

用一个低风险 strategy 打通完整垂直链路。

推荐 strategy：

```text
operator.fused_rmsnorm
```

原因：

1. 证据明显。
2. 修改范围局部。
3. 风险低于 attention。
4. 适合验证 Candidate -> Action -> Result -> OptimizationPoint。

任务：

1. 补齐 `operator.fused_rmsnorm` Candidate metadata。
2. 补齐 `operator.fused_rmsnorm` ActionSpec。
3. 实现 handler 或 patch actor。
4. 明确支持的模型模式和不支持的 fallback。
5. 跑一次单点实验。
6. 记录 apply / verify / measure / after-analysis。

交付：

```text
one real rmsnorm experiment
result.json
patch.patch
patch_manifest.json
state_after.json
patch_points.md entry
```

验收：

1. correctness pass。
2. measure 成功。
3. KEEP / MOVE_ON / REVERT 判断正确。
4. revert 路径可用。

### Phase 2. OptimizationPoint Extraction

目标：

把 Phase 1 的实验结果转成标准优化点。

任务：

1. 定义 `OptimizationPoint` schema。
2. 实现从 `Result` + action handle + Candidate metadata 抽取 point。
3. 写入 `experiments/<exp_id>/optimization_point.json`。
4. 汇总 `reports/optimization_points.json`。
5. 加入 schema/version 字段。
6. 对失败、not implemented、missing metric 的实验生成不可组合 point 或跳过，并记录原因。

交付：

```text
model_level_pipeline/core/optimization_point.py
model_level_pipeline/reports/optimization_points.py
tests for point extraction
```

验收：

1. 同一个实验重复抽取输出稳定。
2. patch hash 和 modified files 完整。
3. correctness 失败点不会进入 eligible pool。
4. point 能被重新定位到原始 evidence。

### Phase 3. More Single-Point Strategies

目标：

让候选池至少有 3 个可组合点，支撑路径搜索。

建议顺序：

```text
1. memory.copy_cast_cleanup
2. operator.fused_rmsnorm
3. operator.fused_swiglu
4. operator.fused_rope
5. attention.mask_cache
```

任务：

1. 每个 strategy 补齐触发规则。
2. 每个 strategy 补齐组合语义。
3. 每个 implemented action 都通过标准单点实验。
4. 每个实验都生成 `OptimizationPoint`。

交付：

```text
reports/optimization_points.json with >= 3 eligible points
patch_points.md covers all attempts
```

验收：

1. 不同 family 的点能被组合。
2. 同 family 或冲突点能被过滤。
3. 每个 point 有可重放 patch。

### Phase 4. Path Planner MVP

目标：

实现只读组合路径生成，不执行 patch。

任务：

1. 读取 `reports/optimization_points.json`。
2. 根据 `dependencies`、`conflicts`、`family`、`modified_files` 过滤。
3. 生成 candidate paths。
4. 对 paths 排序。
5. 输出 `reports/path_candidates.json`。

MVP 搜索策略：

```text
max_path_len = 3
beam_width = 3
score = sum(point_score) - risk_penalty - cost_penalty
point_score = real_improvement adjusted by confidence/noise
```

交付：

```text
model_level_pipeline/core/path_planner.py
reports/path_candidates.json
tests for dependency/conflict filtering
```

验收：

1. 能生成 Top-K paths。
2. 能解释 rejected combinations。
3. 不执行任何 patch。
4. 不把收益相加当最终验收，只作为排序启发。

### Phase 5. Path Runner MVP

目标：

对 path planner 生成的路径做真实验证。

任务：

1. 从 path candidate 顺序读取 point。
2. 按 point 的 replay metadata apply patch。
3. 每一步 verify correctness。
4. 每一步 measure。
5. 失败时停止路径并 revert。
6. 成功时继续下一点。
7. 记录 path-level result。

交付：

```text
model_level_pipeline/executors/path_runner.py
path_experiments/<path_id>/result.json
reports/best_path.json
reports/path_summary.md
```

验收：

1. 至少一条 2-step path 能真实执行。
2. correctness 失败会停止并回滚。
3. 最终收益来自 path after metrics。
4. `best_path.json` 可以追溯到每个 point 和每个实验。

### Phase 6. Closed-Loop Automation

目标：

将单点实验生成、point 抽取、路径搜索、路径验证串成一条自动流程。

流程：

```text
collect evidence
  -> analyze
  -> rank candidates
  -> run single-point experiments
  -> extract optimization points
  -> plan paths
  -> run top paths
  -> choose best path
  -> record final state
```

任务：

1. 新增 automation entrypoint 或扩展现有 runner。
2. 添加配置项：
   - enabled strategies
   - max single-point experiments
   - max path length
   - beam width
   - objective
   - dry-run / execute mode
3. 支持 resume session。
4. 支持只读规划和真实执行两种模式。

交付：

```text
python -m model_level_pipeline.pipeline --workflow ...
python -m model_level_pipeline.pipeline --execute ...
```

验收：

1. dry-run 能输出 candidates、single-point plan、path candidates。
2. execute 能跑完整闭环。
3. session 中所有中间产物可审计。

### Phase 7. Strategy Expansion and Robustness

目标：

扩展更多 strategy，并提高系统对模型差异、测量噪声和失败路径的鲁棒性。

扩展方向：

```text
attention.npu_fusion_attention
kv_cache.cache_layout
graph.torch_compile / graph_rewrite
parallel / communication
quantization
serving batching / scheduling
operator.custom_kernel drilldown
```

任务：

1. 给每个 strategy 定义支持模型模式。
2. 给高风险 strategy 添加更严格 gating。
3. 增加 ablation 支持。
4. 引入 cost model 修正 path ordering。
5. 增加噪声重复测量策略。

验收：

1. 高风险策略不会默认越权执行。
2. 单算子优化必须回到 full-model 验收。
3. path search 能处理 unlock / dependency chain。

## 5. Strategy Definition Template

每新增一个 strategy，按下面模板补齐。

```text
Strategy ID:
  operator.fused_rmsnorm

Category:
  operator

Target:
  rmsnorm

Trigger:
  trace tokens:
    aten::pow
    aten::mean
    aten::rsqrt
    aclnnRsqrt
    rmsnorm
  candidate tags:
    fused_rmsnorm
    rmsnorm
    operator_fusion

Preconditions:
  device:npu
  torch_npu available
  recognized RMSNorm implementation

Action:
  action_id: operator.fused_rmsnorm
  handler: strategies/handlers/operator_fused_rmsnorm.py
  patch target: patch_repo model implementation

Patch idea:
  replace RMSNorm decomposition with torch_npu.npu_rms_norm where shape and dtype are supported

Fallback:
  keep original implementation for unsupported shape / dtype / runtime error

Verification:
  full-model correctness pass
  cosine similarity >= objective threshold

Performance:
  primary metric improves beyond min_gain + noise margin

After trace expectation:
  pow/mean/rsqrt/mul RMSNorm chain decreases
  npu_rms_norm or equivalent fused path appears

Dependencies:
  []

Conflicts:
  graph.torch_compile if graph compile owns same module rewrite

Unblocks:
  operator.fused_swiglu
  operator.fused_rope

Composition notes:
  can combine with memory.copy_cast_cleanup and attention.mask_cache
```

## 6. OptimizationPoint Eligibility Rules

一个实验结果能进入组合候选池，至少满足：

```text
correctness_pass == true
after_metrics_valid == true
primary metric exists in before and after
patch_file exists
patch_sha256 exists
modified_files not empty
verdict in {"keep", "move_on"} depending config
failure_stage is empty
scenario matches current session
```

默认不可组合：

```text
correctness failed
measure failed
after-analysis failed
apply failed
revert failed
not implemented
missing patch
missing after metrics
scenario mismatch
```

`MOVE_ON` 是否进入候选池需要配置：

```text
strict mode:
  only KEEP points are eligible

exploration mode:
  MOVE_ON points can be eligible if correctness pass and regression is within noise
```

## 7. Path Search Rules

组合路径必须满足：

1. 依赖先于被依赖点。
2. 冲突点不能同时出现。
3. 同一个 family 默认最多一个，除非 strategy 显式允许。
4. 同一个文件同一区域的 patch 需要额外 conflict check。
5. scenario 必须一致。
6. base state 不兼容时必须重新生成或重新验证 point。
7. 单点收益只能用于排序启发，不能作为最终收益。

排序启发可以先用：

```text
path_score =
  sum(real_single_point_improvement)
  - risk_weight * avg_risk
  - cost_weight * total_cost
  + unlock_weight * unlock_count
```

真实验收只看 path runner 的最终结果：

```text
full-model correctness pass
primary metric improves beyond threshold
constraints satisfied
after-analysis valid
```

## 8. Minimal MVP Scope

最小可验证版本建议只做：

```text
strategies:
  memory.copy_cast_cleanup
  operator.fused_rmsnorm
  operator.fused_swiglu

path search:
  max_path_len = 2
  beam_width = 2

objective:
  primary_metric = latency_s
  min_gain = existing objective threshold

outputs:
  optimization_points.json
  path_candidates.json
  best_path.json
```

MVP 成功标准：

1. 至少 3 个单点实验完成。
2. 至少 2 个 eligible `OptimizationPoint`。
3. 至少生成 1 条合法 2-step path。
4. path runner 能真实执行这条路径。
5. 最终 best path 的 correctness 和 latency 证据完整。

## 9. Immediate Next Tasks

建议按下面顺序推进：

1. 定义 `OptimizationPoint` schema。
2. 实现从现有 `Result` / action handle / Candidate metadata 抽取 point。
3. 在 recorder 完成实验记录后写出 `optimization_point.json`。
4. 汇总 session 级 `reports/optimization_points.json`。
5. 为 `memory.copy_cast_cleanup` 和 `attention.mask_cache` 生成 point extraction 测试。
6. 补齐 `operator.fused_rmsnorm` 的 ActionSpec 和 handler 设计。
7. 跑通一个 RMSNorm 单点实验。
8. 实现只读 `path_planner`，先不执行 patch。
9. 用现有 points 生成 `path_candidates.json`。
10. 再实现 `path_runner` 做真实组合验证。

## 10. Validation Commands

每次修改 pipeline / registry / dispatcher / recorder 后运行：

```bash
python -m pytest model_level_pipeline/tests
python -m compileall -q model_level_pipeline
python - <<'PY'
from model_level_pipeline.strategies import validate_registry
print(validate_registry())
PY
```

额外检查：

```bash
find model_level_pipeline/strategies -path "*/specs.py" -print
find model_level_pipeline -type d -name __pycache__ -print
```

## 11. Key Risks

### Measurement noise

风险：

```text
单点提升小于测量噪声，path search 被误导。
```

处理：

```text
记录 Metric.noise
required_gain = max(objective.min_gain, 2 * noise_margin)
小收益点默认降权或进入 exploration pool
```

### Patch incompatibility

风险：

```text
两个单点 patch 单独可用，组合后冲突。
```

处理：

```text
path runner 必须真实 apply
modified_files 只做预过滤
git apply --check 是强制步骤
```

### False strategy trigger

风险：

```text
trace token 命中但模型结构不支持 patch。
```

处理：

```text
strategy handler 做结构识别
不支持时返回 blocked / not_applicable
记录 reason
不要生成伪 patch
```

### Single-op local speedup mismatch

风险：

```text
单算子 bench 快了，但端到端没有收益。
```

处理：

```text
单算子只作为 supporting evidence
full-model correctness + end-to-end metric 才能 KEEP
```

### Recorder overreach

风险：

```text
recorder 为了补齐字段重新跑工具，污染实验语义。
```

处理：

```text
recorder 只消费已有 Result.artifacts 和 handles
缺失字段记录 source hygiene / ineligible reason
```

## 12. Definition of Done

这个项目可以认为达到自动优化 MVP，当满足：

1. 给定一个模型 session，系统能自动生成 ranked candidates。
2. 至少三个策略能完成标准单点实验。
3. 每个成功实验能生成 `OptimizationPoint`。
4. 系统能从 points 生成合法 path candidates。
5. 系统能真实执行至少一条多点 path。
6. 最终输出 `best_path.json`。
7. `best_path.json` 能追溯到所有 patch、metrics、correctness 和 before/after evidence。
8. correctness 失败、measure 失败、apply 失败、revert 失败都有明确记录。

