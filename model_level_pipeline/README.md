# Model-Level Optimization Pipeline Prototype

这个目录是新的独立整理区，专门存放“完整模型优化为主、必要时下钻到单算子”的自动化流程原型。

## 边界

- 不修改外部模型 run 目录：只读其中已有 JSON/trace 作为输入。
- 不修改 `optimizer/`：不把新原型放进旧优化器目录。
- 模型级 pipeline 不依赖根目录旧单算子 AutoKernel harness；profile/verify/helper 入口收在 `model_level_pipeline/`，operator 下钻收在 `strategies/operator/`。

## 路径术语

配置化模型实验里不要混用这些路径：

```text
model_source:
  原始模型来源，例如 adaptation/pretrained 路径；通常只读。

patch_repo / repo_dir:
  PatchApplier 真正执行 git apply 的可修改工作区。

run_dir:
  只读证据目录，包含 optimization_result.json、optimization_experiments_summary.json、
  .status.json、experiments/*.json 等 run artifacts。

before_run_dir / after_run_dir:
  一次配置化实验的 apply 前/measure 后证据目录。before analysis 读取 before_run_dir；
  measure_fn 负责准备 after_run_dir；after_analysis_fn 读取 after_run_dir。

profile_report_path:
  某一次 model_level_pipeline.tools.profile 生成的 profile_report.json，可作为额外 evidence 合入 AnalysisReport。

workspace:
  pipeline 自己写入 experiments、result.json、state.json、logs 的目录。
```

当前 artifact 读取链路统一使用 `run_dir`；patch 执行链路统一使用 `repo_dir` / `patch_repo`。

## 公开入口

外部代码优先从真实模块导入，不再通过顶层兼容 re-export 间接访问。

只读规划：

```python
from model_level_pipeline.core.pipeline import build_plan
```

闭环实验装配：

```python
from model_level_pipeline.executors.experiment_runner import build_optimization_pipeline, run_experiment
```

基础 schema：

```python
from model_level_pipeline.core.schema import Direction, Metric, Objective, Scenario
```

策略 registry：

```python
from model_level_pipeline.strategies import all_actions, all_candidates, get_action, get_candidate, validate_registry
```

patch 执行：

```python
from model_level_pipeline.executors.patch_executor import (
    ActionContext,
    ActionDispatcher,
    build_dispatch_apply_fn,
    build_dispatch_revert_fn,
)
```

顶层 `model_level_pipeline/__init__.py` 只保留少量只读 planning 入口；配置化执行请从
`executors.experiment_runner` 显式导入。

## 不要使用

- 不要新增独立 strategy specs 注册层；策略元数据统一写在 `strategies/candidates.py`。
- 不要从 `strategies/*/__init__.py` 期待 `SPECS` 或其他隐式注册对象。
- 不要把 `run_dir` 当成 patch 目标；`run_dir` 是只读证据目录。
- 不要把 `repo_dir` 当成 artifact 来源；`repo_dir` 是 `git apply` 修改的工作区。
- 不要让 `verify_fn` 刷新性能 artifact；`verify_fn` 只做正确性，性能/profile 刷新放在 `measure_fn`。
- 不要让 before 和 after 共用一个 run artifact 目录；配置化实验使用 `run_dir` + `after_run_dir`。

## 目标

把旧的单算子 AutoKernel 流程：

```text
profile.py -> extract.py -> bench.py -> orchestrate.py
```

升级成模型级流程：

```text
完整模型结果/trace
  -> 热点归因到模型结构
  -> 匹配框架内已配置的模型级优化候选
  -> 完整模型验证
  -> 必要时进入 strategies/operator 下钻子树
```

核心原则：

- 全模型优化是顶层 scheduler，单算子优化只是其中一个可调用子循环。
- 先做模型级证据收集和候选分类，再按配置的策略/beam 组合决定是否进入 `strategies/operator` 下钻。
- 单算子 bench 变快不等于接受优化；最终仍以全模型正确性和端到端 latency 为准。
- 不新增 `adapters/`：profile/verify 命令构造、JSON/log 读取在 `model_level_pipeline/tools/`；operator 下钻命令构造和产物读取在 `model_level_pipeline/strategies/operator/`。

## 文件

```text
model_level_pipeline/
  README.md
  pipeline.py        CLI 入口；不承载具体策略细节
  core/
    pipeline.py      OptimizationPipeline 闭环：baseline -> profile -> plan -> execute -> verify -> record
    schema.py        Metric / Scenario / Objective / Candidate / Plan / Experiment / Result / Verdict
    state.py         模型级状态机：keep / rollback / continue / inspect
    decision.py      决策器：候选过滤、Amdahl 风格打分、beam/variant 组合、keep/revert/move_on 验收
  analyzers/
    hotspot_analyzer.py            读取 run 目录和 profile_report
    op_grouping_trace_analyzer.py  聚合 top_ops / selected_ops / profile_report ops
    bottleneck_classifier.py       copy、attention、KV、通信等瓶颈归因
  strategies/
    candidates.py    唯一 Candidate registry：决策元数据、trace 匹配 token、workflow 文案、action_id
    actions.py       action registry：已实现 handler 与 planned action 的执行入口记录
    handlers/        可执行 patch-based action handler
    operator/        单算子下钻工具和 workflow；算子优化只是策略分支之一
      drilldown.py       单算子下钻策略：进入条件、workflow、退出条件
      drilldown_tools.py 单算子下钻命令规划和产物解析
      extract.py         strategy-owned extractor CLI
      bench.py           strategy-owned bench CLI
      orchestrate.py     strategy-owned next/record 状态 CLI
      tools.py           operator drilldown 资产声明和便捷构造
    graph/           module rewrite / graph fusion / torch.compile
    memory/          cast/copy 清理、layout cleanup、buffer reuse
    attention/       attention layout、npu_fusion_attention、mask cache
    kv_cache/        cache layout、decode path、paged cache
    parallel/        TP / PP / SP
    communication/   overlap / HCCL tuning
    quantization/    dtype 策略、权重/KV cache 量化
    serving/         batching、调度、TTFT/TPOT
    registry.py      registry 一致性校验
  executors/
    experiment_runner.py  直接对接 model_level_pipeline/tools 的 profile/verify 命令规划；不再加 adapters
    patch_executor.py     Candidate.action_id -> ActionDispatcher -> handler
    patch_applier.py      git apply --check / backup / apply / revert 公共组件
  validators/
    correctness.py    Cosine / Max error 摘要
    performance.py    Latency / Throughput / Memory 摘要
    trace_compare.py  before/after trace 对比
  infrastructure/
    artifacts.py      读取 workspace/tool 产物
    reports.py        Markdown/JSON 友好格式化
    workspace.py      plans/ experiments/ reports/ 路径管理
  tools/
    run_artifacts.py  读取优化 run 目录、实验摘要和 trace summary
    profile.py        profile 命令规划和 profile_report.json 读取
    verify.py         verify 命令规划和 verification_result.json 读取
  tuners/
    cost_model.py     NPU roofline 成本模型；只迁入当前决策需要的 tuner 子集
  tests/             最小单元测试
```

`adapters/` 不再单独存在：现阶段直接在 `executors/experiment_runner.py` 调用
`model_level_pipeline/tools/*` 的命令构造和产物读取能力，避免多一层中间件。策略元数据统一放在
`strategies/candidates.py`；只有某类 pass 开始有执行代码、状态机或大量规则时，再继续拆
`fusion.py`、`custom_kernel.py`、`op_replacement.py` 这类更细文件。

## 当前做什么

当前阶段已经具备闭环执行能力，但 CLI/commands 模式仍可只读规划：

 1. 读取模型 run 目录里的 `optimization_result.json`、`optimization_experiments_summary.json`、`experiments/*.json`。
2. 可选合并已有 `workspace/profile_report.json`。
3. 从 `trace_summary.top_ops_ms` / `selected_ops_ms` 抽取热点。
4. 把低层 op 归因到模型级目标：
   - `copy_cast_cleanup`
   - `layout_cleanup`
   - `attention_layout`
   - `rmsnorm_fusion`
   - `swiglu_fusion`
   - `rotary_fusion`
   - `kv_cache_layout`
   - `communication_overlap`
   - `tensor_parallel`
   - `graph_rewrite`
   - `op_level_kernel`
5. 直接复用 `model_level_pipeline/tools/` 和 `strategies/operator/` 暴露出来的轻量函数，构造模型级 CLI 命令或读取已有产物，但不在 pipeline 内默认执行。
6. 输出匹配到的候选或策略组合；execute 模式下通过 `ActionDispatcher` 执行已实现的 patch-based handler。

## 可以利用起来的现有能力

| 现有资产 | 用法 | 在新流程里的位置 |
| --- | --- | --- |
| `model_level_pipeline/tools/run_artifacts.py` | 读取已有 run 目录、实验摘要和 trace summary | `analyzers/hotspot_analyzer.py` |
| `model_level_pipeline/tools/profile.py` | 规划 `python -m model_level_pipeline.tools.profile`，读取 `workspace/profile_report.json` | Phase 01 evidence |
| `model_level_pipeline/strategies/operator/drilldown_tools.py` | 规划 operator extract/bench/orchestrate 命令，读取单算子下钻产物 | Phase 04 operator drilldown |
| `model_level_pipeline/tools/verify.py` | 规划全模型 verify 命令，读取全模型验收结果 | Phase 03/04/05 acceptance |
| `optimizer/npu_model_optimizer.py` | 已有 NPU fusion / parallel / comm / eval hooks | Phase 03 model-level passes |
| `kernels/npu/` | NPU starter kernels | Phase 04 单算子下钻模板 |
| `model_level_pipeline/tuners/cost_model.py` | NPU roofline 成本估算 | Phase 02/03 规划和搜索 |
| `model_level_pipeline/strategies/` | trace 归因到候选策略 | Phase 02 classify and plan |

## 自动化流程

`core/automation.py` 把“整个模型优化过程中也会需要算子级优化”整理成 5 个阶段。算子下钻阶段的工具细节不在 core 里写死，而是由 `strategies/operator/drilldown.py` 和 `strategies/operator/tools.py` 提供：

```text
01_collect_evidence
  读取已有 run 产物；必要时运行 model_level_pipeline.tools.profile；聚合 top_ops/selected_ops/profile_report。

02_classify_and_plan
  用 strategies registry 把低层 op 归因到 copy/cast、attention、RMSNorm、SwiGLU、Rotary、KV、通信、并行等候选。

03_apply_model_level_passes
  先尝试模型级优化：copy/cast cleanup、module rewrite、NPU fused attention、fused norm/MLP/rotary、KV layout、parallel/comm。
  每个 patch 都用全模型 verify 做验收。

04_operator_drilldown_loop
  只有候选标记为 drilldown，才进入 strategies/operator 下的 extract -> orchestrate -> bench 子循环。
  单算子优化通过后还必须回到 full-model verify。

05_record_and_finish
  记录 before/after、trace delta、正确性、patch 摘要和本次配置化运行的最终结论。
```

## 当前自动优化过程用到的文件

入口和核心编排：

```text
model_level_pipeline/pipeline.py              CLI 薄入口
model_level_pipeline/core/pipeline.py         OptimizationPipeline / build_plan / build_model_workflow / CLI 参数处理
model_level_pipeline/core/automation.py       全模型优化生命周期和阶段拼装
model_level_pipeline/core/decision.py         是否下钻、候选优先级、实验结果决策
model_level_pipeline/core/state.py            keep / rollback / inspect 状态转移
model_level_pipeline/core/schema.py           Candidate / Flow / Result 数据结构
```

`OptimizationPipeline` 当前已经具备最顶层闭环，但执行能力通过函数注入：

```text
profile_fn        -> ProfileReport
analysis_fn       -> before AnalysisReport
apply_fn          -> patch handle
verify_fn         -> correctness metrics
measure_fn        -> benchmark / after artifact refresh
after_analysis_fn -> after AnalysisReport
revert_fn         -> rollback patch
record_fn         -> persist experiment/state
```

这样 core 不直接依赖某个具体 patch 实现；后续 `strategies/*` 和 `executors/*`
把这些函数接上即可。

热点分析：

```text
model_level_pipeline/analyzers/hotspot_analyzer.py
model_level_pipeline/analyzers/op_grouping_trace_analyzer.py
model_level_pipeline/analyzers/bottleneck_classifier.py
```

策略选择：

```text
model_level_pipeline/strategies/registry.py
model_level_pipeline/strategies/candidates.py
model_level_pipeline/strategies/actions.py
model_level_pipeline/strategies/operator/drilldown.py
model_level_pipeline/strategies/operator/tools.py
model_level_pipeline/strategies/operator/drilldown_tools.py
model_level_pipeline/strategies/operator/extract.py
model_level_pipeline/strategies/operator/bench.py
model_level_pipeline/strategies/operator/orchestrate.py
```

其中 operator 目录负责吸收单算子优化相关工具：

```text
operator/drilldown.py  定义哪些 candidate 下钻、子流程步骤、退出条件
operator/drilldown_tools.py  封装 extract/bench/orchestrate 命令构造和产物读取
operator/tools.py      声明 operator drilldown 资产和 kernels/npu/ 的复用方式
```

执行、验证和记录：

```text
model_level_pipeline/executors/experiment_runner.py
model_level_pipeline/executors/patch_executor.py
model_level_pipeline/validators/*.py
model_level_pipeline/infrastructure/artifacts.py
model_level_pipeline/infrastructure/reports.py
model_level_pipeline/infrastructure/workspace.py
```

本目录内已收拢的工具/tuner helper：

```text
model_level_pipeline/tools/run_artifacts.py
model_level_pipeline/tools/profile.py
model_level_pipeline/tools/verify.py
model_level_pipeline/tuners/cost_model.py
```

仍作为执行入口的外部固定 harness：

```text
verify.py
optimizer/npu_model_optimizer.py
```

## 示例

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir
```

如果要 JSON：

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --json
```

查看下一步可能执行的 `profile/verify/operator-drilldown` 命令，但不执行：

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --commands \
  --module transformers --class-name AutoModelForCausalLM \
  --pretrained /path/to/model --input-shape 1,2048 --dtype float16
```

查看模型优先的自动化步骤；只有标记为 drilldown 的候选才插入 operator drilldown：

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --workflow \
  --module transformers --class-name AutoModelForCausalLM \
  --pretrained /path/to/model --input-shape 1,2048 --dtype float16
```

查看完整“可利用资产 + 自动化阶段”：

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --automation-flow \
  --module transformers --class-name AutoModelForCausalLM \
  --pretrained /path/to/model --input-shape 1,2048 --dtype float16
```

运行单模型 Yi-6B 配置化 session：

```bash
python model_level_pipeline/executors/real_session_runner.py \
  --model-id 01-ai/Yi-6B \
  --model-source modelscope \
  --model-dir workspace/models/yi_6b \
  --candidate memory.copy_cast_cleanup \
  --dataset-path data/prompts_real.jsonl \
  --input-len 128 \
  --max-samples 4
```

默认优先复用本机已有 Transformers 模型目录；单模型 session 通过
`RealSessionConfig(model_source="local")` 只读加载本地模型。如果本地目录不存在，
可切换到 `model_source="modelscope"`，由 `modelscope download --model <id> --local_dir <dir>`
从国内源拉取到 `workspace/models/` 后再用本地目录加载。输入使用 JSONL prompt
replay，profile 和 verify 共享 `dataset_path/prompt_field/max_samples/max_input_tokens`。Yi-6B
下载会先尝试 `01-ai/Yi-6B`，失败时重试 `01ai/Yi-6B`，并把实际尝试写入 session metadata。
单模型配置化 session 默认只执行已实现的 `memory.copy_cast_cleanup`，缺少匹配 copy/cast evidence 时
记录 `MOVE_ON`，不会强行 apply patch。`memory.copy_cast_cleanup` 仍优先使用显式 patch；
如果要由框架生成 patch，必须在 `ActionContext.metadata["patch_actors"]["memory.copy_cast_cleanup"]`
里传入已经审查过的精确替换请求，生成出的 patch 仍交给 `ActionDispatcher` / `PatchApplier`
执行和回滚。

读取已有 `workspace/verification_result.json`、`workspace/operator_drilldown_plan.json`、`run.log` 摘要：

```bash
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --tool-artifacts
```

最小 Python 闭环装配示例：

```python
from pathlib import Path

from model_level_pipeline.core.schema import Objective, Scenario
from model_level_pipeline.executors.experiment_runner import build_optimization_pipeline
from model_level_pipeline.executors.patch_executor import (
    ActionContext,
    ActionDispatcher,
    build_dispatch_apply_fn,
    build_dispatch_revert_fn,
)
from model_level_pipeline.strategies import get_candidate


run_dir = Path("/path/to/before_run_artifacts")
after_run_dir = Path("/path/to/after_run_artifacts")
repo_dir = Path("/path/to/patch_repo")
workspace = Path("/path/to/workspace/model_level_runs/demo")

scenario = Scenario(model_name="demo-model")
objective = Objective(primary_metric="latency_s", min_gain=0.01)

dispatcher = ActionDispatcher()
context = ActionContext(
    repo_dir=repo_dir,
    workspace=workspace,
    metadata={
        "patches": {
            "memory.copy_cast_cleanup": "/path/to/patches/memory.copy_cast_cleanup.patch",
        }
    },
)

pipeline = build_optimization_pipeline(
    run_dir=run_dir,
    after_run_dir=after_run_dir,
    scenario=scenario,
    objective=objective,
    workspace=workspace,
    profile_fn=lambda: (_ for _ in ()).throw(RuntimeError("profile_fn unused when analysis_fn is wired")),
    apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
    revert_fn=build_dispatch_revert_fn(dispatcher, context),
    verify_fn=lambda: (True, {}),
    measure_fn=lambda: None,
    registry=[get_candidate("memory.copy_cast_cleanup")],
)

final_state = pipeline.run()
```

`memory.copy_cast_cleanup` 也支持一个框架内的受控 patch actor，适合把已经定位好的
copy/cast 修改点装配成显式 git patch，而不是把策略逻辑放进 `workspace`：

```python
context = ActionContext(
    repo_dir=repo_dir,
    workspace=workspace,
    metadata={
        "patch_actors": {
            "memory.copy_cast_cleanup": {
                "target_file": "model.py",
                "old": "return hidden_states.to(dtype)",
                "new": "return hidden_states",
                "function": "forward",
                "reason": "remove redundant cast after dtype-aligned module boundary",
            }
        }
    },
)
```

这个 actor 不扫描任意 `.to()` / `copy_()` / `contiguous()` 调用，只接受精确文件和
文本替换；生成 patch 后仍由 `PatchApplier` 做 `git apply --check`、备份、apply 和
revert。

## 实验 Workspace Layout

配置化模型 session 使用 `SessionPaths` / `ExperimentPaths` 固定目录契约。第一版只负责创建目录、
写 `session.json` / `paths.json` 和 run artifact manifest；不把这个 layout 强行接进
`OptimizationPipeline`。

```text
workspace/model_level_runs/
  <model_slug>/
    <scenario_slug>/
      <session_id>/
        session.json
        paths.json

        baseline/
          run_artifacts/
            manifest.json
          analysis.json

        current/
          state.json
          latest_experiment.json
          latest_analysis.json
          latest_plan.json

        patches/
          available/
          applied/

        experiments/
          exp_0001_memory_copy_cast_cleanup/
            before/
              run_artifacts/
                manifest.json
              analysis.json

            apply/
              plan.json
              patch.patch
              patch_manifest.json
              plan_handle.json
              backups/

            verify/
              correctness.json

            measure/
              measure.json
              command.json
              stdout.log
              stderr.log

            after/
              run_artifacts/
                manifest.json
              analysis.json

            result.json
            state_before.json
            state_after.json
            timeline.json

        reports/
          summary.md
          timeline.json
          patch_points.md
```

约定：

- `SessionPaths(root, model_slug, scenario_slug, session_id)` 只保存最小输入；其他路径全部由 property 派生。
- `scenario_slug` 应包含关键实验配置，例如 `bs1_in2048_out128_fp16_npu` 或 `bs1_in2048_out128_bf16_npu_tp4`。
- `before/run_artifacts` 和 `after/run_artifacts` 必须分离，避免 after analysis 读到旧证据。
- `run_artifacts/manifest.json` 第一版只记录外部来源路径；不要默认复制完整 trace/profile 大文件。
- `current/` 只存指针和状态快照；权威实验数据保存在 `experiments/exp_xxx/`。
- `patches/available/*.patch` 是候选 patch 库；每轮实验应把实际使用的 patch 快照到 `experiments/exp_xxx/apply/patch.patch`。
- `state_before.json` / `state_after.json` 用于复盘 `KEEP` / `MOVE_ON` / `REVERT` / `revert_failed` 后的状态变化。
- `reports/patch_points.md` 由 recorder 在每次非 baseline 记录后更新；每个候选都必须有且只有一个显式状态：
  `planned`、`applied`、`kept`、`reverted`、`blocked` 或 `not_implemented`。条目只保存精简摘要和路径引用，
  不粘贴完整日志或 trace。

闭环 recorder 现在会写这些机器可读指针和结果：

```text
workspace/
  state.json
  latest_plan.json
  latest_experiment.json
  experiments/<exp_id>/
    experiment.json
    plan.json
    result.json
    state.json
  reports/patch_points.md
```

使用 `SessionPaths` 时，对应文件位于 session 的 `current/`、`experiments/` 和 `reports/` 下。`run_dir`、
`before_run_dir`、`after_run_dir` 仍然只是证据来源；patch 只能通过 `ActionDispatcher`/handler 写入
`repo_dir` 或 `patch_repo`。

`patch_points.md` 的每个条目包含：

```text
## <candidate_id> - <optimization target>

- Status: planned|applied|kept|reverted|blocked|not_implemented
- Evidence source: <run artifact/profile_report/experiment json path>
- Hotspot: <op name, timing, percentage>
- Suggested patch location: <file/module/function under repo_dir>
- Forbidden locations: <run_dir/model_source/fixed harness>
- Root cause attribution: <why this location needs a patch>
- Patch idea: <one focused change to try>
- Expected gain: <Amdahl/local gain estimate>
- Risk: <correctness/performance/revert risk>
- Verification command: <python verify.py or equivalent command>
- Related artifacts: <result.json/state.json/profile_report.json paths>
- Final conclusion: kept|reverted|blocked, with reason
```

## 解耦接入约定

现在不再额外加 adapter 文件；公共能力收在 `model_level_pipeline/tools/*.py`：

| 能力 | 直接复用的函数 | 状态 |
| --- | --- | --- |
| run 产物读取 | `model_level_pipeline.tools.run_artifacts.read_model_run_artifacts` | 已接入 |
| profile report 读取 / 命令构造 | `model_level_pipeline.tools.profile.load_profile_report` / `build_profile_command` | 已接入 |
| verify 结果读取 / 命令构造 | `model_level_pipeline.tools.verify.load_verification_json` / `build_verify_command` | 已接入 |
| operator drilldown plan 读取 / 命令构造 | `model_level_pipeline.strategies.operator.drilldown_tools.load_optimization_plan` / `build_extract_command` | 已接入到 `strategies/operator/tools.py` |
| operator bench log 读取 / 命令构造 | `model_level_pipeline.strategies.operator.drilldown_tools.load_bench_log` / `build_bench_command` | 已接入到 `strategies/operator/tools.py` |
| operator orchestrate 命令构造 | `model_level_pipeline.strategies.operator.drilldown_tools.build_orchestrate_next_command` / `build_orchestrate_record_command` | 已接入到 `strategies/operator/drilldown.py` |
| NPU cost model | `model_level_pipeline.tuners.cost_model.CostModel` | 已迁入；其他 tuner 等策略真正用到再迁 |

这样模型级 pipeline 的 import 和命令规划边界已经收拢到本目录；旧根目录单算子 AutoKernel 脚本不再是依赖。
