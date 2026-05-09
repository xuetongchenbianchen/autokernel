---
name: npu-operator-drilldown
description: 单算子下钻技能。用于 model_level_pipeline 在模型级证据确认稳定 op 热点后，进入 strategies/operator 下的 extract/orchestrate/bench 子循环，并要求最终回到全模型 verify/measure 才能验收。
---

# NPU Operator Drilldown

Use this skill only when the model-level analysis says a stable, material
operator hotspot remains and the Candidate is marked for drilldown.

## When To Enter

Enter drilldown when:

- `Candidate.op_level_drilldown` is true, or the Candidate is
  `operator.custom_kernel`.
- Trace/profile evidence shows the op remains material after model-level
  cleanup/fusion opportunities are considered.
- There is a realistic integration path back into the full model.

Do not use drilldown as the first response to every slow op.

## Tool Flow

The controlled sub-loop is:

```text
model_level_pipeline.strategies.operator.extract
  -> model_level_pipeline.strategies.operator.orchestrate next
  -> model_level_pipeline.strategies.operator.bench
  -> model_level_pipeline.strategies.operator.orchestrate record
  -> integrate
  -> full-model verify command / verify_fn
```

In code, command construction lives under:

- `model_level_pipeline/strategies/operator/drilldown.py`
- `model_level_pipeline/strategies/operator/tools.py`
- `model_level_pipeline/strategies/operator/drilldown_tools.py`
- `model_level_pipeline/strategies/operator/extract.py`
- `model_level_pipeline/strategies/operator/bench.py`
- `model_level_pipeline/strategies/operator/orchestrate.py`

## Acceptance Rule

Single-op bench success is supporting evidence only.

A drilldown result is acceptable only when:

- the optimized op passes its bench correctness/performance checks
- the optimized path is integrated into the mutable model repo
- full-model correctness passes
- the primary end-to-end metric improves
- recorder evidence links the op-level result to the model-level experiment

## Boundaries

- Do not modify fixed harness files unless the human explicitly asks.
- Do not write to read-only model source directories.
- Keep generated artifacts in `workspace` or pipeline session directories.
- Do not let op-level state overwrite model-level session evidence.

## References

- `references/single-op-loop.md`: drilldown steps, command shape, and exit
  criteria.
