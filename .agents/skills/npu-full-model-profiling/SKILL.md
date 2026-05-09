---
name: npu-full-model-profiling
description: 全模型 NPU profiling 与证据分析技能。用于读取 run artifacts、profile_report、trace summary，生成 AnalysisReport，做热点归因、瓶颈分类、Candidate tag 匹配和端到端收益排序。
---

# NPU Full Model Profiling

Use this skill when the task is about profiling evidence, trace analysis,
bottleneck classification, or opportunity ranking for `model_level_pipeline/`.

## Goal

Do not only find the slowest op. Identify model-level causes:

- repeated copy/cast/device/layout conversions
- attention layout and mask materialization overhead
- RMSNorm/SwiGLU/RoPE decomposition into many small ops
- KV cache decode-path overhead
- communication/computation serialization
- stable single-op hotspots that justify drilldown

## Active Inputs

Read evidence from:

- `run_dir` / `before_run_dir` / `after_run_dir`
- `optimization_result.json`
- `optimization_experiments_summary.json`
- `.status.json`
- `experiments/*.json`
- trace summaries such as `top_ops_ms` / `selected_ops_ms`
- optional `profile_report.json`

Use `model_level_pipeline/tools/run_artifacts.py` and
`model_level_pipeline/tools/profile.py` helpers where possible.

## Analysis Output

The output should feed `AnalysisReport` and Candidate selection:

- top hotspot facts with source artifact paths
- bottleneck category and target
- matching Candidate tags/action IDs
- expected local speedup and end-to-end impact
- risk and validation needs
- whether `op_level_drilldown` is justified

## Candidate Attribution

Current important targets:

```text
copy_cast_cleanup
layout_cleanup
attention_layout
rmsnorm_fusion
swiglu_fusion
rotary_fusion
kv_cache_layout
communication_overlap
tensor_parallel
graph_rewrite
op_level_kernel
```

Prefer model-level cleanup/fusion candidates before `operator.custom_kernel`
unless evidence shows a stable isolated op remains after model-level fixes.

## Reporting Shape

When summarizing profiling results, include:

- model/scenario if known
- before/after source paths
- total latency or primary metric if available
- top hotspots with timing/percentage
- chosen Candidate IDs and why
- expected gain using Amdahl-style reasoning
- next verification command or artifact to inspect

Keep summaries path-oriented and concise; do not paste full traces or logs.

## References

- `references/evidence-classification.md`: classification patterns, Amdahl
  estimate, and artifact handling rules.
