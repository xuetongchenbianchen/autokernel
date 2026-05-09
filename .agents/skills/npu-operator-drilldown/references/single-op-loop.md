# Single-Operator Loop

## Entry Checklist

Before extracting:

- identify the Candidate and target op
- record the evidence path that justified drilldown
- confirm model-level cleanup/fusion candidates were considered
- confirm full-model verify path exists
- choose backend, usually `npu`

## Command Shape

Use project wrappers on real Ascend runs:

```bash
./scripts/uv-run-ascend.sh -m model_level_pipeline.strategies.operator.extract --backend npu --top 5
./scripts/uv-run-ascend.sh -m model_level_pipeline.strategies.operator.orchestrate next
./scripts/uv-run-ascend.sh -m model_level_pipeline.strategies.operator.bench > run.log 2>&1
./scripts/uv-run-ascend.sh -m model_level_pipeline.strategies.operator.orchestrate record <kernel> <metric> <verdict> "<note>"
```

Use command builders in tests/planning code rather than hardcoding shell strings
inside core pipeline logic.

## Iteration Pattern

Each op-level experiment should have one focused hypothesis:

```text
hypothesis -> edit kernel path -> bench -> parse result -> keep/revert -> record
```

Examples of one focused change:

- tile size change
- layout load/store change
- cache/precompute change
- dtype/accumulator choice
- use an NPU starter kernel variant

Avoid mixing unrelated changes because the model-level recorder needs an
interpretable patch idea and result.

## Bench Log Handling

Redirect full bench output to a log and parse structured lines. Do not paste
large logs into reports.

Useful fields:

```text
correctness
latency_us
throughput_tflops
speedup_vs_pytorch
pct_peak_compute
pct_peak_bandwidth
bottleneck
peak_vram_mb
```

## Re-Integration

After op-level improvement:

1. integrate the optimized path into `repo_dir` / `patch_repo`
2. run full-model correctness
3. run measure / refresh after artifacts
4. run after analysis
5. let `DecisionEngine` judge KEEP/MOVE_ON/REVERT
6. ensure `patch_points.md` references the op-level evidence path

## Exit Criteria

Exit drilldown when any of these is true:

- full-model integrated result is kept
- op-level gains do not survive full-model verification/measurement
- the op hotspot disappears after model-level patches
- repeated attempts plateau and Amdahl impact no longer justifies time
- the path needs a new concrete handler or integration mechanism first
