---
name: npu-full-model-optimization-pipeline
description: 全模型 NPU 优化闭环技能。用于 model_level_pipeline 的生命周期、Candidate/Action registry、apply/verify/measure/after-analysis/KEEP-REVERT 决策、端到端验收和下一步实现规划。
---

# NPU Full Model Optimization Pipeline

Use this skill for current `model_level_pipeline/` work. The active system is a
model-level optimizer; single-operator AutoKernel loops are optional sub-flows,
not the top-level scheduler.

## First Load

Read these repository files before changing behavior:

1. `.agents/README.md`
2. `README.md`
3. `program.md`
4. `model_level_pipeline/README.md`
5. `model_level_pipeline/HANDOFF.md`
6. `.agents/MODEL_LEVEL_PIPELINE_NOTES.md`

If the task touches evidence attribution, also load
`../npu-full-model-profiling/SKILL.md`.
If it touches recording, rollback, or session artifacts, also load
`../model-level-patch-recording/SKILL.md`.

## Active Loop

Keep this lifecycle intact:

```text
run artifacts / trace / profile
  -> AnalysisReport
  -> choose Candidate
  -> dispatch Candidate.action_id
  -> apply patch
  -> verify correctness
  -> measure performance / refresh after artifacts
  -> after analysis
  -> judge KEEP / MOVE_ON / REVERT
  -> record evidence
  -> revert when needed
```

Implementation ownership:

- `core/pipeline.py`: orchestration only.
- `core/decision.py`: candidate scoring and KEEP/MOVE_ON/REVERT judgment.
- `strategies/candidates.py`: the only Candidate metadata registry.
- `strategies/actions.py`: Action metadata aligned with Candidate `action_id`.
- `executors/patch_executor.py`: `Candidate.action_id` dispatch.
- `executors/patch_applier.py`: git patch check/apply/revert mechanics.
- `reports/recorder.py`: persist already-produced evidence.

Do not reintroduce per-strategy spec registries, `strategies/*/specs.py`, or a
spec-to-candidate bridge.

## Current Capability Boundary

Only these patch-based actions are currently implemented:

- `memory.copy_cast_cleanup`
- `attention.mask_cache`

Other actions are registered as planned/not implemented unless code says
otherwise. For non-dry-run patch-based actions, the handler requires an explicit
patch file from `ActionContext.metadata["patches"]`, `metadata["patch_file"]`,
or `workspace/patches/<action_id>.patch`.

## Path Rules

- `run_dir`, `before_run_dir`, `after_run_dir`: read-only evidence.
- `repo_dir` / `patch_repo`: mutable repository where patches are applied.
- `workspace`: pipeline-owned experiments, state, logs, reports.
- `model_source`: read-only source model path.

Do not patch run artifacts, model source directories such as `/mnt/model/lcw`,
fixed harness files, or root tools unless the human explicitly broadens scope.

## Decision Rules

- Model-level evidence decides priority.
- Correctness failure skips performance acceptance and reverts.
- Single-op benchmark speedup is not enough; acceptance needs full-model
  correctness plus end-to-end metric improvement.
- Failed apply/verify/measure/after-analysis/revert paths must leave explicit
  `Result.failure_stage` and recorder evidence.

## Validation

After changing pipeline, registry, dispatcher, or recorder behavior, run:

```bash
python -m pytest model_level_pipeline/tests
python -m compileall -q model_level_pipeline
python - <<'PY'
from model_level_pipeline.strategies import validate_registry
print(validate_registry())
PY
```

Also scan before handoff:

```bash
find model_level_pipeline/strategies -path "*/specs.py" -print
find model_level_pipeline -type d -name __pycache__ -print
```

## References

- `references/lifecycle.md`: detailed lifecycle, file ownership, and failure
  behavior.
- `scripts/run_full_optimization.sh`: legacy helper wrapper retained for manual
  experiments; do not treat it as the active Python pipeline API.
