---
name: model-level-patch-recording
description: model_level_pipeline patch 执行与记录技能。用于 ActionHandle/PlanHandle、PatchApplier、显式 patch 文件、回滚、SessionPaths、JsonExperimentRecorder、failure_stage 和 patch_points.md 证据链维护。
---

# Model-Level Patch Recording

Use this skill when a task touches patch application, revert behavior, result
artifacts, session layout, recorder output, or `patch_points.md`.

## Core Rule

Recorder code persists evidence. It must not rerun analysis, verify, measure,
parse patches, move backups, or decide whether to revert. Those responsibilities
belong earlier in the pipeline.

## Path Contract

- `run_dir`, `before_run_dir`, `after_run_dir`: read-only evidence.
- `repo_dir` / `patch_repo`: mutable patch target.
- `workspace`: pipeline-owned records and reports.
- `model_source`: read-only.

Patch execution must go through `ActionDispatcher` and concrete handlers. Do
not patch evidence directories or fixed harness files.

## Patch Application

Concrete patch-based handlers inherit from `PatchBasedActionHandler`.

For non-dry-run execution, the patch file comes from one of:

```text
ActionContext.metadata["patches"][action_id]
ActionContext.metadata["patch_file"]
workspace/patches/<action_id>.patch
```

`PatchApplier` owns:

- `git apply --check`
- patch sha256
- modified file discovery
- backups
- apply command metadata
- revert from backups

Handlers should not duplicate this logic.

## Recorder Evidence

`JsonExperimentRecorder(workspace, session_paths=...)` writes stable session
output. Without `session_paths`, legacy workspace recording must keep working.

The recorder should consume handles from:

```text
Result.artifacts["plan_handle"]
Result.artifacts["action_handle"]
Result.artifacts["apply_handle"]
```

Do not add hidden reruns to fill missing after evidence. If evidence is missing,
record the failure/source hygiene clearly.

## Status Semantics

Keep status explicit:

- `planned`
- `applied`
- `kept`
- `reverted`
- `blocked`
- `not_implemented`

Failure stages:

```text
apply
verify
measure
analysis_after
revert
```

Revert failure must set the final state to blocked and preserve
`revert_error`.

## Required Report

`reports/patch_points.md` is regenerated after every non-baseline experiment. It
is a concise index of patch candidates, not a pasted log.

Every entry should include candidate ID, target, evidence source, hotspot,
suggested writable patch location, forbidden locations, root cause, patch idea,
expected gain, risk, verification command, related artifact paths, and final
conclusion.

## Validation

For recorder or patch-execution changes, run:

```bash
python -m pytest model_level_pipeline/tests
python -m compileall -q model_level_pipeline
```

Inspect generated test artifacts if a recorder assertion fails before changing
the contract.

## References

- `references/session-layout.md`: exact session directory and artifact contract.
