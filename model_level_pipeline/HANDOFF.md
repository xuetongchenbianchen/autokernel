# model_level_pipeline Handoff

Last updated: 2026-05-08

## Scope

This handoff is only for `model_level_pipeline/`.

The project is building a configured model-level LLM inference optimization loop:

```text
read run artifacts / trace / profile
  -> AnalysisReport
  -> choose Candidate
  -> dispatch Candidate.action_id to handler
  -> apply patch
  -> verify correctness
  -> measure performance / refresh after artifacts
  -> after analysis
  -> judge KEEP / MOVE_ON / REVERT
  -> record result/state/action evidence
  -> revert when needed
```

The automation flow is tracked as five layers:

```text
01_collect_evidence
  Read existing run artifacts / trace / profile and aggregate hotspots.

02_classify_and_plan
  Attribute low-level ops to Candidate registry entries and choose the configured action or beam/variant plan.

03_apply_model_level_passes
  Dispatch Candidate.action_id, apply one model-level patch, verify correctness,
  measure/refresh artifacts, run after-analysis, and judge KEEP / MOVE_ON / REVERT.

04_operator_drilldown_loop
  Enter the strategy-owned operator extract -> orchestrate -> bench sub-loop
  only for stable op-level hotspots, then return to full-model verify/measure
  before accepting anything.

05_record_and_finish
  Persist result/state/action evidence, patch manifests, source manifests,
  patch_points.md, timeline/summary, and current pointers for this configured run.
```

Current implementation progress: the configured loop has reached
`05_record_and_finish` for the implemented patch-based actions. A model session
still starts at `01_collect_evidence`; generated sessions live under
`workspace/model_level_runs/...`.

Do not confuse these paths:

- `run_dir`, `before_run_dir`, `after_run_dir`: read-only evidence directories.
- `repo_dir` / `patch_repo`: mutable repository where `PatchApplier` runs `git apply`.
- `workspace`: pipeline-managed experiment records and reports.

## Current Architecture

The strategy mainline is Candidate-only:

- Strategy metadata lives in `strategies/candidates.py`.
- Action metadata lives in `strategies/actions.py`.
- `Candidate.action_id` is dispatched by `executors/patch_executor.py`.
- Do not reintroduce the old per-strategy spec registry, old spec lookup helpers, old spec-to-candidate bridge, or `strategies/*/specs.py`.

Core execution is split by responsibility:

- `OptimizationPipeline`: orchestration only.
- `analysis_fn`: produces before `AnalysisReport`.
- `apply_fn`: applies a plan and returns `PlanHandle`, `ActionHandle`, or another apply handle.
- `verify_fn`: correctness only.
- `measure_fn`: benchmark / after artifact refresh only.
- `after_analysis_fn`: produces after `AnalysisReport`.
- `record_fn`: persists existing evidence only.

Recorder must not rerun analysis, verify, measure, parse patches, move backups, or decide revert behavior.

## Implemented So Far

### Analysis / Decision

- `analyze_model()` reads run artifacts and optional profile report into `AnalysisReport`.
- `decision.py` consumes `AnalysisReport.bottlenecks`, `candidate_tags`, `facts`, and Candidate registry.
- `attribute_hotspots()` uses `all_candidates()` and Candidate match metadata.

### Execution

- `ActionDispatcher` maps `Candidate.action_id` to handlers.
- Dry-run returns planned handles and does not modify files.
- Non-dry-run requires a real handler and explicit patch for implemented patch-based actions.
- Current implemented patch-based handlers include:
  - `memory.copy_cast_cleanup`
  - `attention.mask_cache`
- `memory.copy_cast_cleanup` also has a framework-owned patch actor at
  `strategies/memory/copy_cast_cleanup.py:CopyCastCleanupPatchActor`. The actor
  turns reviewed literal replacement metadata into an explicit git patch under
  the handler workspace. It only runs when metadata includes
  `patch_actors["memory.copy_cast_cleanup"]` or `patch_actor`; explicit patch
  files still take priority. The generated patch is still applied and reverted
  by `PatchApplier`, so `workspace` remains runtime evidence, not strategy
  logic.

### Patch Apply / Revert

- `PatchApplier` centralizes:
  - `git apply --check`
  - patch sha256
  - modified files
  - backups
  - `git apply`
  - revert from backup
  - apply/check command metadata

Handlers should not duplicate this logic.

### Measurement Lifecycle

The pipeline now separates:

```text
apply -> verify correctness -> measure performance -> after analysis -> judge
```

Failure behavior is hardened:

- Apply failure records a Result and does not call verify/measure.
- Correctness failure skips measure and reverts.
- `measure_fn` failure records `measure_error`, sets verdict to REVERT, and reverts.
- `after_analysis_fn` failure records `analysis_after_error`, sets verdict to REVERT, and reverts.
- Revert failure sets final status to `revert_failed` and state to blocked.

`Result` includes:

- `measure_error`
- `analysis_after_error`
- `revert_error`
- `failure_stage`
- `failure_scope`
- `retryable`
- `after_metrics_valid`
- `after_metrics_source`

## Session Layout Recording

`JsonExperimentRecorder(workspace, session_paths=...)` enables the new session layout.
Without `session_paths`, legacy recorder behavior is preserved.

Session layout writes:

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

For each non-baseline experiment, current recorder output includes:

```text
experiments/<exp_id>_<candidate_slug>/
  experiment.json
  result.json
  state_after.json

  apply/
    plan.json
    actions/
      <candidate_slug>/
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

`before/after` source files are written only from existing `Result.artifacts`
source data. The recorder consumes `before_analysis_source`, `after_analysis_source`,
and, when `analysis_after_error` is set and no successful after analysis exists,
`after_run_artifacts_source`. The recorder does not call `analysis_fn()`.

Session-level outputs:

```text
current/
  state.json
  latest_experiment.json
  latest_plan.json

reports/
  timeline.json
  summary.md
  patch_points.md
```

`timeline.json` is an upserted session index, not the source of truth. Per-experiment `result.json`, `state_after.json`, and evidence files remain authoritative.

`reports/patch_points.md` is regenerated after every non-baseline experiment record. It is the required Markdown index for every patch candidate that is planned, applied, kept, reverted, blocked, or not implemented. Each entry includes the candidate id, target, automation phase, evidence source, hotspot/reason, suggested writable patch location, forbidden locations, root-cause attribution, patch idea, expected gain, risk, verification command, related artifact paths, and final conclusion. Keep it concise: path references and summaries only, no full logs or traces.

## Recent Fixes

The latest repair focused on recorder edge cases and Recording v1.5:

1. Action handle extraction is unified.
   Recorder now recognizes:

   ```text
   artifacts["plan_handle"]
   artifacts["action_handle"]
   artifacts["apply_handle"]
   ```

   Patch snapshots, timeline action IDs, summary patch status, and single-handle results all use the same helper.

2. `_measure_status()` now prioritizes `failure_stage`:

   ```text
   apply          -> skipped_apply_failed
   verify         -> skipped_correctness_failed
   measure        -> failed
   analysis_after -> analysis_after_failed
   ```

   Apply failure is no longer mislabeled as a correctness failure.

3. `current/latest_experiment.json` now uses relative paths plus `_abs` debug paths:

   ```text
   experiment_dir / experiment_dir_abs
   result_json / result_json_abs
   state_after_json / state_after_json_abs
   ```

4. Recorder now writes `latest_plan.json`, root/session `state.json`, and `reports/patch_points.md` from the existing `Plan`/`Result`/action handle evidence. Legacy workspace recording also gets `state.json`, `latest_plan.json`, `latest_experiment.json`, and `reports/patch_points.md`.

5. Recorder now annotates the five-layer automation phase in session evidence:

   ```text
   result.json artifacts.automation_phase / recorded_phase
   current/latest_experiment.json automation_phase / recorded_phase
   verify/correctness.json automation_phase / recorded_phase
   measure/measure.json automation_phase / recorded_phase
   reports/timeline.json automation_phase / recorded_phase
   reports/summary.md phase column
   reports/patch_points.md Automation phase field
   ```

6. After-analysis failure source hygiene is implemented. If
   `after_analysis_fn` fails but earlier layers already put
   `Result.artifacts["after_run_artifacts_source"]` in the result, the recorder
   writes failed `after/analysis_source.json` and `after/run_artifacts/manifest.json`
   from that source data only. It does not rerun analysis.

7. Concrete patch-location enrichment is implemented for existing handle
   metadata. `patch_manifest.json` and `patch_points.md` now consume
   `artifacts["patch_locations"]`, `artifacts["patch_location"]`, or
   target/source file/module/function/line hints when handlers provide them,
   while preserving fallback to modified files or
   `repo_dir/patch_repo via ActionDispatcher`.

## Validation Status

Last known validation passed:

```bash
uv run --with pytest python -m pytest model_level_pipeline/tests/test_pipeline.py -q
# 99 passed

python -m compileall -q model_level_pipeline

python - <<'PY'
from model_level_pipeline.strategies import validate_registry
print(validate_registry())
PY
# []
```

Last known scans:

```text
No old per-strategy spec registry symbols
No old spec lookup helpers
No old spec-to-candidate bridge
No strategies/*/specs.py
No model_level_pipeline/**/__pycache__ after cleanup
```

## Important Boundaries For Future Agents

- Only modify `model_level_pipeline/` unless the user explicitly broadens scope.
- Do not reintroduce old per-strategy spec registry paths.
- Do not modify core pipeline execution just to improve recording unless evidence cannot otherwise reach the recorder.
- Prefer adding evidence to `Result.artifacts` in the pipeline, then having recorder persist it.
- Keep legacy recorder behavior unchanged when `session_paths` is not passed.
- Use relative paths inside session artifacts where possible; `_abs` fields are acceptable for debugging.
- Do not copy large trace/run artifact directories by default. Use reference manifests first.
- Do not start a real benchmark run, add a third handler, or enable automatic patch generation unless explicitly requested. Beam/variant planning remains part of the configured decision strategy.

## Current Known Limitations

- After-analysis failure cannot invent a successful after `AnalysisReport`. It
  can only write failed after source/manifest records when existing source data
  is already present in `Result.artifacts["after_run_artifacts_source"]` or
  `Result.artifacts["after_analysis_source"]`.

- `summary.md` is intentionally a simple navigation table, not a full natural-language research report.

- `patch_points.md` cannot identify a concrete source line by itself unless the
  action handle includes location hints. For planned or not-implemented candidates
  it still points at `repo_dir/patch_repo via ActionDispatcher`; concrete handlers
  should keep returning modified files, patch manifests, and patch location hints.

## Recent Fixes After Recording v1.5

1. `memory.copy_cast_cleanup` received a first framework-native patch actor
   under `strategies/memory/`. This addresses the session-level failure mode
   where durable memory patch logic could drift into `workspace/patches/available`.

2. `PatchBasedActionHandler` now has a narrow `_generate_patch()` extension
   point. Existing explicit patch resolution remains first:

   ```text
   metadata["patches"][action_id]
   metadata["patch_file"]
   metadata["patch_dir"]/<action_id>.patch
   handler patch actor, only when metadata explicitly asks for it
   ```

3. `real_session_runner` forwards `extra_metadata["patches"]`,
   `extra_metadata["patch_actors"]`, and `extra_metadata["patch_actor"]` into
   `ActionContext.metadata`, so configured sessions can use the same handler/actor
   path without writing strategy code into `workspace`.

4. Tests now cover actor patch generation, ambiguous replacement rejection,
   actor-driven apply/revert, explicit-patch precedence, and the default
   missing-patch failure behavior.

## 2026-05-08 Yi-6B Configured Session

The first `memory.copy_cast_cleanup` source-patch configured run has completed:

```text
session:
  workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/
    session_yi6b_rope_float_cleanup_20260508

experiment:
  experiments/exp_9ffd9058_memory_copy_cast_cleanup
```

Patch target and evidence:

- Baseline evidence selected `memory.copy_cast_cleanup` from copy/cast ratio
  `11.79%`, including `aclnnCast_CastAiCore_Cast` and
  `aclnnInplaceCopy_TransposeAiCore_Transpose`.
- The concrete patch point was `sitecustomize.py` under `patch_repo`, not
  `model_source` or run artifacts.
- The patch actor generated an explicit patch that installs a Llama import hook
  and removes redundant second `.float()` calls in
  `LlamaRotaryEmbedding.forward`:

  ```python
  freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
  ```

- The generated patch is recorded at:

  ```text
  experiments/exp_9ffd9058_memory_copy_cast_cleanup/apply/actions/
    memory_copy_cast_cleanup/patch.patch
  ```

Result:

- `apply`: succeeded through `ActionDispatcher` / `PatchBasedActionHandler`.
- `verify`: passed with source-patch before/after logits comparison,
  `max_abs_error=0.0`, `mean_abs_error=0.0`.
- `measure`: succeeded with after artifacts.
- `latency_s`: `0.07713800000000001 -> 0.076594`.
- `primary_improvement`: `0.007052...`, below `min_gain=0.01`.
- `verdict`: `move_on`; patch final status is `reverted`.

Important implementation note:

`verify.py` is still the old optimized-kernel verifier. For git source patches,
configured sessions should use:

```text
extra_metadata["verify_mode"] = "source_patch"
extra_metadata["profile_mode"] = "subprocess"
```

This routes verification through
`model_level_pipeline.tools.source_patch_verify`, which compares outputs from a
fresh Python process with the patch disabled by an environment variable and a
fresh Python process with the patch enabled. `profile_mode="subprocess"` is
needed for `sitecustomize.py` import-hook patches so after-profile runs in a
fresh process where the applied patch is actually loaded.

## Recommended Next Step

The next good task is:

```text
Yi-6B patch actor input v1: inspect the actual mutable patch_repo source point
for memory.copy_cast_cleanup, then pass a reviewed literal replacement through
patch_actors["memory.copy_cast_cleanup"] and rerun the configured session.
```

Suggested minimal scope:

1. Keep recorder behavior unchanged.

2. Do not place durable patch logic under `workspace`. Use `workspace` only for
   generated patch files, snapshots, and experiment records.

3. Provide exact actor metadata only after confirming the target file is under
   `patch_repo` and not under `run_dir`, `model_source`, `/mnt/model/lcw`,
   `verify.py`, or `reference.py`.

4. Rerun:

   ```bash
   python -m pytest model_level_pipeline/tests
   python - <<'PY'
   from model_level_pipeline.strategies import validate_registry
   print(validate_registry())
   PY
   ```

4. Scan before handoff:

   ```bash
   grep -R "<old spec registry symbols>" -n model_level_pipeline || true
   find model_level_pipeline/strategies -path "*/specs.py" -print
   find model_level_pipeline -type d -name __pycache__ -print
   ```
