# Session Layout And Patch Evidence

## Session Layout

With `SessionPaths`, output is organized as:

```text
workspace/model_level_runs/
  <model_slug>/
    <scenario_slug>/
      <session_id>/
        session.json
        paths.json
        baseline/
        current/
          state.json
          latest_experiment.json
          latest_plan.json
        patches/
          available/
          applied/
        experiments/
          <exp_id>_<candidate_slug>/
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
        reports/
          timeline.json
          summary.md
          patch_points.md
```

Legacy recorder output remains under the provided workspace and must not be
broken when `session_paths` is absent.

## Source Of Truth

Per-experiment files are authoritative:

- `experiment.json`
- `result.json`
- `state_after.json`
- `apply/actions/*/patch_manifest.json`
- `verify/correctness.json`
- `measure/measure.json`
- `before/*`
- `after/*`

`reports/timeline.json` is an index. It is useful for navigation but not the
source of truth for one experiment.

## Relative Paths

Prefer relative paths inside session artifacts. `_abs` debug fields are allowed
when useful, but reports should remain portable.

Good:

```json
{
  "result_json": "experiments/exp_0001/result.json",
  "result_json_abs": "/abs/path/.../result.json"
}
```

Avoid path-only records that require guessing the session root.

## Patch Snapshots

For concrete patch actions:

- archive the exact patch used by the experiment
- record patch sha256
- record modified files
- record apply/check commands
- record backup directory for reversible actions

If the action is planned or not implemented, record enough metadata for a human
or future agent to know where to implement it. Do not pretend a patch was
applied.

## Failure Recording

Expected status mapping:

```text
failure_stage="apply"          -> measure status skipped_apply_failed
failure_stage="verify"         -> skipped_correctness_failed
failure_stage="measure"        -> failed
failure_stage="analysis_after" -> analysis_after_failed
failure_stage="revert"         -> blocked/revert_failed
```

Apply failure should not be mislabeled as correctness failure.

## Patch Points Entry Fields

Each `patch_points.md` entry should have:

```text
## <candidate_id> - <target>

- Status: planned|applied|kept|reverted|blocked|not_implemented
- Evidence source: <run artifact/profile/experiment path>
- Hotspot: <op/timing/reason>
- Suggested patch location: <repo file/module/function or fallback>
- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root tools/tuner scripts
- Root cause attribution: <why this location matters>
- Patch idea: <one focused change>
- Expected gain: <estimate>
- Risk: <risk>
- Verification command: <verify command or function>
- Related artifacts: <paths>
- Final conclusion: <result>
```

Keep entries concise. Link paths and summarize; do not paste logs or traces.

## Current Fragile Areas

Be careful around:

- single `ActionHandle` vs `PlanHandle` extraction
- after-analysis failure source hygiene
- `latest_experiment.json` relative path fields
- preserving legacy recorder behavior
- not copying large run artifact directories by default
