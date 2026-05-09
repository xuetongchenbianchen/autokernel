# Model-Level Pipeline Lifecycle

## Stable Module Boundaries

The current architecture is Candidate-first:

```text
AnalysisReport
  -> DecisionEngine selects Candidate
  -> Candidate.action_id
  -> ActionDispatcher
  -> handler / planned action
  -> Result
  -> JsonExperimentRecorder
```

Core responsibilities:

- `OptimizationPipeline`: sequence the lifecycle; do not embed strategy-specific
  rules here.
- `analysis_fn`: produce the before `AnalysisReport`.
- `apply_fn`: apply a plan and return `PlanHandle`, `ActionHandle`, or another
  apply handle.
- `verify_fn`: correctness only.
- `measure_fn`: performance and after-artifact refresh only.
- `after_analysis_fn`: produce after `AnalysisReport`.
- `record_fn`: persist supplied evidence only.

## Candidate Registry Rules

Use:

- `model_level_pipeline/strategies/candidates.py`
- `model_level_pipeline/strategies/actions.py`
- `model_level_pipeline/strategies/registry.py`

Avoid:

- `strategies/*/specs.py`
- old spec lookup helpers
- spec-to-candidate bridge code
- hidden registration side effects in `strategies/*/__init__.py`

Every Candidate must have:

- unique `id`
- registered `action_id`
- meaningful `tags`
- valid dependencies/conflicts
- match metadata when it should be selected from trace/profile evidence

Run:

```bash
python - <<'PY'
from model_level_pipeline.strategies import validate_registry
print(validate_registry())
PY
```

An empty list means the registry is consistent.

## Failure Semantics

The lifecycle must distinguish failures:

```text
apply          -> failure_stage="apply"; do not verify or measure
verify         -> failure_stage="verify"; skip measure and revert
measure        -> failure_stage="measure"; revert
analysis_after -> failure_stage="analysis_after"; revert
revert         -> failure_stage="revert"; final state blocked
```

`Result` may carry:

- `measure_error`
- `analysis_after_error`
- `revert_error`
- `failure_stage`
- `failure_scope`
- `retryable`
- `after_metrics_valid`
- `after_metrics_source`

Do not collapse these into a generic exception message; downstream reports rely
on the stage.

## Acceptance Gate

Accept a patch only when all are true:

- apply succeeded
- full-model correctness passed
- after metrics are valid
- primary objective improved beyond the configured threshold
- after-analysis evidence supports the decision

`bench.py` or op-level metrics can justify an experiment, but they do not decide
model-level acceptance by themselves.

## Current Implemented Actions

Concrete default handlers:

```text
memory.copy_cast_cleanup -> strategies/handlers/memory.py
attention.mask_cache     -> strategies/handlers/attention.py
```

Both inherit from `PatchBasedActionHandler` and require explicit patch files for
non-dry-run execution. They do not auto-edit arbitrary model code.

Planned actions should return dry-run handles with enough metadata to make
`patch_points.md` useful. Non-dry-run planned actions should fail clearly with
`ActionNotImplementedError`.

## Recommended Change Pattern

For a new optimization family:

1. Add/update a Candidate in `strategies/candidates.py`.
2. Add/update its ActionSpec in `strategies/actions.py`.
3. If executable, implement a handler with a narrow write scope.
4. Register the handler in `strategies/handlers/__init__.py`.
5. Add tests for:
   - registry validation
   - dry-run planning
   - apply failure path
   - correctness failure revert
   - measure/after-analysis failure metadata
   - recorder output if new evidence is exposed
6. Run the validation commands from the skill entry.
