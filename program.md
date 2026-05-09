# Program: Model-Level Ascend NPU Inference Optimization

This file is the canonical workflow for the active repository. The old root single-operator AutoKernel loop is no longer the active dependency path. Work in `model_level_pipeline/` unless a task explicitly says otherwise.

## Goal

Build and run an Agent-assisted model-level inference optimization framework on Huawei Ascend NPU:

```text
user-provided model + configured strategy list
  -> optional profile / run artifacts / trace
  -> analyze profile and run evidence
  -> choose candidate or beam/variant plan from configured strategies
  -> apply matching configured strategies
  -> verify correctness
  -> measure performance
  -> keep, move on, or revert the attempted patch
  -> report the attempted strategy, evidence, verdict, and concrete modifications
```

Use the model directory and prompt data provided for the run. Prefer local model directories or domestic sources such as ModelScope; do not assume HuggingFace network access.

## Active Loop

```text
configured model session
  -> run artifacts / trace / profile
  -> AnalysisReport
  -> choose a configured Candidate or beam/variant plan
  -> dispatch Candidate.action_id
  -> apply patch
  -> verify correctness
  -> measure performance / refresh after artifacts
  -> after analysis
  -> judge KEEP / MOVE_ON / REVERT
  -> record evidence
  -> revert when needed
```

## Boundaries

- `run_dir`, `before_run_dir`, `after_run_dir`: read-only evidence.
- `repo_dir` / `patch_repo`: mutable repository where patches are applied.
- `workspace`: generated experiments, state, logs, reports.
- `model_source`: read-only model source; do not patch it directly.
- Operator drilldown is optional and lives under `model_level_pipeline/strategies/operator/`.

## Required Acceptance

A patch is acceptable only when all of these hold:

- full-model correctness passes
- primary end-to-end metric improves beyond the configured threshold
- after-analysis evidence is valid or the failure is explicitly recorded
- recorder evidence links the patch, metrics, and verdict

Single-operator bench speedup is not enough to keep a patch.

## Commands

```bash
# Plan from existing run artifacts
python model_level_pipeline/pipeline.py --run-dir /path/to/model-run-dir

# Plan commands/workflow without executing
python model_level_pipeline/pipeline.py \
  --run-dir /path/to/model-run-dir \
  --commands --workflow \
  --module transformers --class-name AutoModelForCausalLM \
  --pretrained /path/to/local-or-modelscope-model \
  --input-shape 1,2048 --dtype float16

# Capture profile report
python -m model_level_pipeline.tools.profile \
  --module transformers --class-name AutoModelForCausalLM \
  --pretrained /path/to/local-or-modelscope-model \
  --dataset-path data/prompts_real.jsonl \
  --input-shape 1,2048 --dtype float16

# Optional strategy-owned operator drilldown
python -m model_level_pipeline.strategies.operator.extract --backend npu --top 5
python -m model_level_pipeline.strategies.operator.orchestrate next
python -m model_level_pipeline.strategies.operator.bench > run.log 2>&1
python -m model_level_pipeline.strategies.operator.orchestrate record <kernel> <metric> <verdict> "<note>"
```

## Implementation Ownership

- `core/pipeline.py`: orchestration only.
- `core/decision.py`: candidate scoring, beam/variant planning, and KEEP/MOVE_ON/REVERT judgment.
- `strategies/candidates.py`: Candidate metadata registry.
- `strategies/actions.py`: Action metadata aligned with Candidate `action_id`.
- `executors/patch_executor.py`: `Candidate.action_id` dispatch.
- `executors/patch_applier.py`: patch check/apply/revert mechanics.
- `reports/recorder.py`: persist already-produced evidence.
- `tools/profile.py`: model-level profile capture and report loading.
- `tools/verify.py`: full-model verification command planning and result loading.
- `strategies/operator/`: optional operator drilldown commands and artifact readers.

## Operating Rules

- Prefer model-level cleanup/fusion/graph/KV/parallel/communication/quantization passes before custom operator drilldown.
- Apply one focused patch per experiment.
- Correctness failure skips performance acceptance and reverts.
- Measure failure or after-analysis failure records an explicit failure stage and reverts.
- Keep machine-readable records as the source of truth: `result.json`, `state_after.json`, `timeline.json`, `patch_points.md`, and before/after evidence manifests.
- Do not write to read-only model source directories.
