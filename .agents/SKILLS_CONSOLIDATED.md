# Consolidated Active Skills

This file is the working consolidation of the repository-local active skills
before reorganizing them into smaller project skills.

Scope:

- Included: `.agents/skills/*/SKILL.md` that are active for current
  `model_level_pipeline/` work.
- Included references/scripts by summary when they are support material.
- Excluded: removed legacy batch AutoKernel assets, because repository routing
  now keeps only current `model_level_pipeline/` skills active.
- External reference: the GitCode `Ascend/agent-skills/skills` layout is used
  only as structural inspiration: `skills/<skill-name>/SKILL.md`, optional
  `references/`, `scripts/`, and `agents/openai.yaml`.

## Current Project Need

The active project is not the old single-kernel AutoKernel loop. It is a
model-level closed loop:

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

Useful skill boundaries for this project:

1. Full-model pipeline lifecycle and strategy registry.
2. Profiling, trace evidence, bottleneck classification, and opportunity ranking.
3. Patch action execution, rollback, session layout, and evidence recording.
4. Concrete Ascend fused-op model patch patterns.
5. Single-operator drilldown as a controlled sub-loop.
6. Host Ascend compile/runtime environment repair.

## Source Skill: npu-full-model-optimization-pipeline

Original intent:

- Full-model NPU optimization pipeline.
- Combine fusion, parallel strategy, communication overlap, and end-to-end
  validation.
- Start from profiling evidence, then choose optimization families.

Useful content retained:

- Optimize model-level first; single-op optimization is only a branch.
- Keep correctness and end-to-end latency as acceptance gates.
- Optimization families:
  - copy/cast/layout cleanup
  - NPU fused attention
  - fused MLP/SwiGLU
  - fused add/rmsnorm
  - rotary fusion
  - tensor/pipeline parallel
  - communication overlap
- Record each phase with baseline, optimized metric, correctness, and speedup.
- Existing helper script:
  - `.agents/skills/npu-full-model-optimization-pipeline/scripts/run_full_optimization.sh`

Original issues to refine:

- It referenced older `optimizer/npu_model_optimizer.py` commands as a mainline,
  while the active code now routes through `model_level_pipeline/`.
- It mixed lifecycle orchestration, profiling, fusion details, parallel/comm,
  and validation in one long skill.
- It implied broad execution capability; current code has only two concrete
  patch-based handlers and many planned actions.

Reorganized destination:

- Keep lifecycle in `npu-full-model-optimization-pipeline`.
- Move detailed profiling to `npu-full-model-profiling`.
- Move concrete patch record/rollback behavior to `model-level-patch-recording`.
- Move operator fusion implementation patterns to `npu-operator-fusion`.
- Move single-op loop to `npu-operator-drilldown`.

## Source Skill: npu-full-model-profiling

Original intent:

- Analyze the full compute graph rather than only the slowest individual op.
- Classify bottlenecks and produce model-level opportunities.

Useful content retained:

- Evidence dimensions:
  - operator time distribution
  - memory access and roofline
  - operator sequence/fusion opportunities
  - communication/computation serialization
  - Amdahl-style end-to-end gain estimate
- Patterns to detect:
  - Linear -> Activation -> Linear
  - QKV -> reshape -> attention
  - LayerNorm/RMSNorm chains
  - residual add -> norm
  - AllReduce followed by compute
- Output should rank model-level candidates and mention when isolation tests are
  needed.

Original issues to refine:

- Hardware constants differed across notes; keep them as rough reference rather
  than hard truth.
- It used standalone shell snippets as the primary interface; active code has
  `model_level_pipeline/tools/*` readers and command builders.

Reorganized destination:

- `npu-full-model-profiling/SKILL.md` should focus on run artifact/profile
  reading, `AnalysisReport`, candidate tag attribution, and opportunity ranking.

## Source Skill: npu-operator-fusion

Original intent:

- Implement Ascend NPU fused-op substitutions that remove HBM round trips.

Useful content retained:

- Fusion is valuable when it removes intermediate tensor writes/reads and kernel
  launches.
- Candidate implementation patterns:
  - `torch_npu.npu_rms_norm`
  - `torch_npu.npu_add_rms_norm`
  - `torch_npu.npu_swiglu`
  - `torch_npu.npu_rotary_mul`
  - `torch_npu.npu_fusion_attention`
- Guardrails:
  - verify shapes/layout before using fused attention
  - cache masks/cos/sin on NPU
  - measure SwiGLU cat overhead
  - fallback on unsupported shapes/runtime errors
  - accept only after full-model correctness and end-to-end improvement

Original issues to refine:

- It mixed direct model rewrite advice with lower-level custom operator wording.
- It did not mention this repo's `ActionDispatcher`, `Candidate.action_id`, or
  explicit patch file requirement.

Reorganized destination:

- `npu-operator-fusion/SKILL.md` becomes the patch-pattern guide for concrete
  fused-op handlers/patches.
- Detailed snippets move to `references/fusion-patterns.md`.

## Source Skill: ascend-host-compile-env

Original intent:

- Diagnose host Ascend NPU environment issues when device visibility is fine but
  `torch_npu` fused op compilation/call fails.

Useful content retained:

- Check order:
  - host NPU with `npu-smi info`
  - `set_env.sh`
  - project `.venv`
  - `import torch_npu`
  - `torch.npu.is_available()`
  - minimal fused-op repro
- EC0010 / ACL 500001 / missing Python module errors are environment issues
  until proven otherwise.
- Add missing dependencies to the project `pyproject.toml` `ascend` extra, then
  run project sync scripts.
- Support files:
  - `scripts/check_ascend_host_env.py`
  - `references/host-compile-checklist.md`

Reorganized destination:

- Keep as `ascend-host-compile-env`.
- Slightly tighten routing and commands, but do not split because it is already
  focused.

## Newly Extracted Skill: model-level-patch-recording

Reason for extraction:

- Current `HANDOFF.md` says recorder/session layout, action handle extraction,
  failure-stage recording, patch snapshots, and `patch_points.md` are central
  and easy to regress.

Core facts:

- `run_dir`, `before_run_dir`, and `after_run_dir` are read-only evidence.
- `repo_dir` / `patch_repo` is the mutable patch target.
- `workspace` is pipeline-owned output.
- Recorder must not rerun analysis, verify, measure, parse patches, move
  backups, or decide revert behavior.
- Recorder persists evidence already present on `Experiment` / `Result` /
  `ActionHandle`.
- `JsonExperimentRecorder(workspace, session_paths=...)` enables the stable
  session layout.
- `patch_points.md` is the Markdown index of planned/applied/kept/reverted/
  blocked/not_implemented candidates.

Destination:

- New skill: `model-level-patch-recording`.

## Newly Extracted Skill: npu-operator-drilldown

Reason for extraction:

- Single-operator AutoKernel loops are still useful, but only as a model-level
  sub-loop when evidence shows a stable op hotspot after model-level passes.

Core facts:

- `operator.custom_kernel` and selected candidates with `op_level_drilldown`
  can enter the drilldown path.
- Tool order:
  - `model_level_pipeline.strategies.operator.extract`
  - `model_level_pipeline.strategies.operator.orchestrate next`
  - `model_level_pipeline.strategies.operator.bench`
  - `model_level_pipeline.strategies.operator.orchestrate record`
  - final `tools.verify.py` at full-model level
- A single-op speedup is not an acceptance decision.

Destination:

- New skill: `npu-operator-drilldown`.

## Resulting Skill Map

```text
.agents/skills/
  README.md
  npu-full-model-optimization-pipeline/
    SKILL.md
    references/lifecycle.md
    scripts/run_full_optimization.sh
    agents/openai.yaml
  npu-full-model-profiling/
    SKILL.md
    references/evidence-classification.md
    agents/openai.yaml
  model-level-patch-recording/
    SKILL.md
    references/session-layout.md
    agents/openai.yaml
  npu-operator-fusion/
    SKILL.md
    references/fusion-patterns.md
    agents/openai.yaml
  npu-operator-drilldown/
    SKILL.md
    references/single-op-loop.md
    agents/openai.yaml
  ascend-host-compile-env/
    SKILL.md
    references/host-compile-checklist.md
    scripts/check_ascend_host_env.py
    agents/openai.yaml
```

## Routing Summary

- Closed-loop orchestration, Candidate registry, decision lifecycle:
  `npu-full-model-optimization-pipeline`
- Run artifacts, profile/trace analysis, bottleneck attribution:
  `npu-full-model-profiling`
- Patch application, rollback, result/session recording:
  `model-level-patch-recording`
- RMSNorm/SwiGLU/RoPE/fused attention patch implementation:
  `npu-operator-fusion`
- Extract/bench/orchestrate single-op sub-loop:
  `npu-operator-drilldown`
- Ascend host compile/runtime environment repair:
  `ascend-host-compile-env`
