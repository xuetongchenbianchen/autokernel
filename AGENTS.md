# AGENTS

Start here if your agent runtime supports repository-level `AGENTS.md`.

Canonical agent entry for this repository is `.agents/README.md`.
Do not rely on `.agent/`; that legacy compatibility path is not part of the active layout.

## Current Focus

This repository is currently focused on `model_level_pipeline/` development.
Older batch AutoKernel multi-agent assets have been removed from active files;
use `.agents/MODEL_LEVEL_PIPELINE_NOTES.md` and `.agents/SKILLS_CONSOLIDATED.md`
for the preserved lessons.

## Required Read Order

1. Read `.agents/README.md` for project routing.
2. Read `README.md` for repository context and setup.
3. Read `program.md` for the canonical AutoKernel workflow and constraints.
4. Read `model_level_pipeline/README.md` for the current pipeline boundary.
5. Read `model_level_pipeline/HANDOFF.md` for latest implementation status.
6. Read `.agents/MODEL_LEVEL_PIPELINE_NOTES.md` for useful lessons preserved
   from the archived workflow.

## Task Routing

Global skills may be installed under `$CODEX_HOME/skills`, but installed does
not mean active for this repository. For normal work in this repository, use the
project routing below first. Load any other global skill only when the human
explicitly names it, or when a future project-level routing entry in this file
or `.agents/README.md` explicitly allows it for the current task.

Repository-local skills are organized like Ascend agent skill collections:
`.agents/skills/<skill-name>/SKILL.md`, with optional `references/`, `scripts/`,
and `agents/openai.yaml`. See `.agents/skills/README.md` for the index and
`.agents/SKILLS_CONSOLIDATED.md` for the consolidation notes.

Some complete global skills are linked, not copied, under
`.agents/skills/external/`. These symlinks make the original global skill
folders available to repository routing without duplicating content. Treat them
as external references and do not edit through the symlink unless explicitly
asked to modify the global skill itself.

- For model-level optimization lifecycle, closed-loop orchestration, decision,
  and end-to-end pipeline work, load
  `.agents/skills/npu-full-model-optimization-pipeline/SKILL.md`.
- For profiling, trace analysis, bottleneck classification, and opportunity
  ranking, load `.agents/skills/npu-full-model-profiling/SKILL.md`.
- For patch execution, rollback, recorder/session layout, result evidence, or
  `patch_points.md`, load
  `.agents/skills/model-level-patch-recording/SKILL.md`.
- For concrete NPU fused-op implementation such as RMSNorm, SwiGLU, RoPE, or
  attention fusion handlers, load `.agents/skills/npu-operator-fusion/SKILL.md`.
- For controlled single-operator extract/bench/orchestrate drilldown, load
  `.agents/skills/npu-operator-drilldown/SKILL.md`.
- For Ascend host compile/runtime environment repair, load
  `.agents/skills/ascend-host-compile-env/SKILL.md`.
- For fuller profiling, trace, anomaly, `torch_npu`, benchmark, serving,
  communication, or quantization workflows, first load the closest project-local
  skill above, then load the matching external full skill under
  `.agents/skills/external/<skill-name>/SKILL.md`.
- For `/goal` prompt drafting, review, refinement, or long-running Codex
  objective design, load
  `.agents/skills/external/goal-prompt-builder/SKILL.md`.

External routes most relevant to `model_level_pipeline`:

- Profiling/trace/anomaly:
  `external/profiling-analysis`, `external/profiling-analysis-computing`,
  `external/profiling-analysis-communication`,
  `external/profiling-analysis-hostbound`,
  `external/ascend-profiling-anomaly`,
  `external/mindstudio_profiler_data_check`, `external/ai4s-profiling`.
- `torch_npu` and static NPU adaptation:
  `external/torch_npu`, `external/npu-adapter-reviewer`.
- Benchmark/serving/communication:
  `external/vllm-bench-serve`, `external/ais-bench`,
  `external/npu-op-benchmark`, `external/vllm-ascend`,
  `external/vllm-ascend-server`, `external/torch-npu-comm-test`,
  `external/hccl-test`.
- Quantization:
  `external/msmodelslim`, `external/msmodelslim-model-analysis`,
  `external/msmodelslim-model-adapt`.
- Goal prompts / long-running objectives:
  `external/goal-prompt-builder`.

Historical batch adaptation workflows are not available as active repository
skills. Recreate them only if explicitly requested.

## Operating Rules

- Treat `program.md` as the source of truth when this file is less specific.
- For current work, prefer modifying `model_level_pipeline/` and
  `model_level_pipeline/tests/`.
- Avoid changing fixed full-model verification harnesses unless the human
  explicitly asks for it: `verify.py` and `reference.py`. The old root
  single-operator AutoKernel scripts are not part of the active model-level
  dependency path.
- Do not write to read-only model source directories such as `/mnt/model/lcw`.
