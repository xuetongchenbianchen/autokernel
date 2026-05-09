# Agents Workspace

This directory is now scoped to **model_level_pipeline** development.

The older multi-agent batch AutoKernel workflow has been removed from active
files. Useful lessons were distilled into `.agents/MODEL_LEVEL_PIPELINE_NOTES.md`
and `.agents/SKILLS_CONSOLIDATED.md`.

## Active Focus

Primary development target:

```text
model_level_pipeline/
```

Current goal:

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

## Required Read Order

1. `.agents/README.md`
2. `README.md`
3. `program.md`
4. `model_level_pipeline/README.md`
5. `model_level_pipeline/HANDOFF.md`
6. `.agents/MODEL_LEVEL_PIPELINE_NOTES.md`

## Active Skills

Global skills may be installed in `$CODEX_HOME/skills`, but they are not active
for this repository by default. For normal work, follow this project allowlist
first. Load any other global skill only when the human explicitly names it, or
when this file or the repository `AGENTS.md` adds a specific routing entry for
the current task.

The skill structure follows the `skills/<skill-name>/SKILL.md` convention used
by Ascend agent skill collections. See `.agents/skills/README.md` for the compact
index, and `.agents/SKILLS_CONSOLIDATED.md` for the consolidation notes that
motivated the split.

Selected full global skills are linked, not copied, under
`.agents/skills/external/`. These links point to the user's global Codex skill
store and are available when a task needs the complete upstream workflow for
profiling, anomaly analysis, `torch_npu`, benchmark acceptance, serving, or
quantization. The same external routing is used for cross-cutting Codex workflow
skills such as `/goal` prompt construction.

Use only the active skills below by default:

```text
.agents/skills/npu-full-model-optimization-pipeline/SKILL.md
.agents/skills/npu-full-model-profiling/SKILL.md
.agents/skills/model-level-patch-recording/SKILL.md
.agents/skills/npu-operator-fusion/SKILL.md
.agents/skills/npu-operator-drilldown/SKILL.md
.agents/skills/ascend-host-compile-env/SKILL.md
```

Routing:

- Full model-level optimization pipeline, closed-loop runner, decision lifecycle, and
  end-to-end acceptance:
  `.agents/skills/npu-full-model-optimization-pipeline/SKILL.md`
- Analysis, profiling, bottleneck attribution, and opportunity ranking:
  `.agents/skills/npu-full-model-profiling/SKILL.md`
- Patch execution, rollback, recorder/session layout, result evidence, and
  `patch_points.md`:
  `.agents/skills/model-level-patch-recording/SKILL.md`
- Concrete fused-op handler work such as RMSNorm, SwiGLU, RoPE, or attention fusion:
  `.agents/skills/npu-operator-fusion/SKILL.md`
- Controlled single-operator extract/bench/orchestrate drilldown:
  `.agents/skills/npu-operator-drilldown/SKILL.md`
- Ascend host, `torch_npu`, CANN, uv, or compile/runtime environment repair:
  `.agents/skills/ascend-host-compile-env/SKILL.md`
- `/goal` prompt drafting, review, refinement, or long-running Codex objective
  design:
  `.agents/skills/external/goal-prompt-builder/SKILL.md`

External full-skill routing:

- Profiling/trace/anomaly evidence:
  `.agents/skills/external/profiling-analysis/SKILL.md`,
  `.agents/skills/external/ascend-profiling-anomaly/SKILL.md`,
  `.agents/skills/external/mindstudio_profiler_data_check/SKILL.md`
- `torch_npu` API and static NPU adaptation review:
  `.agents/skills/external/torch_npu/SKILL.md`,
  `.agents/skills/external/npu-adapter-reviewer/SKILL.md`
- Benchmark, serving, and communication measurement:
  `.agents/skills/external/vllm-bench-serve/SKILL.md`,
  `.agents/skills/external/ais-bench/SKILL.md`,
  `.agents/skills/external/npu-op-benchmark/SKILL.md`,
  `.agents/skills/external/torch-npu-comm-test/SKILL.md`,
  `.agents/skills/external/hccl-test/SKILL.md`
- Quantization workflow:
  `.agents/skills/external/msmodelslim/SKILL.md`,
  `.agents/skills/external/msmodelslim-model-analysis/SKILL.md`,
  `.agents/skills/external/msmodelslim-model-adapt/SKILL.md`
- Goal prompt workflow:
  `.agents/skills/external/goal-prompt-builder/SKILL.md`

Use the external skills as complete reference workflows without editing them
through the repository symlinks.

## Active Layout

```text
.agents/
  README.md
  SKILLS_CONSOLIDATED.md
  MODEL_LEVEL_PIPELINE_NOTES.md
  skills/
    README.md
    ascend-host-compile-env/
    model-level-patch-recording/
    npu-full-model-optimization-pipeline/
    npu-full-model-profiling/
    npu-operator-drilldown/
    npu-operator-fusion/
    external/
      profiling-analysis -> ../../../../../.codex/skills/profiling-analysis
      ...
```

## Constraints

- Treat `program.md` as the repository-level source of truth when it is more
  specific than this file.
- For current work, prefer editing only `model_level_pipeline/` and its tests.
- Avoid changing fixed full-model verification harnesses unless explicitly
  requested: `verify.py` and `reference.py`. The old root single-operator
  AutoKernel scripts are not part of the active model-level dependency path.
- Do not write to read-only model source directories such as `/mnt/model/lcw`.
- Keep generated runtime artifacts under `workspace/`,
  `model_level_pipeline` workspaces, or other explicit output directories.
