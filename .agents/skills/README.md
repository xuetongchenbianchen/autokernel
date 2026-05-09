# Project Skills

Repository-local skills for the active `model_level_pipeline/` work.

This layout follows the simple `skills/<skill-name>/SKILL.md` convention used by
Ascend agent skill collections: every skill is self-contained, with optional
`references/`, `scripts/`, and `agents/openai.yaml` support files.

## Active Skill Map

| Skill | Use When | Main Files |
| --- | --- | --- |
| `npu-full-model-optimization-pipeline` | Closed-loop lifecycle, Candidate/Action registry, plan/apply/verify/measure/record decisions | `SKILL.md`, `references/lifecycle.md` |
| `npu-full-model-profiling` | Run artifact reading, trace/profile analysis, bottleneck classification, opportunity ranking | `SKILL.md`, `references/evidence-classification.md` |
| `model-level-patch-recording` | Patch application evidence, rollback behavior, recorder/session layout, `patch_points.md` | `SKILL.md`, `references/session-layout.md` |
| `npu-operator-fusion` | Implement or review concrete RMSNorm, SwiGLU, RoPE, fused-attention model patches | `SKILL.md`, `references/fusion-patterns.md` |
| `npu-operator-drilldown` | Enter controlled extract/bench/orchestrate single-op loop from model-level evidence | `SKILL.md`, `references/single-op-loop.md` |
| `ascend-host-compile-env` | Repair host Ascend `torch_npu` compile/runtime environment failures | `SKILL.md`, `references/host-compile-checklist.md`, `scripts/check_ascend_host_env.py` |

## External Full-Skill Links

Some broader Ascend/Codex skills are useful to `model_level_pipeline`, but they
should not be copied into this repository. They are linked under
`external/<skill-name>` from the user's global Codex skill store:

```text
.agents/skills/external/
```

Use them as complete reference skills when a task needs their domain-specific
workflow:

| External Skill Group | Linked Skills | Model-Level Use |
| --- | --- | --- |
| Profiling / trace / anomaly | `profiling-analysis`, `profiling-analysis-computing`, `profiling-analysis-communication`, `profiling-analysis-hostbound`, `ascend-profiling-anomaly`, `mindstudio_profiler_data_check`, `ai4s-profiling` | Evidence ingestion, trace validation, bottleneck classification, wait-anchor/hostbound/anomaly facts |
| `torch_npu` / NPU adaptation | `torch_npu`, `npu-adapter-reviewer` | Fused-op handler implementation, NPU API guidance, static patch-candidate review |
| Benchmark / serving acceptance | `vllm-bench-serve`, `ais-bench`, `npu-op-benchmark`, `vllm-ascend`, `vllm-ascend-server`, `torch-npu-comm-test`, `hccl-test` | End-to-end serving metrics, single-op/communication benchmark evidence, deployment-backed measurement hooks |
| Quantization | `msmodelslim`, `msmodelslim-model-analysis`, `msmodelslim-model-adapt` | Future `quantization.*` candidates, sensitive-layer analysis, model adapter and calibration workflow |
| Codex goal prompts | `goal-prompt-builder` | Drafting, reviewing, or refining `/goal` commands and long-running Codex objectives |

These links are not the default first stop. Start with the project-local active
skills, then load the relevant external skill when a concrete task reaches that
domain.

## Routing Order

1. For any model-level work, start with
   `npu-full-model-optimization-pipeline`.
2. If the task is mostly evidence analysis, also load
   `npu-full-model-profiling`.
3. If the task changes apply/revert/record/session behavior, also load
   `model-level-patch-recording`.
4. If the task implements a concrete fused operator patch, also load
   `npu-operator-fusion`.
5. If the task intentionally drills into a single operator benchmark loop, also
   load `npu-operator-drilldown`.
6. If `torch_npu`/CANN/ACL errors block execution, load
   `ascend-host-compile-env`.
7. If the task needs fuller upstream workflows for profiling, anomaly analysis,
   benchmark acceptance, serving, communication, or quantization, load the
   matching symlinked skill from `.agents/skills/external/`.
8. If the task is about drafting, reviewing, or refining `/goal` commands or
   persistent Codex objectives, load
   `.agents/skills/external/goal-prompt-builder/SKILL.md`.

Do not use legacy batch skills for normal work. Historical lessons are preserved
in `.agents/MODEL_LEVEL_PIPELINE_NOTES.md` and
`.agents/SKILLS_CONSOLIDATED.md`.
