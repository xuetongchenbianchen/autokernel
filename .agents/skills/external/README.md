# External Skill Links

This directory links selected full Codex skills from:

```text
/mnt/model/experiments/users/test7_1/.codex/skills/
```

The links are intentional. They make the original complete skills available to
this repository without copying their contents into `autokernel/`.

## Use Rules

- Treat these as external reference skills, not as repository-owned source.
- Do not edit files through these symlinks unless the human explicitly asks to
  modify the global Codex skill.
- Prefer the repository-local active skills first. Load an external skill only
  when the current `model_level_pipeline` task needs that capability.
- If an external symlink is broken, fall back to the project-local active skill
  and report the missing external source briefly.

## Linked Skills

Profiling, trace, and anomaly analysis:

```text
profiling-analysis
profiling-analysis-computing
profiling-analysis-communication
profiling-analysis-hostbound
ascend-profiling-anomaly
mindstudio_profiler_data_check
ai4s-profiling
```

`torch_npu` and model/NPU adaptation:

```text
torch_npu
npu-adapter-reviewer
```

Benchmark and serving acceptance:

```text
vllm-bench-serve
ais-bench
npu-op-benchmark
vllm-ascend
vllm-ascend-server
torch-npu-comm-test
hccl-test
```

Quantization:

```text
msmodelslim
msmodelslim-model-analysis
msmodelslim-model-adapt
```
