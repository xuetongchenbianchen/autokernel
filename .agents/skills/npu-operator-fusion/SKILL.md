---
name: npu-operator-fusion
description: Ascend NPU fused-op patch 技能。用于在 model_level_pipeline 中实现或审查 RMSNorm、SwiGLU、RoPE、attention mask/fusion 等具体模型 patch，并通过 ActionDispatcher、显式 patch、全模型 verify/measure 验收。
---

# NPU Operator Fusion

Use this skill for concrete Ascend fused-op patch work such as RMSNorm, SwiGLU,
RoPE, attention mask caching, or `torch_npu.npu_fusion_attention`.

## Project Fit

Fusion patches are model-level experiments. They should enter through a
Candidate `action_id`, explicit patch file, and `ActionDispatcher` unless the
user explicitly asks for manual model editing.

Relevant Candidates:

- `operator.fused_rmsnorm`
- `operator.fused_swiglu`
- `operator.fused_rope`
- `attention.mask_cache`
- `attention.npu_fusion_attention`
- `attention.attention_layout`

Currently implemented patch-based handlers:

- `memory.copy_cast_cleanup`
- `attention.mask_cache`

Other fused-op actions may be registered but not implemented. Add handlers and
tests before treating them as executable.

## Fusion Priority

Prefer low-risk vertical slices first:

1. RMSNorm fusion
2. SwiGLU fusion
3. RoPE fusion
4. attention mask cache / attention layout
5. `npu_fusion_attention`

Attention can have higher upside, but shape/layout/mask/prefill/decode risks
are larger.

## Implementation Rules

- Prove the hotspot from trace/profile evidence first.
- Patch only the mutable `repo_dir` / `patch_repo`, not run artifacts or model
  source directories.
- Keep fallback to original implementation for unsupported shapes/runtime
  errors.
- Preserve dtype/device/layout expectations explicitly.
- Measure cat/split/layout conversion overhead; fused op benefit can disappear
  if the patch adds copies.
- Accept only after full-model correctness and end-to-end metric improvement.

## Common Ascend Fused Ops

Use these when valid for the model and installed `torch_npu` version:

```text
torch_npu.npu_rms_norm
torch_npu.npu_add_rms_norm
torch_npu.npu_swiglu
torch_npu.npu_rotary_mul
torch_npu.npu_fusion_attention
```

If a fused op fails at first call with ACL/TE/import errors while basic NPU is
visible, load `../ascend-host-compile-env/SKILL.md` before changing patch logic.

## Validation

Minimum validation for a concrete fusion patch:

```bash
python -m pytest model_level_pipeline/tests
python -m compileall -q model_level_pipeline
```

For real model experiments, full-model `verify_fn` or the configured full-model verify command
must pass before measuring/accepting. Op-level success is supporting evidence
only.

## References

- `references/fusion-patterns.md`: concrete RMSNorm/SwiGLU/RoPE/attention
  patterns and cautions.
