# Model-Level Pipeline Notes

These notes preserve useful lessons from the removed batch AutoKernel workflow
without keeping the old routing active.

Use this file as lightweight context for current `model_level_pipeline/`
development. Historical source files are intentionally not kept in the active
agent tree.

## Current Direction

The active system is no longer a multi-agent batch runner. The main target is:

```text
model_level_pipeline/
```

The pipeline should optimize at model level first, and only drill down to
single-operator AutoKernel loops when full-model evidence still points to a
stable op hotspot.

## Path Boundaries

- Treat model source directories such as `/mnt/model/lcw/.../adaptations` as
  read-only.
- Keep mutable patch targets separate from evidence directories:
  - `run_dir`, `before_run_dir`, `after_run_dir`: read-only evidence.
  - `repo_dir` / `patch_repo`: writable repository where patches are applied.
  - `workspace`: pipeline-owned records, logs, session state, and reports.
- Prefer relative paths inside generated JSON when referencing files under a
  pipeline session or model run directory.

## Artifact Habits Worth Keeping

Machine-readable records are the source of truth:

```text
result.json
state_after.json
timeline.json
patch_points.md
before/analysis_source.json
before/run_artifacts/manifest.json
after/analysis_source.json
after/run_artifacts/manifest.json
```

For historical model-run folders, these names may also appear:

```text
.status.json
optimization_result.json
optimization_experiments_summary.json
experiments/*.json
```

Current `model_level_pipeline` code should not depend on the old batch layout,
but its readers should tolerate these artifacts as evidence inputs.

## Verification Gate

Do not accept a patch just because a single op is faster.

A patch is acceptable only when the full model passes correctness and the
primary end-to-end metric improves beyond the configured threshold.

Historical default gates:

```text
run returncode == 0
compare/verify returncode == 0
cosine_similarity >= 0.999
after latency < before latency
```

For current code, enforce the equivalent through:

```text
verify_fn -> correctness_pass
measure_fn / after_analysis_fn -> after metrics
DecisionEngine.judge_result -> KEEP / MOVE_ON / REVERT
```

Correctness failure must skip performance acceptance and revert.

## Useful Fusion Experience

Common Ascend NPU patch families that produced useful historical results:

```text
torch_npu.npu_rms_norm
torch_npu.npu_swiglu
torch_npu.npu_rotary_mul
torch_npu.npu_fusion_attention
TASK_QUEUE_ENABLE
copy/cast/device/layout cleanup
```

Implementation order for current handler work:

1. `operator.fused_rmsnorm`
2. `operator.fused_swiglu`
3. `operator.fused_rope`
4. `attention.npu_fusion_attention`

Rationale: RMSNorm is the lowest-risk vertical slice for proving the real
closed loop. Attention has larger upside but more layout, mask, prefill/decode,
and numerical risk.

## SwiGLU Caution

`npu_swiglu` commonly requires concatenating gate and up projections:

```python
gate = self.gate_proj(x)
up = self.up_proj(x)
gate_up = torch.cat([gate, up], dim=-1)
out = self.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))
```

Always measure an ablation because `torch.cat` can offset some of the fused-op
benefit. Keep SwiGLU only when full-model latency improves with correctness
preserved.

## RoPE Shape Pattern

For Transformers Llama-style `apply_rotary_pos_emb(q, k, cos, sin,
unsqueeze_dim=1)`, historical shape expectations were:

```text
q/k:     [batch, heads, seq, head_dim]
cos/sin: [batch, seq, head_dim]
```

Patch shape pattern:

```python
cos_b = cos.unsqueeze(unsqueeze_dim).to(device=q.device, dtype=q.dtype)
sin_b = sin.unsqueeze(unsqueeze_dim).to(device=q.device, dtype=q.dtype)
q_embed = torch_npu.npu_rotary_mul(q, cos_b, sin_b, rotary_mode="half")
k_embed = torch_npu.npu_rotary_mul(k, cos_b.to(k.device), sin_b.to(k.device), rotary_mode="half")
```

Use fallback to the original implementation on unsupported shapes or runtime
errors.

## Experiment Records

Keep each optimization attempt independent and reviewable. A useful experiment
record includes:

```json
{
  "schema_version": 1,
  "experiment": "experiment_002_rotary_patch",
  "status": "completed",
  "config": {
    "label": "npu_rms_norm + npu_swiglu + npu_rotary_mul",
    "patches": {"rmsnorm": true, "swiglu": true, "rotary": true}
  },
  "metrics": {
    "latency_s": 3.6055,
    "ttft_ms": 134.19,
    "tpot_ms": 385.7
  },
  "compare": {"cosine_similarity": 0.9999138712882996},
  "trace_summary": {"selected_ops_ms": {}},
  "files": {}
}
```

The current recorder should prefer its session layout, but the principle is the
same: patch evidence, correctness, performance, before/after analysis, and
verdict should be traceable without rereading large logs.

## Historical Reference Result

Historical model: `01-ai/Yi-1.5-34B-Chat`

Historical best patch:

```text
npu_rms_norm + npu_swiglu + npu_rotary_mul + TASK_QUEUE_ENABLE
```

Historical metrics:

```text
before: 4.2174s
after:  3.6055s
speedup: 1.169713x
cosine_similarity: 0.9999138712882996
best_experiment: experiment_002_rotary_patch
```

These are reference memories only. Re-read the actual run JSON before using
them as evidence in a current experiment.
