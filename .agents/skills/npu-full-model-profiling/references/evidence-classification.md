# Evidence Classification

## Artifact Reading Rules

Treat run artifacts as evidence, not patch targets.

Path meanings:

- `run_dir`: baseline/before evidence source.
- `before_run_dir`: explicit before evidence source for an experiment.
- `after_run_dir`: evidence produced after measure.
- `profile_report_path`: optional extra profiling evidence.
- `workspace`: pipeline-owned output.

Do not copy large traces by default. Prefer manifests and paths to source
artifacts.

## Hotspot Classes

### Copy/Cast/Layout

Tokens:

```text
aten::to
aten::_to_copy
aten::copy_
aclnnCast
npu::_npu_dtype_cast
acl_memcpy_device_to_device
aclnnInplaceCopy
contiguous
transpose
permute
reshape
```

Likely Candidates:

- `memory.copy_cast_cleanup`
- `memory.layout_cleanup`
- `attention.mask_cache`

Patch direction:

- align dtype/device/layout at module boundaries
- cache masks/cos/sin/constants on NPU
- remove repeated `.to()`, `.contiguous()`, `copy_()` paths

### Attention

Tokens:

```text
scaled_dot_product_attention
npu_fusion_attention
flash_attention
flashattentionscore
attention
contiguous_d_Reshape
mask
```

Likely Candidates:

- `attention.attention_layout`
- `attention.mask_cache`
- `attention.npu_fusion_attention`
- `kv_cache.cache_layout`

Patch direction:

- audit Q/K/V layout
- keep masks device-resident and correct dtype
- separate prefill/decode path assumptions
- only use fused attention if layout conversion does not erase the gain

### RMSNorm

Tokens:

```text
rmsnorm
rms_norm
PowTensorScalar
aten::pow
aclnnPow
aten::mean
aclnnMean
aten::rsqrt
aclnnRsqrt
```

Likely Candidate:

- `operator.fused_rmsnorm`

Patch direction:

- replace decomposed pow/mean/rsqrt/mul chain with `torch_npu.npu_rms_norm`
  or fused add+rmsnorm where valid

### SwiGLU / MLP

Tokens:

```text
swiglu
aten::silu
aclnnSilu
aten::cat
aclnnCat
aten::mul
aclnnMul
```

Likely Candidate:

- `operator.fused_swiglu`

Patch direction:

- use `torch_npu.npu_swiglu`
- measure cat/split overhead separately
- consider grouped gate/up projection only after trace evidence confirms the
  cost

### Rotary / RoPE

Tokens:

```text
rotary
rope
npu_rotary_mul
RepeatInterleave
slice
aten::cat
aten::mul
```

Likely Candidate:

- `operator.fused_rope`

Patch direction:

- cache cos/sin on device
- use `torch_npu.npu_rotary_mul` on supported q/k/cos/sin shapes
- keep fallback for unsupported shapes

### Communication / Parallel

Tokens:

```text
AllReduce
Hccl
HCCL
RowParallelLinear
ColumnParallelLinear
reduce_scatter
all_gather
```

Likely Candidates:

- `communication.allreduce_overlap`
- `communication.hccl_tuning`
- `parallel.tensor_parallel`
- `parallel.pipeline_parallel`

Patch direction:

- identify serialization before overlap work
- preserve correctness around async tensor lifetimes
- validate with multi-card end-to-end metrics

### Single-Op Drilldown

Likely Candidate:

- `operator.custom_kernel`

Use only when:

- model-level cleanup/fusion was already considered, and
- a single op remains stable and material, and
- the integrated model has a path to use the optimized kernel.

## Amdahl Estimate

Use this shape for quick ranking:

```python
def amdahl_speedup(fractions_and_speedups):
    optimized = sum(f / s for f, s in fractions_and_speedups)
    remaining = 1.0 - sum(f for f, _ in fractions_and_speedups)
    return 1.0 / (remaining + optimized)
```

Example interpretation:

- 40% of latency at 1.5x local speedup gives about 1.15x model speedup.
- 5% of latency at 3x local speedup gives about 1.03x model speedup.

Prefer the larger end-to-end impact, not the most impressive local speedup.

## Report Template

```text
Model/scenario: <name or unknown>
Evidence: <run_dir/profile_report/result paths>
Primary metric: <latency/throughput if available>

Top hotspots:
1. <op/token> <ms/%> -> <candidate_id> because <reason>
2. ...

Recommended next candidate:
- Candidate: <id>
- Patch target: <model-level target>
- Expected gain: <Amdahl estimate>
- Risk: <shape/layout/correctness risk>
- Verify: <full-model verify command or pipeline verify_fn>
```
