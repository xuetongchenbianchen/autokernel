# Fusion Patterns

## General Patch Shape

Use a narrow patch that:

1. imports `torch_npu` only where the model already depends on NPU execution or
   where fallback keeps CPU/GPU paths intact
2. checks shape/layout/device requirements before calling the fused op
3. falls back to the original implementation on unsupported shapes or runtime
   errors
4. avoids new `.to()`, `.contiguous()`, `cat`, or layout churn in the hot path
5. records before/after full-model correctness and latency

## RMSNorm

Trace signal:

```text
pow -> mean -> rsqrt -> mul
```

Patch idea:

```python
import torch_npu

def fused_rms_norm(x, weight, eps):
    try:
        return torch_npu.npu_rms_norm(x, weight, eps)[0]
    except Exception:
        variance = x.pow(2).mean(-1, keepdim=True)
        return weight * x * torch.rsqrt(variance + eps)
```

Notes:

- Keep `weight` on the same device/dtype as `x`.
- Confirm the return shape for the installed `torch_npu`; some ops return a
  tuple.
- RMSNorm is the preferred first fused-op vertical slice.

## Add + RMSNorm

Patch idea:

```python
import torch_npu

def fused_add_rms_norm(x, residual, weight, eps):
    try:
        normed, residual_out = torch_npu.npu_add_rms_norm(x, residual, weight, eps=eps)
        return normed, residual_out
    except Exception:
        residual_out = x + residual
        variance = residual_out.pow(2).mean(-1, keepdim=True)
        return weight * residual_out * torch.rsqrt(variance + eps), residual_out
```

Notes:

- Validate semantic ordering; some models use pre-norm and some use post-norm.
- Do not fuse across dropout/training-only behavior unless inference-only scope
  is explicit.

## SwiGLU

Typical source:

```python
gate = self.gate_proj(x)
up = self.up_proj(x)
hidden = torch.nn.functional.silu(gate) * up
out = self.down_proj(hidden)
```

Patch idea:

```python
import torch
import torch_npu

gate = self.gate_proj(x)
up = self.up_proj(x)
try:
    hidden = torch_npu.npu_swiglu(torch.cat([gate, up], dim=-1), dim=-1)
except Exception:
    hidden = torch.nn.functional.silu(gate) * up
out = self.down_proj(hidden)
```

Caution:

- `torch.cat([gate, up], dim=-1)` can offset the fused-op gain. Measure it.
- If gate/up projections can be produced already packed, that is a separate,
  higher-risk module rewrite and should be tested independently.

## RoPE

Historical Llama-style shapes:

```text
q/k:     [batch, heads, seq, head_dim]
cos/sin: [batch, seq, head_dim]
```

Patch idea:

```python
import torch_npu

cos_b = cos.unsqueeze(unsqueeze_dim).to(device=q.device, dtype=q.dtype)
sin_b = sin.unsqueeze(unsqueeze_dim).to(device=q.device, dtype=q.dtype)
try:
    q_embed = torch_npu.npu_rotary_mul(q, cos_b, sin_b, rotary_mode="half")
    k_embed = torch_npu.npu_rotary_mul(k, cos_b.to(k.device), sin_b.to(k.device), rotary_mode="half")
except Exception:
    q_embed, k_embed = original_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
```

Notes:

- Cache `cos`/`sin` on NPU if they are rebuilt or copied every step.
- Avoid complex dtype implementations on Ascend hot paths unless already proven
  stable.

## Attention Mask Cache

Trace signal:

```text
mask construction
aten::to / cast
contiguous / copy
attention mask repeated every forward/decode step
```

Patch direction:

- cache mask tensors keyed by device, dtype, sequence shape, causal mode
- keep cache invalidation explicit
- avoid storing enormous per-request masks indefinitely
- ensure prefill/decode shapes are separate keys

This is one of the currently implemented patch-handler actions:

```text
attention.mask_cache
```

## NPU Fusion Attention

Patch idea:

```python
import math
import torch_npu

out = torch_npu.npu_fusion_attention(
    query,
    key,
    value,
    head_num=num_heads,
    input_layout="BNSD",
    scale=1.0 / math.sqrt(head_dim),
    atten_mask=causal_mask,
    sparse_mode=0,
)
```

Cautions:

- Confirm expected input layout (`BNSD` or `BSH`) for the installed
  `torch_npu`.
- Scale must match the original attention math.
- Mask dtype, shape, and sparse mode are common correctness failure points.
- Layout conversion can erase speedup; measure before/after trace.
- Separate prefill and decode behavior.

## Verification Checklist

For every fused-op patch:

- trace hotspot existed before patch
- patch modifies writable model repo only
- fallback path exists
- full-model correctness passes
- primary latency/throughput improves
- after trace shows the target hotspot/copy path changed
- recorder captures patch snapshot and verdict
