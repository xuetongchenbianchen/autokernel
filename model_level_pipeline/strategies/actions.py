"""Action registry aligned with static optimization Candidates."""

from __future__ import annotations

from model_level_pipeline.core.schema import ActionSpec


ACTION_REGISTRY: dict[str, ActionSpec] = {
    "memory.copy_cast_cleanup": ActionSpec(
        "memory.copy_cast_cleanup",
        "memory",
        status="implemented",
        apply_ref="strategies/handlers/memory.py:CopyCastCleanupHandler",
        revert_ref="strategies/handlers/memory.py:CopyCastCleanupHandler.revert",
    ),
    "memory.layout_cleanup": ActionSpec("memory.layout_cleanup", "memory", apply_ref="strategies/candidates.py:memory.layout_cleanup"),
    "attention.attention_layout": ActionSpec("attention.attention_layout", "attention", apply_ref="strategies/candidates.py:attention.attention_layout"),
    "attention.npu_fusion_attention": ActionSpec("attention.npu_fusion_attention", "attention", apply_ref="strategies/candidates.py:attention.npu_fusion_attention"),
    "attention.mask_cache": ActionSpec(
        "attention.mask_cache",
        "attention",
        status="implemented",
        apply_ref="strategies/handlers/attention.py:AttentionMaskCacheHandler",
        revert_ref="strategies/handlers/attention.py:AttentionMaskCacheHandler.revert",
    ),
    "operator.fused_rmsnorm": ActionSpec(
        "operator.fused_rmsnorm",
        "operator",
        status="implemented",
        apply_ref="strategies/handlers/operator.py:FusedRmsNormHandler",
        revert_ref="strategies/handlers/operator.py:FusedRmsNormHandler.revert",
    ),
    "operator.fused_swiglu": ActionSpec(
        "operator.fused_swiglu",
        "operator",
        status="implemented",
        apply_ref="strategies/handlers/operator.py:FusedSwiGLUHandler",
        revert_ref="strategies/handlers/operator.py:FusedSwiGLUHandler.revert",
    ),
    "operator.fused_rope": ActionSpec("operator.fused_rope", "operator", apply_ref="strategies/candidates.py:operator.fused_rope"),
    "operator.custom_kernel": ActionSpec("operator.custom_kernel", "operator", apply_ref="strategies/operator/drilldown.py:operator_drilldown"),
    "operator.op_replacement": ActionSpec("operator.op_replacement", "operator", apply_ref="strategies/candidates.py:operator.op_replacement"),
    "kv_cache.cache_layout": ActionSpec("kv_cache.cache_layout", "kv_cache", apply_ref="strategies/candidates.py:kv_cache.cache_layout"),
    "kv_cache.decode_path": ActionSpec("kv_cache.decode_path", "kv_cache", apply_ref="strategies/candidates.py:kv_cache.decode_path"),
    "kv_cache.paged_cache": ActionSpec("kv_cache.paged_cache", "kv_cache", apply_ref="strategies/candidates.py:kv_cache.paged_cache"),
    "communication.allreduce_overlap": ActionSpec("communication.allreduce_overlap", "communication", apply_ref="strategies/candidates.py:communication.allreduce_overlap"),
    "communication.hccl_tuning": ActionSpec("communication.hccl_tuning", "communication", apply_ref="strategies/candidates.py:communication.hccl_tuning"),
    "parallel.tensor_parallel": ActionSpec("parallel.tensor_parallel", "parallel", apply_ref="strategies/candidates.py:parallel.tensor_parallel"),
    "parallel.pipeline_parallel": ActionSpec("parallel.pipeline_parallel", "parallel", apply_ref="strategies/candidates.py:parallel.pipeline_parallel"),
    "graph.module_rewrite": ActionSpec("graph.module_rewrite", "graph", apply_ref="strategies/candidates.py:graph.module_rewrite"),
    "graph.graph_fusion": ActionSpec("graph.graph_fusion", "graph", apply_ref="strategies/candidates.py:graph.graph_fusion"),
    "graph.torch_compile": ActionSpec("graph.torch_compile", "graph", apply_ref="strategies/candidates.py:graph.torch_compile"),
    "quantization.dtype_policy": ActionSpec("quantization.dtype_policy", "quantization", apply_ref="strategies/candidates.py:quantization.dtype_policy"),
    "quantization.weight_quant": ActionSpec("quantization.weight_quant", "quantization", apply_ref="strategies/candidates.py:quantization.weight_quant"),
    "quantization.kv_cache_quant": ActionSpec("quantization.kv_cache_quant", "quantization", apply_ref="strategies/candidates.py:quantization.kv_cache_quant"),
    "serving.batching": ActionSpec("serving.batching", "serving", apply_ref="strategies/candidates.py:serving.batching"),
    "serving.scheduler": ActionSpec("serving.scheduler", "serving", apply_ref="strategies/candidates.py:serving.scheduler"),
}


def all_actions() -> dict[str, ActionSpec]:
    return dict(ACTION_REGISTRY)


def get_action(action_id: str) -> ActionSpec | None:
    return ACTION_REGISTRY.get(action_id)
