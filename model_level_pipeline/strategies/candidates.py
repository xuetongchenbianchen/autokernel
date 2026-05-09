"""Static Candidate registry for model-level optimization decisions."""

from __future__ import annotations

from model_level_pipeline.core.schema import Candidate, Phase


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        id="memory.copy_cast_cleanup",
        name="Copy/Cast Cleanup",
        category="memory",
        target="copy_cast",
        phase=Phase.E2E,
        action_id="memory.copy_cast_cleanup",
        expected_local_speedup=1.30,
        risk=0.10,
        cost=0.20,
        prerequisites=("device:npu",),
        tags=("copy_cast_cleanup", "copy_cast", "dtype_policy", "layout_cleanup", "memory"),
        match_tokens=(
            "aten::to",
            "aten::_to_copy",
            "aten::copy_",
            "aclnnCast",
            "npu::_npu_dtype_cast",
            "acl_memcpy_device_to_device",
            "aclnnInplaceCopy",
        ),
        strategy_target="copy_cast_cleanup",
        strategy_priority=0,
        strategy_phase="model_cleanup",
        rationale=(
            "dtype/device/layout conversion and tensor copy time is model-level overhead, "
            "often caused by repeated .to(), non-contiguous layouts, or masks/caches "
            "rebuilt on the wrong device."
        ),
        suggested_action=(
            "Align dtype/device/layout at module boundaries; cache masks, cos/sin and "
            "constants on NPU; remove repeated .to()/contiguous()/copy paths before "
            "writing new kernels."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="memory.layout_cleanup",
        name="Layout Cleanup",
        category="memory",
        target="layout_transform",
        phase=Phase.E2E,
        action_id="memory.layout_cleanup",
        expected_local_speedup=1.25,
        risk=0.15,
        cost=0.25,
        prerequisites=("device:npu",),
        tags=("layout_cleanup", "layout_transform", "attention_layout", "memory"),
        match_tokens=("contiguous", "transpose", "permute", "reshape", "view", "as_strided"),
        strategy_target="layout_cleanup",
        strategy_priority=2,
        strategy_phase="model_cleanup",
        rationale=(
            "Layout churn can turn otherwise fast fused ops into copy-heavy paths, "
            "especially around attention and MLP projections."
        ),
        suggested_action=(
            "Keep model internals in the layout expected by the next fused op; remove "
            "unnecessary contiguous/reshape pairs and verify with a full-model trace."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="attention.attention_layout",
        name="Attention Layout Audit",
        category="attention",
        target="attention",
        phase=Phase.E2E,
        action_id="attention.attention_layout",
        expected_local_speedup=1.35,
        risk=0.25,
        cost=0.35,
        prerequisites=("device:npu",),
        unlocks=("attention.npu_fusion_attention", "kv_cache.cache_layout"),
        tags=("attention_layout", "attention", "decode_path", "fused_attention"),
        match_tokens=(
            "scaled_dot_product_attention",
            "npu_fusion_attention",
            "flash_attention",
            "flashattentionscore",
            "attention",
            "contiguous_d_Reshape",
        ),
        strategy_target="attention_layout",
        strategy_priority=1,
        strategy_phase="model_fusion",
        rationale=(
            "Attention latency is sensitive to Q/K/V layout, mask materialization, "
            "transpose/contiguous copies, and prefill-vs-decode path differences."
        ),
        suggested_action=(
            "Audit attention forward for QKV layout, mask dtype/device, KV cache layout, "
            "and whether torch_npu.npu_fusion_attention can be used without extra copies."
        ),
        op_level_drilldown=True,
        tool_hooks=("tools.profile", "operator.drilldown.extract", "operator.drilldown.bench", "tools.verify"),
    ),
    Candidate(
        id="attention.npu_fusion_attention",
        name="NPU Fusion Attention",
        category="attention",
        target="attention",
        phase=Phase.DECODE,
        action_id="attention.npu_fusion_attention",
        expected_local_speedup=1.80,
        risk=0.35,
        cost=0.45,
        prerequisites=("device:npu",),
        dependencies=("attention.attention_layout",),
        conflicts=("graph.torch_compile",),
        tags=("fused_attention", "npu_fusion_attention", "attention", "attention_layout", "decode_path"),
    ),
    Candidate(
        id="attention.mask_cache",
        name="Attention Mask Cache",
        category="attention",
        target="attention",
        phase=Phase.E2E,
        action_id="attention.mask_cache",
        expected_local_speedup=1.20,
        risk=0.15,
        cost=0.20,
        prerequisites=("device:npu",),
        tags=("mask_cache", "attention_layout", "copy_cast_cleanup", "attention"),
    ),
    Candidate(
        id="operator.fused_rmsnorm",
        name="Fused RMSNorm",
        category="operator",
        target="rmsnorm",
        phase=Phase.E2E,
        action_id="operator.fused_rmsnorm",
        expected_local_speedup=1.80,
        risk=0.15,
        cost=0.20,
        prerequisites=("device:npu",),
        tags=("fused_rmsnorm", "fused_add_rmsnorm", "rmsnorm", "operator_fusion"),
        match_tokens=(
            "npu_rms_norm",
            "rms_norm",
            "rmsnorm",
            "PowTensorScalar",
            "aten::pow",
            "aclnnPow",
            "aten::mean",
            "aclnnMean",
            "aten::rsqrt",
            "aclnnRsqrt",
        ),
        strategy_target="rmsnorm_fusion",
        strategy_priority=2,
        strategy_phase="operator_fusion",
        rationale=(
            "RMSNorm often appears as pow/mean/rsqrt/mul chains; fused NPU RMSNorm "
            "reduces launches and HBM traffic."
        ),
        suggested_action=(
            "Use torch_npu.npu_rms_norm or a fused add+rmsnorm path where available; "
            "keep weight/input dtype and device aligned."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="operator.fused_swiglu",
        name="Fused SwiGLU",
        category="operator",
        target="swiglu",
        phase=Phase.E2E,
        action_id="operator.fused_swiglu",
        expected_local_speedup=1.55,
        risk=0.20,
        cost=0.25,
        prerequisites=("device:npu",),
        tags=("fused_swiglu", "swiglu", "module_rewrite_mlp", "operator_fusion"),
        match_tokens=("npu_swiglu", "swiglu", "aten::silu", "aclnnSilu", "aten::cat", "aclnnCat", "aten::mul", "aclnnMul"),
        strategy_target="swiglu_fusion",
        strategy_priority=3,
        strategy_phase="operator_fusion",
        rationale=(
            "MLP/SwiGLU hotspots usually come from silu+mul and gate/up concatenation "
            "or split/cat overhead around fused paths."
        ),
        suggested_action=(
            "Prefer torch_npu.npu_swiglu, reduce cat/split traffic, and consider grouped "
            "gate/up projection only after model-level trace confirms the cost."
        ),
        op_level_drilldown=True,
        tool_hooks=("operator.drilldown.extract", "operator.drilldown.bench", "tools.verify"),
    ),
    Candidate(
        id="operator.fused_rope",
        name="Fused RoPE",
        category="operator",
        target="rotary",
        phase=Phase.E2E,
        action_id="operator.fused_rope",
        expected_local_speedup=1.45,
        risk=0.20,
        cost=0.25,
        prerequisites=("device:npu",),
        tags=("fused_rope", "rotary_cache", "rotary", "rope", "attention_layout"),
        match_tokens=("npu_rotary_mul", "rotary", "rope", "RepeatInterleave", "slice", "aten::cat", "aten::mul", "aclnnMul"),
        strategy_target="rotary_fusion",
        strategy_priority=4,
        strategy_phase="operator_fusion",
        rationale=(
            "RoPE can fragment into slice/mul/cat/repeat ops; fused rotary plus "
            "device-resident cos/sin avoids repeated intermediate tensors."
        ),
        suggested_action=(
            "Use torch_npu.npu_rotary_mul where valid, precompute/cache cos/sin on device, "
            "and avoid complex dtype paths on Ascend."
        ),
        op_level_drilldown=True,
        tool_hooks=("operator.drilldown.extract", "operator.drilldown.bench", "tools.verify"),
    ),
    Candidate(
        id="operator.custom_kernel",
        name="Custom Kernel Drilldown",
        category="operator",
        target="matmul",
        phase=Phase.E2E,
        action_id="operator.custom_kernel",
        expected_local_speedup=2.00,
        risk=0.45,
        cost=0.60,
        prerequisites=("device:npu",),
        tags=("custom_kernel", "op_level_kernel", "matmul", "operator_drilldown"),
        match_tokens=("aten::linear", "aten::matmul", "aclnnMatmul", "softmax", "reduce"),
        strategy_target="op_level_kernel",
        strategy_priority=6,
        strategy_phase="operator_drilldown",
        rationale=(
            "A single low-level op remains a stable hotspot after model-level copy/fusion "
            "issues are addressed."
        ),
        suggested_action=(
            "Use the operator drilldown extractor to generate op-specific candidates, "
            "operator bench evidence for local validation, then integrate only if "
            "full-model verification improves."
        ),
        op_level_drilldown=True,
        tool_hooks=("operator.drilldown.extract", "operator.drilldown.bench", "operator.drilldown.orchestrate", "tools.verify"),
    ),
    Candidate(
        id="operator.op_replacement",
        name="Operator Replacement",
        category="operator",
        target="matmul",
        phase=Phase.E2E,
        action_id="operator.op_replacement",
        expected_local_speedup=1.45,
        risk=0.30,
        cost=0.40,
        prerequisites=("device:npu",),
        tags=("op_replacement", "op_level_kernel", "operator"),
    ),
    Candidate(
        id="kv_cache.cache_layout",
        name="KV Cache Layout",
        category="kv_cache",
        target="kv_cache",
        phase=Phase.DECODE,
        action_id="kv_cache.cache_layout",
        expected_local_speedup=1.35,
        risk=0.30,
        cost=0.35,
        prerequisites=("device:npu",),
        unlocks=("kv_cache.paged_cache", "kv_cache.decode_path"),
        tags=("cache_layout", "kv_cache", "decode_path", "kv_cache_layout"),
        match_tokens=(
            "kv_cache",
            "past_key",
            "past_value",
            "key_cache",
            "value_cache",
            "index_select",
            "index_copy",
            "gather",
            "scatter",
        ),
        strategy_target="kv_cache_layout",
        strategy_priority=5,
        strategy_phase="decode_path",
        rationale=(
            "Decode TPOT can be dominated by KV cache movement/layout even when "
            "prefill looks healthy."
        ),
        suggested_action=(
            "Separate prefill/decode traces, then inspect KV cache dtype/layout/page/block "
            "policy and per-token copy cost."
        ),
        op_level_drilldown=True,
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="kv_cache.decode_path",
        name="Decode Path Optimization",
        category="kv_cache",
        target="kv_cache",
        phase=Phase.DECODE,
        action_id="kv_cache.decode_path",
        expected_local_speedup=1.35,
        risk=0.35,
        cost=0.40,
        prerequisites=("device:npu",),
        dependencies=("kv_cache.cache_layout",),
        tags=("decode_path", "kv_cache", "attention_layout", "cache_layout"),
    ),
    Candidate(
        id="kv_cache.paged_cache",
        name="Paged KV Cache",
        category="kv_cache",
        target="kv_cache",
        phase=Phase.DECODE,
        action_id="kv_cache.paged_cache",
        expected_local_speedup=1.45,
        risk=0.45,
        cost=0.55,
        prerequisites=("device:npu",),
        dependencies=("kv_cache.cache_layout",),
        tags=("paged_cache", "kv_cache", "cache_layout", "decode_path"),
    ),
    Candidate(
        id="communication.allreduce_overlap",
        name="AllReduce Overlap",
        category="communication",
        target="communication",
        phase=Phase.E2E,
        action_id="communication.allreduce_overlap",
        expected_local_speedup=1.30,
        risk=0.40,
        cost=0.45,
        prerequisites=("device:npu", "parallel:multi_card"),
        tags=("allreduce_overlap", "allgather_overlap", "communication", "communication_overlap"),
        match_tokens=("allreduce", "all_reduce", "allgather", "all_gather", "reduce_scatter", "hccl", "communication"),
        strategy_target="communication_overlap",
        strategy_priority=5,
        strategy_phase="parallel_comm",
        rationale=(
            "Collective communication can dominate multi-card inference when tensor "
            "parallel matmuls expose AllReduce/AllGather wait time."
        ),
        suggested_action=(
            "Use the parallel runner trace to find exposed communication bubbles, then "
            "try async collectives only where tensor lifetime makes overlap safe."
        ),
        tool_hooks=("optimizer.npu_model_optimizer", "tools.verify"),
    ),
    Candidate(
        id="communication.hccl_tuning",
        name="HCCL Tuning",
        category="communication",
        target="communication",
        phase=Phase.E2E,
        action_id="communication.hccl_tuning",
        expected_local_speedup=1.20,
        risk=0.30,
        cost=0.35,
        prerequisites=("device:npu", "parallel:multi_card"),
        tags=("hccl_tuning", "communication", "communication_overlap"),
    ),
    Candidate(
        id="parallel.tensor_parallel",
        name="Tensor Parallel",
        category="parallel",
        target="matmul",
        phase=Phase.E2E,
        action_id="parallel.tensor_parallel",
        expected_local_speedup=1.80,
        risk=0.50,
        cost=0.60,
        prerequisites=("device:npu",),
        unlocks=("communication.allreduce_overlap",),
        tags=("tensor_parallel", "parallel", "matmul"),
        match_tokens=("rowparallellinear", "columnparallellinear", "tensor_parallel", "tp_rank"),
        strategy_target="tensor_parallel",
        strategy_priority=7,
        strategy_phase="parallel_plan",
        rationale=(
            "Large linear layers may need TP before operator-level work can move "
            "end-to-end latency materially."
        ),
        suggested_action=(
            "Generate a TP/PP plan, benchmark spawn-based execution, and only keep the "
            "parallel rewrite if full-model latency and correctness both improve."
        ),
        tool_hooks=("optimizer.npu_model_optimizer", "tools.verify"),
    ),
    Candidate(
        id="parallel.pipeline_parallel",
        name="Pipeline Parallel",
        category="parallel",
        target="serving",
        phase=Phase.E2E,
        action_id="parallel.pipeline_parallel",
        expected_local_speedup=1.40,
        risk=0.55,
        cost=0.65,
        prerequisites=("device:npu",),
        tags=("pipeline_parallel", "parallel", "serving"),
    ),
    Candidate(
        id="graph.module_rewrite",
        name="Module Rewrite",
        category="graph",
        target="graph_rewrite",
        phase=Phase.E2E,
        action_id="graph.module_rewrite",
        expected_local_speedup=1.30,
        risk=0.30,
        cost=0.40,
        tags=("module_rewrite", "module_rewrite_mlp", "graph_fusion", "graph_rewrite"),
    ),
    Candidate(
        id="graph.graph_fusion",
        name="Graph Fusion",
        category="graph",
        target="graph_rewrite",
        phase=Phase.E2E,
        action_id="graph.graph_fusion",
        expected_local_speedup=1.35,
        risk=0.35,
        cost=0.45,
        tags=("graph_fusion", "graph_rewrite", "torch_compile"),
        match_tokens=("torch.compile", "dynamo", "graph_break", "module_rewrite", "fx_graph", "compiled"),
        strategy_target="graph_rewrite",
        strategy_priority=7,
        strategy_phase="graph_rewrite",
        rationale=(
            "Some repeated Python/module boundaries are best handled by module rewrite "
            "or compile-friendly graph cleanup instead of a custom kernel."
        ),
        suggested_action=(
            "Rewrite the module forward at the smallest stable boundary, then validate "
            "with full-model correctness and a fresh profile."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="graph.torch_compile",
        name="Torch Compile",
        category="graph",
        target="graph_rewrite",
        phase=Phase.E2E,
        action_id="graph.torch_compile",
        expected_local_speedup=1.25,
        risk=0.40,
        cost=0.50,
        conflicts=("attention.npu_fusion_attention",),
        tags=("torch_compile", "graph_fusion", "graph_rewrite"),
    ),
    Candidate(
        id="quantization.dtype_policy",
        name="Dtype Policy",
        category="quantization",
        target="dtype_quantization",
        phase=Phase.E2E,
        action_id="quantization.dtype_policy",
        expected_local_speedup=1.20,
        risk=0.30,
        cost=0.30,
        tags=("dtype_policy", "dtype_quantization", "quantization", "copy_cast_cleanup"),
        match_tokens=("int8", "int4", "quant", "dequant", "fake_quant", "bfloat16", "float16"),
        strategy_target="dtype_quantization",
        strategy_priority=8,
        strategy_phase="dtype_strategy",
        rationale=(
            "Dtype and quantization choices affect memory traffic, KV cache size, and "
            "matmul kernel selection."
        ),
        suggested_action=(
            "Treat dtype/quantization as a model-level experiment and validate accuracy "
            "before combining it with kernel or parallel changes."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
    Candidate(
        id="quantization.weight_quant",
        name="Weight Quantization",
        category="quantization",
        target="dtype_quantization",
        phase=Phase.E2E,
        action_id="quantization.weight_quant",
        expected_local_speedup=1.35,
        risk=0.55,
        cost=0.60,
        tags=("weight_quant", "dtype_quantization", "quantization"),
    ),
    Candidate(
        id="quantization.kv_cache_quant",
        name="KV Cache Quantization",
        category="quantization",
        target="kv_cache",
        phase=Phase.DECODE,
        action_id="quantization.kv_cache_quant",
        expected_local_speedup=1.25,
        risk=0.55,
        cost=0.55,
        dependencies=("kv_cache.cache_layout",),
        tags=("kv_cache_quant", "kv_cache", "dtype_quantization", "quantization"),
    ),
    Candidate(
        id="serving.batching",
        name="Batching Policy",
        category="serving",
        target="serving",
        phase=Phase.E2E,
        action_id="serving.batching",
        expected_local_speedup=1.30,
        risk=0.25,
        cost=0.35,
        tags=("batching", "serving", "serving_latency", "ttft_tpot_policy"),
    ),
    Candidate(
        id="serving.scheduler",
        name="Serving Scheduler",
        category="serving",
        target="serving",
        phase=Phase.E2E,
        action_id="serving.scheduler",
        expected_local_speedup=1.30,
        risk=0.30,
        cost=0.40,
        tags=("scheduler", "serving", "serving_latency", "ttft_tpot_policy"),
        match_tokens=("ttft", "tpot", "batch", "scheduler", "queue", "prefill", "decode"),
        strategy_target="serving_latency",
        strategy_priority=9,
        strategy_phase="serving",
        rationale=(
            "Serving latency can be dominated by batching, prefill/decode scheduling, "
            "and TTFT/TPOT tradeoffs rather than a single kernel."
        ),
        suggested_action=(
            "Separate TTFT and TPOT metrics, then tune batching/scheduler policy outside "
            "the single-operator loop."
        ),
        tool_hooks=("tools.profile", "tools.verify"),
    ),
)


def all_candidates() -> tuple[Candidate, ...]:
    return CANDIDATES


def get_candidate(candidate_id: str) -> Candidate | None:
    for candidate in CANDIDATES:
        if candidate.id == candidate_id:
            return candidate
    return None
