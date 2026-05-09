#!/usr/bin/env bash
# ============================================================
# NPU 全模型极致优化 — 一键执行脚本
# 覆盖: 算子融合 + 并行策略 + 通信掩盖 + 真实数据集验证
# 硬件: Ascend 910B3, CANN 8.3.RC1
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

MODEL_PATH="${1:-/mnt/model/lcw/slai-ascend-auto-adapt/adaptations/qwen_qwen2_0_5b/models/models--Qwen--Qwen2-0.5B/snapshots/91d2aff3f957f99e4c74c962f2f408dcc88a18d8}"
INPUT_SHAPE="${2:-1,2048}"
TP="${3:-8}"
DATASET="${4:-datasets/xsum}"
MAX_SAMPLES="${5:-100}"

echo "============================================================"
echo "  NPU Full-Model Optimizer"
echo "  Model:   $MODEL_PATH"
echo "  Shape:   $INPUT_SHAPE  TP=$TP"
echo "  Dataset: $DATASET"
echo "============================================================"

# Step 1: Profile (生成 workspace/profile_report.json)
echo ""
echo "[1/4] Profiling model..."
./scripts/uv-run-ascend.sh -m model_level_pipeline.tools.profile \
    --module transformers --class-name AutoModelForCausalLM \
    --pretrained "$MODEL_PATH" \
    --input-shape "$INPUT_SHAPE" --dtype float16 || true

# Step 2: Analyze opportunities
echo ""
echo "[2/4] Analyzing optimization opportunities..."
./scripts/uv-run-ascend.sh optimizer/npu_model_optimizer.py analyze \
    --profile workspace/profile_report.json

# Step 3: Full optimize (fusion + parallel + comm-overlap + eval)
echo ""
echo "[3/4] Running full optimization pipeline..."
./scripts/uv-run-ascend.sh optimizer/npu_model_optimizer.py optimize \
    --module transformers --class-name AutoModelForCausalLM \
    --pretrained "$MODEL_PATH" \
    --input-shape "$INPUT_SHAPE" --dtype float16 \
    --tp "$TP" \
    --dataset "$DATASET" \
    --max-samples "$MAX_SAMPLES"

# Step 4: End-to-end verify
echo ""
echo "[4/4] End-to-end correctness verification..."
./scripts/uv-run-ascend.sh verify.py \
    --module transformers --class-name AutoModelForCausalLM \
    --pretrained "$MODEL_PATH" \
    --input-shape "$INPUT_SHAPE" --dtype float16 \
    --warmup 3 --timed 10 || true

echo ""
echo "Results:"
echo "  workspace/optimization_report.json"
echo "  workspace/operator_drilldown_plan.json (only when operator drilldown runs)"
echo "  workspace/parallel_plan.json"
echo "  workspace/verification_result.json"
