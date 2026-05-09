# Patch Points

This file records every planned, applied, reverted, blocked, or not implemented model-level patch candidate for the current optimization session.

## operator.fused_rmsnorm - rmsnorm_fusion

- Status: reverted
- Experiment kind: variant
- Variant evidence: rmsnorm_fusion:operator.fused_rmsnorm(family=rmsnorm_fusion, rank=0, expected_gain=0.046427111111111107, score=0.06342711111111111)
- Automation phase: 03_apply_model_level_passes
- Evidence source: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_rmsnorm_mvp/baseline/run_artifacts/profile_report.json, /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_rmsnorm_mvp/baseline/run_artifact...
- Hotspot: choose combination beam_ee8088a5: variants=operator.fused_rmsnorm(family=rmsnorm_fusion, expected_gain=0.046, score=0.063), expected_gain=0.046, score=0.063
- Suggested patch location: /mnt/model/experiments/users/test7_1/cb/autokernel/sitecustomize.py
- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts
- Root cause attribution: RMSNorm often appears as pow/mean/rsqrt/mul chains; fused NPU RMSNorm reduces launches and HBM traffic.
- Patch idea: Use torch_npu.npu_rms_norm or a fused add+rmsnorm path where available; keep weight/input dtype and device aligned.
- Expected gain: plan_expected_global_gain=0.046427111111111086, candidate_expected_local_speedup=1.8x
- Risk: plan_expected_risk=0.15, candidate_risk=0.15, candidate_cost=0.2
- Verification command: python -m model_level_pipeline.tools.source_patch_verify --module transformers --class-name AutoModelForCausalLM --pretrained /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/models/yi_6b --input-shape 1,128 --dtype bfloat16 --device npu --workspace /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_rmsnorm_mvp/verify_workspace --dataset-path /mnt/model/experiments/users/test7_1/cb/autokernel/data/prompts_real.jsonl --prompt-field prompt --max-samples 1 --max-input-tokens 128 --disable-env AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1
- Related artifacts: experiments/exp_df13a06f_operator_fused_rmsnorm/result.json, experiments/exp_df13a06f_operator_fused_rmsnorm/state_after.json, experiments/exp_df13a06f_operator_fused_rmsnorm/verify/correctness.json, experiments/exp_df13a06f_operator_fused_rmsnorm/measure/measure.json, experiments/exp_df13a06f_operator_fused_rmsnorm/before/analysis_source.json
- Final conclusion: reverted, correctness failed
