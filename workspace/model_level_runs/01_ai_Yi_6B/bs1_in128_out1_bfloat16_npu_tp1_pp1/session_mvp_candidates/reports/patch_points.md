# Patch Points

This file records every planned, applied, reverted, blocked, or not implemented model-level patch candidate for the current optimization session.

## operator.fused_swiglu - swiglu_fusion

- Status: kept
- Experiment kind: variant
- Variant evidence: swiglu_fusion:operator.fused_swiglu(family=swiglu_fusion, rank=0, expected_gain=0.33299270967741934, score=0.32499270967741933)
- Automation phase: 05_record_and_finish
- Evidence source: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json, /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_ar...
- Hotspot: choose combination beam_dd903bc1: variants=operator.fused_swiglu(family=swiglu_fusion, expected_gain=0.333, score=0.325), expected_gain=0.333, score=0.325
- Suggested patch location: /mnt/model/experiments/users/test7_1/cb/autokernel/autokernel_runtime_patches/operator_fused_swiglu.py
- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts
- Root cause attribution: MLP/SwiGLU hotspots usually come from silu+mul and gate/up concatenation or split/cat overhead around fused paths.
- Patch idea: Prefer torch_npu.npu_swiglu, reduce cat/split traffic, and consider grouped gate/up projection only after model-level trace confirms the cost.
- Expected gain: plan_expected_global_gain=0.33299270967741934, candidate_expected_local_speedup=1.55x
- Risk: plan_expected_risk=0.2, candidate_risk=0.2, candidate_cost=0.25
- Verification command: python -m model_level_pipeline.tools.source_patch_verify --module transformers --class-name AutoModelForCausalLM --pretrained /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/models/yi_6b --input-shape 1,128 --dtype bfloat16 --device npu --workspace /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/verify_workspace --dataset-path /mnt/model/experiments/users/test7_1/cb/autokernel/data/prompts_real.jsonl --prompt-field prompt --max-samples 1 --max-input-tokens 128 --disable-env AUTOKERNEL_DISABLE_NPU_SWIGLU_PATCH=1
- Related artifacts: experiments/exp_67d21ad8_operator_fused_swiglu/result.json, experiments/exp_67d21ad8_operator_fused_swiglu/state_after.json, experiments/exp_67d21ad8_operator_fused_swiglu/verify/correctness.json, experiments/exp_67d21ad8_operator_fused_swiglu/measure/measure.json, experiments/exp_67d21ad8_operator_fused_swiglu/before/analysis_source.json, experiments/exp_67d21ad8_operator_fused_swiglu/after/analysis_source.json
- Final conclusion: kept, latency_s improved by 0.0219, required 0.0000

## memory.copy_cast_cleanup - copy_cast_cleanup

- Status: kept
- Experiment kind: variant
- Variant evidence: copy_cast_cleanup:memory.copy_cast_cleanup(family=copy_cast_cleanup, rank=0, expected_gain=0.029929153846153855, score=0.11192915384615384)
- Automation phase: 05_record_and_finish
- Evidence source: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json, /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_ar...
- Hotspot: choose combination beam_580225d1: variants=memory.copy_cast_cleanup(family=copy_cast_cleanup, expected_gain=0.030, score=0.112), expected_gain=0.030, score=0.112
- Suggested patch location: /mnt/model/experiments/users/test7_1/cb/autokernel/autokernel_runtime_patches/memory_copy_cast_cleanup.py
- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts
- Root cause attribution: dtype/device/layout conversion and tensor copy time is model-level overhead, often caused by repeated .to(), non-contiguous layouts, or masks/caches rebuilt on the wrong device.
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Expected gain: plan_expected_global_gain=0.02992915384615391, candidate_expected_local_speedup=1.3x
- Risk: plan_expected_risk=0.1, candidate_risk=0.1, candidate_cost=0.2
- Verification command: python -m model_level_pipeline.tools.source_patch_verify --module transformers --class-name AutoModelForCausalLM --pretrained /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/models/yi_6b --input-shape 1,128 --dtype bfloat16 --device npu --workspace /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/verify_workspace --dataset-path /mnt/model/experiments/users/test7_1/cb/autokernel/data/prompts_real.jsonl --prompt-field prompt --max-samples 1 --max-input-tokens 128 --disable-env AUTOKERNEL_DISABLE_COPY_CAST_CLEANUP_PATCH=1
- Related artifacts: experiments/exp_b241ba9a_memory_copy_cast_cleanup/result.json, experiments/exp_b241ba9a_memory_copy_cast_cleanup/state_after.json, experiments/exp_b241ba9a_memory_copy_cast_cleanup/verify/correctness.json, experiments/exp_b241ba9a_memory_copy_cast_cleanup/measure/measure.json, experiments/exp_b241ba9a_memory_copy_cast_cleanup/before/analysis_source.json, experiments/exp_b241ba9a_memory_copy_cast_cleanup/after/analysis_source.json
- Final conclusion: kept, latency_s improved by 0.0187, required 0.0000

## attention.mask_cache - attention

- Status: kept
- Experiment kind: variant
- Variant evidence: attention:attention.mask_cache(family=attention, rank=0, expected_gain=0.037134666666666656, score=0.06913466666666664)
- Automation phase: 05_record_and_finish
- Evidence source: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json, /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_ar...
- Hotspot: choose combination beam_0f3bf4e2: variants=attention.mask_cache(family=attention, expected_gain=0.037, score=0.069), expected_gain=0.037, score=0.069
- Suggested patch location: /mnt/model/experiments/users/test7_1/cb/autokernel/autokernel_runtime_patches/attention_mask_cache.py
- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts
- Root cause attribution: choose combination beam_0f3bf4e2: variants=attention.mask_cache(family=attention, expected_gain=0.037, score=0.069), expected_gain=0.037, score=0.069
- Patch idea: Applied explicit attention mask cache patch.
- Expected gain: plan_expected_global_gain=0.03713466666666665, candidate_expected_local_speedup=1.2x
- Risk: plan_expected_risk=0.15, candidate_risk=0.15, candidate_cost=0.2
- Verification command: python -m model_level_pipeline.tools.source_patch_verify --module transformers --class-name AutoModelForCausalLM --pretrained /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/models/yi_6b --input-shape 1,128 --dtype bfloat16 --device npu --workspace /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/verify_workspace --dataset-path /mnt/model/experiments/users/test7_1/cb/autokernel/data/prompts_real.jsonl --prompt-field prompt --max-samples 1 --max-input-tokens 128 --disable-env AUTOKERNEL_DISABLE_ATTENTION_MASK_CACHE_PATCH=1
- Related artifacts: experiments/exp_fe0723e5_attention_mask_cache/result.json, experiments/exp_fe0723e5_attention_mask_cache/state_after.json, experiments/exp_fe0723e5_attention_mask_cache/verify/correctness.json, experiments/exp_fe0723e5_attention_mask_cache/measure/measure.json, experiments/exp_fe0723e5_attention_mask_cache/before/analysis_source.json, experiments/exp_fe0723e5_attention_mask_cache/after/analysis_source.json
- Final conclusion: kept, latency_s improved by 0.0159, required 0.0000
