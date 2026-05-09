# SwiGLU Fusion Experience

Use this file for `operator.fused_swiglu` observations. Measure cat/split
overhead before accepting a fused path.

## 2026-05-09T08:06:05Z - session_mvp_candidates - operator.fused_swiglu

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json; after=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/current/after_run_artifacts/profile_report.json
- Patch idea: Prefer torch_npu.npu_swiglu, reduce cat/split traffic, and consider grouped gate/up projection only after model-level trace confirms the cost.
- Modified files: autokernel_runtime_patches/operator_fused_swiglu.py
- Verify result: correctness_pass=True
- Latency: before=0.022350000000000002 s; after=0.02186 s
- Verdict: keep (latency_s improved by 0.0219, required 0.0000)
- Failure: stage=None; error=None
- Related artifacts: result=experiments/exp_67d21ad8_operator_fused_swiglu/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Keep the patch for this configured strategy run.
