# RMSNorm Fusion Experience

Use this file for `operator.fused_rmsnorm` observations. This candidate remains
planned until a concrete handler and tests exist.

## 2026-05-09T07:40:11Z - session_rmsnorm_mvp - operator.fused_rmsnorm

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_rmsnorm_mvp
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_rmsnorm_mvp/baseline/run_artifacts/profile_report.json; after=not produced
- Patch idea: Use torch_npu.npu_rms_norm or a fused add+rmsnorm path where available; keep weight/input dtype and device aligned.
- Modified files: sitecustomize.py
- Verify result: correctness_pass=False
- Latency: before=0.022036999999999998 s; after=0.022036999999999998 s
- Verdict: revert (correctness failed)
- Failure: stage=verify; error=correctness failed
- Related artifacts: result=experiments/exp_df13a06f_operator_fused_rmsnorm/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Inspect failure evidence before attempting another patch.
