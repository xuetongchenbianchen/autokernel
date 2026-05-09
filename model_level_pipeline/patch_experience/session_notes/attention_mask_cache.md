

## 2026-05-09T08:13:06Z - session_mvp_candidates - attention.mask_cache

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json; after=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/current/after_run_artifacts/profile_report.json
- Patch idea: Review candidate evidence and patch one focused target.
- Modified files: autokernel_runtime_patches/attention_mask_cache.py
- Verify result: correctness_pass=True
- Latency: before=0.066721 s; after=0.065657 s
- Verdict: keep (latency_s improved by 0.0159, required 0.0000)
- Failure: stage=None; error=None
- Related artifacts: result=experiments/exp_fe0723e5_attention_mask_cache/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Keep the patch for this configured strategy run.
