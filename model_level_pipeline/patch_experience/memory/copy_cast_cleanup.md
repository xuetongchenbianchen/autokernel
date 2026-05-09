# Copy/Cast Cleanup Experience

Use this file for `memory.copy_cast_cleanup` lessons from real sessions.

## 2026-05-08T06:39:41Z - session_yi6b_goal_run - memory.copy_cast_cleanup

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_goal_run
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_goal_run/baseline/run_artifacts/profile_report.json; after=not produced
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Modified files: none
- Verify result: correctness_pass=False
- Latency: before=0.076208 s; after=0.076208 s
- Verdict: revert (exception: memory.copy_cast_cleanup requires an explicit patch file. Set context.metadata['patches']['memory.copy_cast_cleanup'], context.metadata['patch_file'], or place the patch at workspace/patches/memory.copy_cast_cleanup.patch.)
- Failure: stage=apply; error=memory.copy_cast_cleanup requires an explicit patch file. Set context.metadata['patches']['memory.copy_cast_cleanup'], context.metadata['patch_file'], or place the patch at workspace/patches/memory.copy_cast_cleanup.patch.
- Related artifacts: result=experiments/exp_f84c4943_memory_copy_cast_cleanup/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Inspect failure evidence before attempting another patch.

## 2026-05-08T07:29:56Z - session_yi6b_goal_run - memory.copy_cast_cleanup

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_goal_run
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_goal_run/baseline/run_artifacts/profile_report.json; after=not produced
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Modified files: sitecustomize.py
- Verify result: correctness_pass=False
- Latency: before=0.15421 s; after=0.15421 s
- Verdict: revert (correctness failed)
- Failure: stage=verify; error=correctness failed
- Related artifacts: result=experiments/exp_2e6c2a68_memory_copy_cast_cleanup/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Inspect failure evidence before attempting another patch.

## 2026-05-08T10:04:56Z - session_yi6b_real_run_20260508 - memory.copy_cast_cleanup

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_real_run_20260508
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_real_run_20260508/baseline/run_artifacts/profile_report.json; after=not produced
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Modified files: none
- Verify result: correctness_pass=False
- Latency: before=0.076126 s; after=0.076126 s
- Verdict: revert (exception: memory.copy_cast_cleanup requires an explicit patch file. Set context.metadata['patches']['memory.copy_cast_cleanup'], context.metadata['patch_file'], or place the patch at workspace/patches/memory.copy_cast_cleanup.patch. For handlers with a framework patch actor, provide context.metadata['patch_actors']['memory.copy_cast_cleanup'].)
- Failure: stage=apply; error=memory.copy_cast_cleanup requires an explicit patch file. Set context.metadata['patches']['memory.copy_cast_cleanup'], context.metadata['patch_file'], or place the patch at workspace/patches/memory.copy_cast_cleanup.patch. For handlers with a framework patch actor, provide context.metadata['patch_actors']['memory.copy_cast_cleanup'].
- Related artifacts: result=experiments/exp_022c3791_memory_copy_cast_cleanup/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Inspect failure evidence before attempting another patch.

## 2026-05-08T10:37:15Z - session_yi6b_rope_float_cleanup_20260508 - memory.copy_cast_cleanup

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_rope_float_cleanup_20260508
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_rope_float_cleanup_20260508/baseline/run_artifacts/profile_report.json; after=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_rope_float_cleanup_20260508/current/after_run_artifacts/profile_report.json
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Modified files: sitecustomize.py
- Verify result: correctness_pass=True
- Latency: before=0.07713800000000001 s; after=0.076594 s
- Verdict: move_on (latency_s improvement 0.0071 below threshold 0.0100)
- Failure: stage=None; error=None
- Related artifacts: result=experiments/exp_9ffd9058_memory_copy_cast_cleanup/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Move to the next lower-risk candidate after preserving evidence.

## 2026-05-09T08:10:48Z - session_mvp_candidates - memory.copy_cast_cleanup

- Model: requested=01-ai/Yi-6B; loaded=01-ai/Yi-6B; source=local; status=reused
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates
- Evidence source: before=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/baseline/run_artifacts/profile_report.json; after=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_bfloat16_npu_tp1_pp1/session_mvp_candidates/current/after_run_artifacts/profile_report.json
- Patch idea: Align dtype/device/layout at module boundaries; cache masks, cos/sin and constants on NPU; remove repeated .to()/contiguous()/copy paths before writing new kernels.
- Modified files: autokernel_runtime_patches/memory_copy_cast_cleanup.py
- Verify result: correctness_pass=True
- Latency: before=0.044536 s; after=0.043704 s
- Verdict: keep (latency_s improved by 0.0187, required 0.0000)
- Failure: stage=None; error=None
- Related artifacts: result=experiments/exp_b241ba9a_memory_copy_cast_cleanup/result.json; patch_points=reports/patch_points.md; timeline=reports/timeline.json
- Next: Keep the patch for this configured strategy run.
