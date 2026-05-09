# Yi-6B Session Notes

Use this file for Yi-6B real-session notes and blockers.

## 2026-05-07T13:48:30Z - session_yi6b_probe - real-session blocker

- Model: requested=01-ai/Yi-6B; source=modelscope; model_dir=workspace/models/yi_6b
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe
- Candidate: memory.copy_cast_cleanup
- Evidence source: session.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/session.json; paths.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/paths.json
- Patch idea: skipped because the model could not be resolved.
- Modified files: none
- Verify result: not run
- Latency: before=not run; after=not run
- Verdict: blocked
- Failure: stage=model_resolve_or_environment; error=Failed to download ModelScope model 01-ai/Yi-6B. Attempts: 01-ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'; 01ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'
- Related artifacts: result=not produced; patch_points=not produced; timeline=not produced
- Next: install/activate ModelScope and torch/torch_npu, then rerun the same real_session_runner command.

## 2026-05-07T13:52:00Z - session_yi6b_probe - real-session blocker

- Model: requested=01-ai/Yi-6B; source=modelscope; model_dir=workspace/models/yi_6b
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe
- Candidate: memory.copy_cast_cleanup
- Evidence source: session.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/session.json; paths.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/paths.json
- Patch idea: skipped because the model could not be resolved.
- Modified files: none
- Verify result: not run
- Latency: before=not run; after=not run
- Verdict: blocked
- Failure: stage=model_resolve_or_environment; error=Failed to download ModelScope model 01-ai/Yi-6B. Attempts: 01-ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'; 01ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'
- Environment: modelscope=not found; torch=not importable in current Python; torch_npu=not importable in current Python; npu_smi=/usr/local/bin/npu-smi
- Related artifacts: result=not produced; patch_points=not produced; timeline=not produced
- Next: install/activate ModelScope and torch/torch_npu, then rerun the same real_session_runner command.

## 2026-05-07T13:53:39Z - session_yi6b_probe - real-session blocker

- Model: requested=01-ai/Yi-6B; source=modelscope; model_dir=workspace/models/yi_6b
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe
- Candidate: memory.copy_cast_cleanup
- Evidence source: session.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/session.json; paths.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_probe/paths.json
- Patch idea: skipped because the model could not be resolved.
- Modified files: none
- Verify result: not run
- Latency: before=not run; after=not run
- Verdict: blocked
- Failure: stage=model_resolve_or_environment; error=Failed to download ModelScope model 01-ai/Yi-6B. Attempts: 01-ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'; 01ai/Yi-6B rc=127 [Errno 2] No such file or directory: 'modelscope'
- Environment: modelscope=not found; torch=not importable in current Python; torch_npu=not importable in current Python; npu_smi=/usr/local/bin/npu-smi
- Related artifacts: result=not produced; patch_points=not produced; timeline=not produced
- Next: install/activate ModelScope and torch/torch_npu, then rerun the same real_session_runner command.

## 2026-05-07T15:55:42Z - session_yi6b_download_blocked - real-session blocker

- Model: requested=01-ai/Yi-6B; source=local; model_dir=workspace/models/yi_6b
- Session: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_download_blocked
- Candidate: memory.copy_cast_cleanup
- Evidence source: session.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_download_blocked/session.json; paths.json=/mnt/model/experiments/users/test7_1/cb/autokernel/workspace/model_level_runs/01_ai_Yi_6B/bs1_in128_out1_float16_npu_tp1_pp1/session_yi6b_download_blocked/paths.json
- Patch idea: skipped because the model could not be resolved.
- Modified files: none
- Verify result: not run
- Latency: before=not run; after=not run
- Verdict: blocked
- Failure: stage=model_resolve_or_environment; error=Local model directory is not usable for transformers loading: /mnt/model/experiments/users/test7_1/cb/autokernel/workspace/models/yi_6b. Missing: model weight shards (pytorch_model-00001-of-00002.bin). Use a complete local model directory, or set model_source='modelscope' with download_model=True.
- Environment: modelscope=/mnt/model/experiments/users/test7_1/cb/autokernel/.venv/bin/modelscope; torch=importable; torch_npu=importable; npu_smi=/usr/local/bin/npu-smi
- Model dir inspection: usable=False; missing=model weight shards (pytorch_model-00001-of-00002.bin)
- Related artifacts: result=not produced; patch_points=not produced; timeline=not produced
- Next: finish or resume the ModelScope download until config, tokenizer, and all referenced weight shards are present, then rerun real_session_runner.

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
