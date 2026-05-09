# Model-Level Optimization Session Summary

## Session

- model: 01_ai_Yi_6B
- scenario: bs1_in128_out1_bfloat16_npu_tp1_pp1
- session_id: session_rmsnorm_mvp

## Experiments

| experiment | phase | candidate | verdict | correctness | measure | primary metric | evidence |
|---|---|---|---|---|---|---|---|
| exp_df13a06f | 03_apply_model_level_passes | variant:operator.fused_rmsnorm | revert | fail | skipped_correctness_failed | latency_s 0.022036999999999998 -> 0.022036999999999998 | experiments/exp_df13a06f_operator_fused_rmsnorm/result.json |
