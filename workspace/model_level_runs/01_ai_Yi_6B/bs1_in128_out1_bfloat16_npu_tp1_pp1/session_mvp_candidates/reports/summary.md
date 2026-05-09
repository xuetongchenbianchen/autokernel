# Model-Level Optimization Session Summary

## Session

- model: 01_ai_Yi_6B
- scenario: bs1_in128_out1_bfloat16_npu_tp1_pp1
- session_id: session_mvp_candidates

## Experiments

| experiment | phase | candidate | verdict | correctness | measure | primary metric | evidence |
|---|---|---|---|---|---|---|---|
| exp_67d21ad8 | 05_record_and_finish | variant:operator.fused_swiglu | keep | pass | succeeded | latency_s 0.022350000000000002 -> 0.02186 | experiments/exp_67d21ad8_operator_fused_swiglu/result.json |
| exp_b241ba9a | 05_record_and_finish | variant:memory.copy_cast_cleanup | keep | pass | succeeded | latency_s 0.044536 -> 0.043704 | experiments/exp_b241ba9a_memory_copy_cast_cleanup/result.json |
| exp_fe0723e5 | 05_record_and_finish | variant:attention.mask_cache | keep | pass | succeeded | latency_s 0.066721 -> 0.065657 | experiments/exp_fe0723e5_attention_mask_cache/result.json |
