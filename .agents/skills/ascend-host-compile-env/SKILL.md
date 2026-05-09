---
name: ascend-host-compile-env
description: 修复宿主机 Ascend NPU 上 torch_npu 编译/运行环境。用于 npu-smi 和 torch.npu 可见但 fused op 首次调用失败、ACL 500001、EC0010、缺 Python 模块、set_env.sh 或 uv/.venv 不一致的场景。
---

# Ascend Host Compile Env

## Overview

用于宿主机上的 Ascend NPU 编译链排障，不处理 Docker 容器路径。重点是修复“`npu-smi` 正常、`torch.npu.is_available()` 正常，但特定 `torch_npu` fused op 在首次编译/调用时失败”的情况。

如果失败来自 `npu_rms_norm`、`npu_swiglu`、`npu_rotary_mul`、
`npu_fusion_attention` 等具体 fused-op patch，先确认环境最小复现，再回到
`../npu-operator-fusion/SKILL.md`。

## Workflow

1. 先确认这是宿主机问题，不是容器问题。
2. 验证设备可见性、`set_env.sh`、`.venv` 与 `torch_npu` 的一致性。
3. 用最小复现脚本单测失败算子，记录缺失模块或 ACL/TE 错误。
4. 优先使用仓库脚本 `scripts/check-ascend-runtime.sh` 验证当前 runtime。
5. 将缺失的 Python 依赖显式加入项目 `pyproject.toml` 的 `ascend` extra。
6. 用项目标准入口 `scripts/uv-run-ascend.sh` 复测模型级命令。
7. 仅在最小复现通过后，再回到真实模型链路。

## Host Checks

- 运行 `npu-smi info`，确认宿主机设备健康且空闲。
- 运行 `scripts/check-ascend-runtime.sh`，确认仓库 wrapper 能自动加载 CANN 和项目 `.venv`。
- 如需交互式 shell，运行 `source scripts/ascend-env.sh` 后，再用项目 `.venv` 验证：
  - `import torch_npu`
  - `torch.npu.is_available()`
  - `torch.npu.device_count()`
- 如果这里失败，先不要碰 kernel 代码，优先修环境。

## Compile Failures

当 fused op 调用时报下面这些错误时，按“缺什么补什么”的方式排障，而不是先改算子逻辑：

- `error code is 500001`
- `Environment_Error_Failed_To_Import_Python_Module(EC0010)`
- `Failed to import Python module`
- `AclSetCompileopt(...)`
- `InitCannKB` / `InitTeFusion` / `GEInitialize failed`

常见结论：
- 缺 `decorator`
- 缺 `scipy`
- `set_env.sh` 没加载到当前 shell
- 不是项目 `.venv` 在执行，而是系统 Python 在执行
- 没有通过 `scripts/uv-run-ascend.sh` 启动真实模型命令，导致 `modelscope`、`torch`、
  `torch_npu` 从系统 Python 解析

把宿主机编译链依赖加入 `pyproject.toml` 的 `ascend` extra，而不是只做一次性手工安装。

## Commands

环境检查：

```bash
scripts/check-ascend-runtime.sh
```

交互式 shell：

```bash
source scripts/ascend-env.sh
```

最小复现：

```bash
scripts/uv-run-ascend.sh .agents/skills/ascend-host-compile-env/scripts/check_ascend_host_env.py --op layernorm
```

真实链路复测：

```bash
scripts/uv-run-ascend.sh model_level_pipeline/executors/real_session_runner.py \
  --model-id 01-ai/Yi-6B \
  --model-source modelscope \
  --model-dir workspace/models/yi_6b \
  --candidate memory.copy_cast_cleanup \
  --dataset-path data/prompts_real.jsonl \
  --input-len 128 \
  --max-samples 4
```

## Guardrails

- 不要先改模型级 pipeline 或 operator drilldown 逻辑来掩盖环境问题。
- 不要把“环境缺依赖”误判成“kernel 优化失败”。
- 不要只在当前 shell 手装一个包就结束；要把依赖补回 `pyproject.toml` 的 `ascend` extra。
- 不要用系统 `python` 直接跑 NPU/ModelScope 真实链路；用 `scripts/uv-run-ascend.sh`
  或先 `source scripts/ascend-env.sh`。
- 只有最小复现脚本通过后，才恢复尝试 `torch_npu` fused op。

## References

- `references/host-compile-checklist.md`：宿主机 Ascend 编译链的排障清单和已知症状。
- `scripts/check_ascend_host_env.py`：最小环境检查与 fused op 复现脚本。
