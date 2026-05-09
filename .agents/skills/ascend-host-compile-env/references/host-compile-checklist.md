# Ascend Host Compile Checklist

## Symptoms

- `npu-smi info` 正常，但 fused op 首次调用失败。
- `torch.npu.is_available()` 为 `True`，但 `torch_npu.npu_*` 算子触发 `ACL 500001`。
- 日志中出现 `Environment_Error_Failed_To_Import_Python_Module(EC0010)`。

## Check Order

1. 宿主机设备：
   - `npu-smi info`
2. Ascend 环境变量：
   - 优先 `scripts/check-ascend-runtime.sh`
   - 交互式 shell 用 `source scripts/ascend-env.sh`
3. 项目 Python：
   - 必须使用项目 `.venv/bin/python`
   - 单条 Python 命令优先用 `scripts/uv-run-ascend.sh ...`
4. `torch_npu` 可用性：
   - `import torch_npu`
   - `torch.npu.is_available()`
   - `torch.npu.device_count()`
5. 最小 fused op 复现：
   - 先测单个小张量，不要先跑整套 benchmark
6. 从异常里提取缺失模块：
   - 如 `decorator`
   - 如 `scipy`

## Project Rule

发现缺失 Python 模块时：

- 先补到项目 `pyproject.toml` 的 `ascend` extra
- 再执行 `./scripts/uv-sync-ascend.sh`
- 再跑最小复现

不要只做一次性 `pip install`，否则环境知识无法沉淀，后续宿主机复现还会再次失败。

## Repository Runtime Entrypoints

- `scripts/ascend-env.sh`: source 到当前 shell，加载
  `/usr/local/Ascend/ascend-toolkit/set_env.sh`、项目 `.venv` 和 repo `PYTHONPATH`。
- `scripts/uv-run-ascend.sh`: 每次执行一个 Python 命令前自动 source
  `scripts/ascend-env.sh`，适合真实模型 session、profile、verify、测试。
- `scripts/check-ascend-runtime.sh`: 检查 `torch`、`torch_npu`、`modelscope`、
  `torch.npu.is_available()`、设备数和一个最小 NPU tensor 运算。

如果 blocker 里出现 `modelscope=not found`、`torch=not importable` 或
`torch_npu=not importable`，先用这些入口复测；不要直接判断为机器没有 NPU runtime。

## Current Known Case

在本仓库的宿主机 Ascend 环境里，`torch_npu.npu_layer_norm_eval` 编译链至少依赖：

- `attrs`
- `decorator`
- `psutil`
- `scipy`

如果继续报 `EC0010`，继续按错误里缺失的模块逐个补齐，并回写到 `ascend` extra。
