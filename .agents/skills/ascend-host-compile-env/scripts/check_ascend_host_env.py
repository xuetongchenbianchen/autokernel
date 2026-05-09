#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch
import torch_npu


def check_base() -> None:
    print("torch_npu_import", True)
    print("torch_npu_available", torch.npu.is_available())
    print("device_count", torch.npu.device_count())
    if torch.npu.device_count() > 0:
        print("device_name", torch.npu.get_device_name(0))


def check_layernorm() -> None:
    x = torch.randn(32, 128, device="npu", dtype=torch.float16)
    w = torch.ones(128, device="npu", dtype=torch.float16)
    b = torch.zeros(128, device="npu", dtype=torch.float16)
    out = torch_npu.npu_layer_norm_eval(x, [128], w, b, 1e-5)[0]
    print("layernorm_ok", True)
    print("shape", tuple(out.shape))
    print("dtype", out.dtype)
    print("device", out.device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=["base", "layernorm"], default="base")
    args = parser.parse_args()

    check_base()
    if args.op == "layernorm":
        check_layernorm()


if __name__ == "__main__":
    main()
