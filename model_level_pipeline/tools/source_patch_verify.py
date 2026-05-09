"""Verify source patches by comparing disabled-patch and enabled-patch outputs.

This verifier is for model-level git patches such as import hooks or module
rewrites.  It intentionally does not look for ``workspace/*_optimized.py``
single-operator kernels.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model_level_pipeline.tools.verify import VerifyCommand


DEFAULT_DISABLE_ENV = "AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1"


@dataclass(frozen=True)
class SourcePatchVerifyConfig:
    repo_dir: Path
    model: str | None = None
    module: str | None = None
    class_name: str = "AutoModelForCausalLM"
    pretrained: str | None = None
    input_shape: str = "1,2048"
    dtype: str = "float16"
    workspace: Path = Path("workspace/source_patch_verify")
    dataset_path: Path | None = None
    prompt_field: str = "prompt"
    max_samples: int | None = None
    max_input_tokens: int | None = None
    trust_remote_code: bool = True
    device: str = "npu"
    atol: float | None = None
    rtol: float | None = None
    disable_env: str = DEFAULT_DISABLE_ENV
    runner: tuple[str, ...] = field(default_factory=lambda: (sys.executable,))


def build_source_patch_verify_command(
    *,
    repo_dir: Path,
    model: str | None = None,
    class_name: str | None = None,
    pretrained: str | None = None,
    module: str | None = None,
    input_shape: str = "1,2048",
    dtype: str = "float16",
    workspace: str | Path | None = None,
    dataset_path: str | Path | None = None,
    prompt_field: str = "prompt",
    max_samples: int | None = None,
    max_input_tokens: int | None = None,
    trust_remote_code: bool = True,
    device: str = "npu",
    atol: float | None = None,
    rtol: float | None = None,
    disable_env: str = DEFAULT_DISABLE_ENV,
    runner: list[str] | tuple[str, ...] | None = None,
) -> VerifyCommand:
    argv = list(runner or [sys.executable])
    argv.extend(["-m", "model_level_pipeline.tools.source_patch_verify"])
    if pretrained:
        argv.extend(["--module", module or "transformers", "--class-name", class_name or "AutoModelForCausalLM", "--pretrained", pretrained])
    else:
        argv.extend(["--model", model or "models/gpt2.py", "--class-name", class_name or "GPT2"])
    argv.extend(["--input-shape", input_shape, "--dtype", dtype, "--device", device])
    workspace_path = Path(workspace) if workspace is not None else repo_dir / "workspace" / "source_patch_verify"
    argv.extend(["--workspace", str(workspace_path)])
    if dataset_path is not None:
        argv.extend(["--dataset-path", str(dataset_path), "--prompt-field", prompt_field])
    if max_samples is not None:
        argv.extend(["--max-samples", str(max_samples)])
    if max_input_tokens is not None:
        argv.extend(["--max-input-tokens", str(max_input_tokens)])
    if not trust_remote_code:
        argv.append("--no-trust-remote-code")
    if atol is not None:
        argv.extend(["--atol", str(atol)])
    if rtol is not None:
        argv.extend(["--rtol", str(rtol)])
    if disable_env:
        argv.extend(["--disable-env", disable_env])
    reads: list[Path] = [workspace_path]
    if model and not pretrained:
        reads.append(repo_dir / model)
    if dataset_path is not None:
        dataset = Path(dataset_path)
        reads.append(dataset if dataset.is_absolute() else repo_dir / dataset)
    return VerifyCommand(
        argv=argv,
        cwd=repo_dir,
        reads=reads,
        writes=[workspace_path / "verification_result.json"],
    )


def run_source_patch_verify(config: SourcePatchVerifyConfig) -> dict[str, Any]:
    config.workspace.mkdir(parents=True, exist_ok=True)
    ref_tensor = config.workspace / "reference_output.pt"
    patched_tensor = config.workspace / "patched_output.pt"
    ref_json = config.workspace / "reference_worker.json"
    patched_json = config.workspace / "patched_worker.json"

    common = _worker_args(config)
    reference = _run_worker(
        config,
        [*common, "--output-tensor", str(ref_tensor), "--output-json", str(ref_json)],
        extra_env=_env_assignments(config.disable_env),
        label="reference_disabled_patch",
    )
    if reference.returncode != 0:
        return _failure_report(config, "reference worker failed", reference, None)

    patched = _run_worker(
        config,
        [*common, "--output-tensor", str(patched_tensor), "--output-json", str(patched_json)],
        extra_env={},
        label="patched_enabled",
    )
    if patched.returncode != 0:
        return _failure_report(config, "patched worker failed", reference, patched)

    report = _compare_tensors(config, ref_tensor, patched_tensor)
    report["workers"] = {
        "reference": _worker_record(reference, ref_json),
        "patched": _worker_record(patched, patched_json),
    }
    _write_report(config.workspace / "verification_result.json", report)
    return report


def _worker_args(config: SourcePatchVerifyConfig) -> list[str]:
    args = [
        "-m",
        "model_level_pipeline.tools.source_patch_verify",
        "--worker",
        "--input-shape",
        config.input_shape,
        "--dtype",
        config.dtype,
        "--device",
        config.device,
    ]
    if config.pretrained:
        args.extend(["--module", config.module or "transformers", "--class-name", config.class_name, "--pretrained", config.pretrained])
    else:
        args.extend(["--model", config.model or "models/gpt2.py", "--class-name", config.class_name])
    if config.dataset_path is not None:
        args.extend(["--dataset-path", str(config.dataset_path), "--prompt-field", config.prompt_field])
    if config.max_samples is not None:
        args.extend(["--max-samples", str(config.max_samples)])
    if config.max_input_tokens is not None:
        args.extend(["--max-input-tokens", str(config.max_input_tokens)])
    if not config.trust_remote_code:
        args.append("--no-trust-remote-code")
    return args


def _run_worker(
    config: SourcePatchVerifyConfig,
    args: list[str],
    *,
    extra_env: dict[str, str],
    label: str,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(extra_env)
    start = time.perf_counter()
    completed = subprocess.run(
        [*config.runner, *args],
        cwd=config.repo_dir,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    duration = time.perf_counter() - start
    object.__setattr__(completed, "_source_patch_label", label)
    object.__setattr__(completed, "_source_patch_duration_s", duration)
    return completed


def _env_assignments(text: str) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            assignments[item] = "1"
            continue
        key, value = item.split("=", 1)
        assignments[key.strip()] = value.strip()
    return assignments


def _failure_report(
    config: SourcePatchVerifyConfig,
    reason: str,
    reference: subprocess.CompletedProcess[str],
    patched: subprocess.CompletedProcess[str] | None,
) -> dict[str, Any]:
    report = _base_report(config)
    report["verification"] = {
        "correctness": "FAIL",
        "reason": reason,
        "max_abs_error": None,
        "mean_abs_error": None,
    }
    report["workers"] = {
        "reference": _worker_record(reference, None),
        "patched": _worker_record(patched, None) if patched is not None else None,
    }
    _write_report(config.workspace / "verification_result.json", report)
    return report


def _compare_tensors(config: SourcePatchVerifyConfig, reference_path: Path, patched_path: Path) -> dict[str, Any]:
    import torch

    reference = torch.load(reference_path, map_location="cpu")["tensor"]
    patched = torch.load(patched_path, map_location="cpu")["tensor"]
    report = _base_report(config)
    shapes_match = tuple(reference.shape) == tuple(patched.shape)
    if not shapes_match:
        report["verification"] = {
            "correctness": "FAIL",
            "reason": f"shape mismatch: reference={list(reference.shape)} patched={list(patched.shape)}",
            "max_abs_error": None,
            "mean_abs_error": None,
            "shapes_match": False,
        }
        _write_report(config.workspace / "verification_result.json", report)
        return report

    ref_float = reference.float()
    patched_float = patched.float()
    diff = (ref_float - patched_float).abs()
    max_abs_error = float(diff.max()) if diff.numel() else 0.0
    mean_abs_error = float(diff.mean()) if diff.numel() else 0.0
    dtype = _torch_dtype(torch, config.dtype)
    atol, rtol = _tolerances(dtype, config.atol, config.rtol)
    passes = bool(torch.allclose(ref_float, patched_float, atol=atol, rtol=rtol))
    report["reference"] = {"output_shape": list(reference.shape)}
    report["optimized"] = {"output_shape": list(patched.shape), "kernels_replaced": []}
    report["verification"] = {
        "correctness": "PASS" if passes else "FAIL",
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "atol": atol,
        "rtol": rtol,
        "shapes_match": True,
    }
    if not passes:
        report["verification"]["reason"] = (
            f"values exceed tolerance (atol={atol}, rtol={rtol}); "
            f"max_abs_error={max_abs_error:.6e}, mean_abs_error={mean_abs_error:.6e}"
        )
    _write_report(config.workspace / "verification_result.json", report)
    return report


def _base_report(config: SourcePatchVerifyConfig) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "producer": "model_level_pipeline.tools.source_patch_verify",
        "model": config.pretrained or config.model or config.class_name,
        "input_shape": config.input_shape,
        "dtype": config.dtype,
        "device": config.device,
        "device_name": config.device,
        "disable_env": config.disable_env,
        "summary": {"kernels_replaced": 0},
    }


def _worker_record(completed: subprocess.CompletedProcess[str] | None, worker_json: Path | None) -> dict[str, Any] | None:
    if completed is None:
        return None
    record: dict[str, Any] = {
        "label": getattr(completed, "_source_patch_label", ""),
        "returncode": completed.returncode,
        "duration_s": round(float(getattr(completed, "_source_patch_duration_s", 0.0)), 3),
        "stdout_tail": _tail(completed.stdout),
        "stderr_tail": _tail(completed.stderr),
    }
    if worker_json is not None and worker_json.exists():
        try:
            record["worker_json"] = json.loads(worker_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            record["worker_json"] = str(worker_json)
    return record


def _tail(text: str | None, limit: int = 4000) -> str:
    if not text:
        return ""
    return text[-limit:]


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _torch_dtype(torch: Any, dtype: str) -> Any:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    return mapping.get(dtype.lower(), torch.float32)


def _tolerances(dtype: Any, custom_atol: float | None, custom_rtol: float | None) -> tuple[float, float]:
    defaults = {
        "torch.float16": (1e-3, 1e-3),
        "torch.bfloat16": (2e-3, 2e-3),
        "torch.float32": (1e-5, 1e-5),
    }
    atol, rtol = defaults.get(str(dtype), (1e-4, 1e-4))
    return (custom_atol if custom_atol is not None else atol, custom_rtol if custom_rtol is not None else rtol)


def _worker_main(args: argparse.Namespace) -> int:
    import torch
    import torch_npu  # type: ignore[import-not-found]  # noqa: F401

    from model_level_pipeline.tools.profile import DeviceSpec, _synchronize, detect_device, load_model, prepare_model_and_input

    torch.manual_seed(42)
    config = _profile_config_from_args(args)
    device, _torch_npu = detect_device(config.device, allow_cpu=False)
    if not isinstance(device, DeviceSpec):
        raise RuntimeError("unexpected device detection result")
    model, _desc = load_model(config)
    model, inputs, dataset_manifest = prepare_model_and_input(torch, model, config, device)
    with torch.no_grad():
        output = _run_model_forward(model, inputs)
    _synchronize(torch, device.kind)
    tensor = _extract_tensor(output).detach().cpu()
    output_tensor = Path(args.output_tensor)
    output_tensor.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tensor": tensor}, output_tensor)
    payload = {
        "output_tensor": str(output_tensor),
        "output_shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "dataset": dataset_manifest,
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _profile_config_from_args(args: argparse.Namespace) -> Any:
    from model_level_pipeline.tools.profile import ProfileConfig

    input_shape = tuple(int(item.strip()) for item in args.input_shape.split(",") if item.strip())
    return ProfileConfig(
        model=args.model,
        module=args.module,
        class_name=args.class_name,
        pretrained=args.pretrained,
        input_shape=input_shape,
        dtype=args.dtype,
        device=args.device,
        dataset_path=args.dataset_path,
        prompt_field=args.prompt_field,
        max_samples=args.max_samples,
        max_input_tokens=args.max_input_tokens,
        trust_remote_code=args.trust_remote_code,
    )


def _run_model_forward(model: Any, inputs: dict[str, Any]) -> Any:
    if "input_ids" in inputs:
        try:
            return model(input_ids=inputs["input_ids"])
        except TypeError:
            return model(inputs["input_ids"])
    if "x" in inputs:
        try:
            return model(inputs["x"])
        except TypeError:
            return model(**inputs)
    return model(**inputs)


def _extract_tensor(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        for item in output:
            try:
                return _extract_tensor(item)
            except ValueError:
                continue
    if isinstance(output, dict):
        for key in ("logits", "last_hidden_state", "output", "hidden_states"):
            if key in output:
                return _extract_tensor(output[key])
        for item in output.values():
            try:
                return _extract_tensor(item)
            except ValueError:
                continue
    raise ValueError(f"cannot extract tensor from output type {type(output)}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify a source-level model patch.")
    parser.add_argument("--worker", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--module")
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--pretrained")
    parser.add_argument("--input-shape", default="1,2048")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="npu")
    parser.add_argument("--workspace", type=Path, default=Path("workspace/source_patch_verify"))
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--disable-env", default=DEFAULT_DISABLE_ENV)
    parser.add_argument("--output-tensor")
    parser.add_argument("--output-json")
    parser.set_defaults(trust_remote_code=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        if not args.output_tensor:
            raise SystemExit("--worker requires --output-tensor")
        return _worker_main(args)
    config = SourcePatchVerifyConfig(
        repo_dir=Path.cwd(),
        model=args.model,
        module=args.module,
        class_name=args.class_name,
        pretrained=args.pretrained,
        input_shape=args.input_shape,
        dtype=args.dtype,
        workspace=args.workspace,
        dataset_path=args.dataset_path,
        prompt_field=args.prompt_field,
        max_samples=args.max_samples,
        max_input_tokens=args.max_input_tokens,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
        atol=args.atol,
        rtol=args.rtol,
        disable_env=args.disable_env,
    )
    report = run_source_patch_verify(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("verification", {}).get("correctness") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
