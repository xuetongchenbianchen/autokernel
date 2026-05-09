"""Verification command builders and verification_result.json readers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VerifyCommand:
    argv: list[str]
    cwd: Path
    reads: list[Path] = field(default_factory=list)
    writes: list[Path] = field(default_factory=list)

    def shell_display(self) -> str:
        return " ".join(self.argv)


@dataclass(frozen=True)
class VerificationReportData:
    path: Path
    model: str = "unknown"
    input_shape: str = ""
    dtype: str = ""
    device_name: str = ""
    correctness: str = "UNKNOWN"
    original_latency_ms: float | None = None
    optimized_latency_ms: float | None = None
    end_to_end_speedup: float | None = None
    kernels_replaced: int = 0
    max_abs_error: float | None = None
    mean_abs_error: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_verify_command(
    *,
    repo_dir: Path,
    model: str | None = None,
    class_name: str | None = None,
    pretrained: str | None = None,
    module: str | None = None,
    input_shape: str = "1,2048",
    dtype: str = "float16",
    workspace: str | Path | None = None,
    output_json: str | Path | None = None,
    diagnose: bool = False,
    warmup: int | None = None,
    timed: int | None = None,
    dataset_path: str | Path | None = None,
    prompt_field: str = "prompt",
    max_samples: int | None = None,
    max_input_tokens: int | None = None,
    trust_remote_code: bool = True,
    runner: list[str] | None = None,
) -> VerifyCommand:
    """Build, but do not execute, the fixed root verify.py command."""

    argv = list(runner or ["python"])
    argv.append("verify.py")
    reads: list[Path] = []
    writes: list[Path] = []

    if pretrained:
        argv.extend(["--module", module or "transformers", "--class-name", class_name or "AutoModelForCausalLM", "--pretrained", pretrained])
    else:
        model_path = model or "models/gpt2.py"
        argv.extend(["--model", model_path, "--class-name", class_name or "GPT2"])
        reads.append(repo_dir / model_path)

    if input_shape:
        argv.extend(["--input-shape", input_shape])
    if dtype:
        argv.extend(["--dtype", dtype])
    if warmup is not None:
        argv.extend(["--warmup", str(warmup)])
    if timed is not None:
        argv.extend(["--timed", str(timed)])
    if diagnose:
        argv.append("--diagnose")
    if dataset_path is not None:
        dataset = Path(dataset_path)
        argv.extend(["--dataset-path", str(dataset), "--prompt-field", prompt_field])
        reads.append(dataset if dataset.is_absolute() else repo_dir / dataset)
    if max_samples is not None:
        argv.extend(["--max-samples", str(max_samples)])
    if max_input_tokens is not None:
        argv.extend(["--max-input-tokens", str(max_input_tokens)])
    if not trust_remote_code:
        argv.append("--no-trust-remote-code")

    workspace_path = Path(workspace) if workspace is not None else repo_dir / "workspace"
    if workspace is not None:
        argv.extend(["--workspace", str(workspace_path)])
    reads.append(workspace_path)
    writes.append(workspace_path / "verification_result.json")

    if output_json is not None:
        output_path = Path(output_json)
        argv.extend(["--json", str(output_path)])
        writes.append(output_path if output_path.is_absolute() else repo_dir / output_path)

    return VerifyCommand(argv=argv, cwd=repo_dir, reads=reads, writes=writes)


def load_verification_json(path: str | Path) -> VerificationReportData:
    """Load verification_result.json without importing the verifier runtime."""

    report_path = Path(path)
    if not report_path.exists():
        return VerificationReportData(path=report_path, notes=[f"Verification result missing: {report_path}"])
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return VerificationReportData(path=report_path, notes=[f"Failed to parse verification result {report_path}: {exc}"])
    if not isinstance(data, dict):
        return VerificationReportData(path=report_path, notes=[f"Verification result is not a JSON object: {report_path}"])

    reference = data.get("reference") if isinstance(data.get("reference"), dict) else {}
    optimized = data.get("optimized") if isinstance(data.get("optimized"), dict) else {}
    verification = data.get("verification") if isinstance(data.get("verification"), dict) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    kernels = optimized.get("kernels_replaced")
    kernel_count = len(kernels) if isinstance(kernels, list) else int(summary.get("kernels_replaced") or 0)

    return VerificationReportData(
        path=report_path,
        model=str(data.get("model") or "unknown"),
        input_shape=str(data.get("input_shape") or ""),
        dtype=str(data.get("dtype") or ""),
        device_name=str(data.get("device_name") or ""),
        correctness=str(verification.get("correctness") or data.get("correctness") or "UNKNOWN"),
        original_latency_ms=_to_float(summary.get("original_latency_ms") or reference.get("latency_ms")),
        optimized_latency_ms=_to_float(summary.get("optimized_latency_ms") or optimized.get("latency_ms")),
        end_to_end_speedup=_to_float(summary.get("end_to_end_speedup") or data.get("end_to_end_speedup")),
        kernels_replaced=kernel_count,
        max_abs_error=_to_float(verification.get("max_abs_error")),
        mean_abs_error=_to_float(verification.get("mean_abs_error")),
        raw=data,
    )
