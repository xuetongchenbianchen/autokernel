"""NPU roofline cost model used by model-level planning.

This is the only tuner subset currently needed by ``model_level_pipeline``:
it supports lightweight compute-vs-memory classification and estimated op
time without pulling in the root ``tuner/`` search stack.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NPUSpec:
    name: str
    peak_tflops_fp16: float
    peak_bw_gb_s: float

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity at the roofline ridge, in FLOP/byte."""

        return (self.peak_tflops_fp16 * 1e12) / (self.peak_bw_gb_s * 1e9)


ASCEND_910B = NPUSpec("Ascend910B", peak_tflops_fp16=256.0, peak_bw_gb_s=1228.0)
ASCEND_910C = NPUSpec("Ascend910C", peak_tflops_fp16=512.0, peak_bw_gb_s=1600.0)


@dataclass(frozen=True)
class RooflineResult:
    flops: int
    bytes_accessed: int
    arithmetic_intensity: float
    ridge_point: float
    compute_time_us: float
    memory_time_us: float
    predicted_time_us: float
    bottleneck: str
    pct_peak_compute: float
    pct_peak_bandwidth: float


class CostModel:
    """Roofline cost model for a given NPU spec."""

    def __init__(self, spec: NPUSpec = ASCEND_910B):
        self.spec = spec

    def analyze(self, flops: int, bytes_accessed: int) -> RooflineResult:
        ai = flops / max(bytes_accessed, 1)
        compute_us = (flops / (self.spec.peak_tflops_fp16 * 1e12)) * 1e6
        memory_us = (bytes_accessed / (self.spec.peak_bw_gb_s * 1e9)) * 1e6
        predicted_us = max(compute_us, memory_us)
        bottleneck = "compute-bound" if ai >= self.spec.ridge_point else "memory-bound"
        pct_compute = (compute_us / predicted_us * 100) if predicted_us > 0 else 0.0
        pct_bw = (memory_us / predicted_us * 100) if predicted_us > 0 else 0.0
        return RooflineResult(
            flops=flops,
            bytes_accessed=bytes_accessed,
            arithmetic_intensity=round(ai, 2),
            ridge_point=round(self.spec.ridge_point, 2),
            compute_time_us=round(compute_us, 3),
            memory_time_us=round(memory_us, 3),
            predicted_time_us=round(predicted_us, 3),
            bottleneck=bottleneck,
            pct_peak_compute=round(min(pct_compute, 100.0), 1),
            pct_peak_bandwidth=round(min(pct_bw, 100.0), 1),
        )

    def matmul(self, m: int, n: int, k: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 2 * m * n * k
        bytes_accessed = (m * k + k * n + m * n) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def layernorm(self, m: int, n: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 5 * m * n
        bytes_accessed = (2 * m * n + 2 * n) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def rmsnorm(self, m: int, n: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 3 * m * n
        bytes_accessed = (2 * m * n + n) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def softmax(self, m: int, n: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 5 * m * n
        bytes_accessed = 2 * m * n * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def flash_attention(self, b: int, h: int, n: int, d: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = b * h * (2 * n * n * d + 3 * n * n + 2 * n * n * d)
        bytes_accessed = b * h * (3 * n * d + n * n) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def fused_mlp(self, m: int, n: int, k: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 2 * m * k * n * 3
        bytes_accessed = (m * k + k * n * 3 + m * n) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def rotary_embedding(self, b: int, h: int, n: int, d: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 6 * b * h * n * d
        bytes_accessed = 2 * b * h * n * d * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def cross_entropy(self, batch: int, vocab: int, dtype_bytes: int = 2) -> RooflineResult:
        flops = 3 * batch * vocab
        bytes_accessed = (batch * vocab + batch) * dtype_bytes
        return self.analyze(flops, bytes_accessed)

    def analyze_op(self, op_type: str, shape: dict[str, int], dtype_bytes: int = 2) -> RooflineResult | None:
        try:
            if op_type == "matmul":
                return self.matmul(shape["M"], shape["N"], shape["K"], dtype_bytes)
            if op_type == "layernorm":
                return self.layernorm(shape["M"], shape["N"], dtype_bytes)
            if op_type == "rmsnorm":
                return self.rmsnorm(shape["M"], shape["N"], dtype_bytes)
            if op_type == "softmax":
                return self.softmax(shape["M"], shape["N"], dtype_bytes)
            if op_type == "flash_attention":
                return self.flash_attention(shape["B"], shape["H"], shape["N"], shape["D"], dtype_bytes)
            if op_type == "fused_mlp":
                return self.fused_mlp(shape["M"], shape["N"], shape["K"], dtype_bytes)
            if op_type == "rotary_embedding":
                return self.rotary_embedding(shape["B"], shape["H"], shape["N"], shape["D"], dtype_bytes)
            if op_type == "cross_entropy":
                return self.cross_entropy(shape["batch"], shape["vocab"], dtype_bytes)
        except KeyError:
            return None
        return None
