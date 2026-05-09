"""Performance validation summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceSummary:
    baseline_latency_ms: float | None = None
    optimized_latency_ms: float | None = None
    throughput: float | None = None
    peak_memory_mb: float | None = None

    @property
    def speedup(self) -> float | None:
        if not self.baseline_latency_ms or not self.optimized_latency_ms:
            return None
        return self.baseline_latency_ms / self.optimized_latency_ms
