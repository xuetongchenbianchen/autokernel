"""Correctness validation summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorrectnessSummary:
    status: str = "UNKNOWN"
    max_abs_error: float | None = None
    mean_abs_error: float | None = None
    cosine_similarity: float | None = None

    @property
    def passed(self) -> bool:
        return self.status.upper() == "PASS"
