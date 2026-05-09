"""Trace comparison helpers for before/after profile evidence."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TraceDelta:
    op_name: str
    before_ms: float
    after_ms: float

    @property
    def delta_ms(self) -> float:
        return self.after_ms - self.before_ms

    @property
    def speedup(self) -> float | None:
        if self.after_ms == 0:
            return None
        return self.before_ms / self.after_ms
