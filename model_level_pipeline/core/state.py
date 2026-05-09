"""Model-level kept/revert/move-on optimization state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from model_level_pipeline.core.schema import Candidate, Experiment, Result, Verdict


OptimizationStatus = Literal["planning", "executing", "verifying", "recording", "completed", "blocked"]


@dataclass
class OptimizationState:
    state_id: str
    model_id: str
    baseline_experiment_id: str | None = None
    current_experiment_id: str | None = None
    applied_candidates: list[str] = field(default_factory=list)
    reverted_candidates: dict[str, str] = field(default_factory=dict)
    moved_on_candidates: dict[str, str] = field(default_factory=dict)
    experiments: dict[str, Experiment] = field(default_factory=dict)
    current_metrics: dict[str, Any] = field(default_factory=dict)
    facts: set[str] = field(default_factory=set)
    no_gain_rounds: int = 0
    status: OptimizationStatus = "planning"

    def can_apply(self, candidate: Candidate) -> bool:
        if candidate.id in self.applied_candidates:
            return False
        if candidate.id in self.reverted_candidates:
            return False
        if candidate.id in self.moved_on_candidates:
            return False
        if any(dep not in self.applied_candidates for dep in candidate.dependencies):
            return False
        if any(conflict in self.applied_candidates for conflict in candidate.conflicts):
            return False
        if any(prereq not in self.facts for prereq in candidate.prerequisites):
            return False
        return True

    def register_experiment(self, experiment: Experiment) -> None:
        self.experiments[experiment.id] = experiment

    def transition(self, experiment_id: str, result: Result, verdict: Verdict, reason: str) -> None:
        experiment = self.experiments[experiment_id]
        experiment.result = result
        candidate_ids = list(result.candidate_ids)

        if verdict == Verdict.KEEP:
            for candidate_id in candidate_ids:
                if candidate_id not in self.applied_candidates:
                    self.applied_candidates.append(candidate_id)
            self.current_experiment_id = experiment_id
            self.current_metrics = result.after_metrics
            self.no_gain_rounds = 0
            self.status = "recording"
            return

        if verdict == Verdict.REVERT:
            for candidate_id in candidate_ids:
                self.reverted_candidates[candidate_id] = reason
            self.no_gain_rounds += 1
            self.status = "executing"
            return

        if verdict == Verdict.MOVE_ON:
            for candidate_id in candidate_ids:
                self.moved_on_candidates[candidate_id] = reason
            self.no_gain_rounds += 1
            self.status = "planning"
            return

        if verdict == Verdict.STOP:
            self.status = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "model_id": self.model_id,
            "baseline_experiment_id": self.baseline_experiment_id,
            "current_experiment_id": self.current_experiment_id,
            "applied_candidates": list(self.applied_candidates),
            "reverted_candidates": dict(self.reverted_candidates),
            "moved_on_candidates": dict(self.moved_on_candidates),
            "experiments": {key: exp.to_dict() for key, exp in self.experiments.items()},
            "current_metrics": {
                key: value.to_dict() if hasattr(value, "to_dict") else value
                for key, value in self.current_metrics.items()
            },
            "facts": sorted(self.facts),
            "no_gain_rounds": self.no_gain_rounds,
            "status": self.status,
        }
