"""Core lifecycle, state, and decision logic for model-level optimization."""

from .decision import DecisionConfig, DecisionEngine, choose_next_candidate, should_drilldown
from .pipeline import OptimizationPipeline, build_model_workflow, build_plan, build_plan_from_artifacts
from .schema import (
    Candidate,
    Direction,
    Experiment,
    ExperimentSpec,
    ExperimentStatus,
    Hotspot,
    Metric,
    Objective,
    OptimizationCandidate,
    Phase,
    PipelinePlan,
    Plan,
    ProfileReport,
    Result,
    Scenario,
    Verdict,
    WorkflowStep,
)
from .state import OptimizationState

__all__ = [
    "Candidate",
    "DecisionConfig",
    "DecisionEngine",
    "Direction",
    "Experiment",
    "ExperimentSpec",
    "ExperimentStatus",
    "Hotspot",
    "Metric",
    "Objective",
    "OptimizationCandidate",
    "OptimizationPipeline",
    "OptimizationState",
    "Phase",
    "PipelinePlan",
    "Plan",
    "ProfileReport",
    "Result",
    "Scenario",
    "Verdict",
    "WorkflowStep",
    "build_model_workflow",
    "build_plan",
    "build_plan_from_artifacts",
    "choose_next_candidate",
    "should_drilldown",
]
