"""Human-readable report formatting for model-level plans and workflows."""

from __future__ import annotations

from model_level_pipeline.core.schema import PipelinePlan, WorkflowStep


def format_plan(plan: PipelinePlan, *, top_ops: int = 5) -> str:
    lines = [
        f"# Model-level optimization plan: {plan.model_id}",
        f"run_dir: `{plan.run_dir}`",
        f"status: {plan.status}",
        f"baseline_latency_s: {plan.baseline_latency_s if plan.baseline_latency_s is not None else '-'}",
        f"current_best_latency_s: {plan.current_best_latency_s if plan.current_best_latency_s is not None else '-'}",
        f"speedup: {plan.speedup if plan.speedup is not None else '-'}",
        f"current_best_experiment: {plan.current_best_experiment or '-'}",
        "",
        "## Candidates",
    ]
    if not plan.candidates:
        lines.append("- No candidates generated.")
    for idx, candidate in enumerate(plan.candidates, 1):
        family = f" family={candidate.strategy_family}" if candidate.strategy_family else ""
        phase = f" phase={candidate.phase}" if candidate.phase else ""
        lines.append(
            f"{idx}. **{candidate.target}** [{candidate.severity}] evidence={candidate.duration_ms:.3f} ms "
            f"drilldown={'yes' if candidate.op_level_drilldown else 'no'}{family}{phase}"
        )
        lines.append(f"   - why: {candidate.rationale}")
        lines.append(f"   - next: {candidate.suggested_action}")
        if candidate.evidence_ops:
            shown = ", ".join(f"{h.name}={h.duration_ms:.3f}ms" for h in candidate.evidence_ops[:top_ops])
            lines.append(f"   - ops: {shown}")
    if plan.notes:
        lines.extend(["", "## Notes"])
        lines.extend(f"- {note}" for note in plan.notes)
    return "\n".join(lines)


def format_workflow(steps: list[WorkflowStep]) -> str:
    if not steps:
        return "## Workflow\n- No workflow steps generated."
    lines = ["## Workflow"]
    for idx, step in enumerate(steps, 1):
        command = f"\n   - cmd: {' '.join(step.command)}" if step.command else ""
        lines.append(f"{idx}. **{step.phase}** `{step.target}` - {step.rationale}{command}")
    return "\n".join(lines)
