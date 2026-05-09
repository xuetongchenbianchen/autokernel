"""Central registry validation for model-level optimization."""

from __future__ import annotations

from model_level_pipeline.core.schema import ActionSpec, Candidate

from .actions import all_actions, get_action
from .candidates import all_candidates, get_candidate


def validate_registry(
    *,
    candidates: tuple[Candidate, ...] | None = None,
    actions: dict[str, ActionSpec] | None = None,
) -> list[str]:
    """Return registry consistency errors; empty list means valid."""

    candidate_list = candidates or all_candidates()
    action_map = actions or all_actions()
    errors: list[str] = []

    candidate_ids = [candidate.id for candidate in candidate_list]
    duplicate_ids = sorted({candidate_id for candidate_id in candidate_ids if candidate_ids.count(candidate_id) > 1})
    errors.extend(f"duplicate candidate id: {candidate_id}" for candidate_id in duplicate_ids)

    for candidate in candidate_list:
        if not candidate.action_id:
            errors.append(f"{candidate.id}: missing action_id")
        elif candidate.action_id not in action_map:
            errors.append(f"{candidate.id}: action_id not registered: {candidate.action_id}")
        if not candidate.tags:
            errors.append(f"{candidate.id}: missing tags")
        for dependency in candidate.dependencies:
            if dependency not in candidate_ids:
                errors.append(f"{candidate.id}: unknown dependency: {dependency}")
        for conflict in candidate.conflicts:
            if conflict not in candidate_ids:
                errors.append(f"{candidate.id}: unknown conflict: {conflict}")

    candidate_action_ids = {candidate.action_id for candidate in candidate_list}
    for action_id in action_map:
        if action_id not in candidate_action_ids:
            errors.append(f"action has no candidate: {action_id}")

    return errors
