"""Action dispatch and patch execution helpers.

The dispatcher is intentionally conservative: it can route a selected
Candidate.action_id to an action handler, but planned actions do not pretend to
modify the model.  Real apply/revert implementations can be registered later
without changing core.pipeline or decision.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from model_level_pipeline.core.schema import ActionSpec, Candidate, Plan
from model_level_pipeline.strategies import all_actions


@dataclass(frozen=True)
class PatchPlan:
    target: str
    files: tuple[Path, ...] = ()
    description: str = ""
    commands: tuple[tuple[str, ...], ...] = field(default_factory=tuple)


def describe_patch_plan(plan: PatchPlan) -> str:
    files = ", ".join(str(path) for path in plan.files) if plan.files else "no files"
    return f"{plan.target}: {plan.description} ({files})"


@dataclass(frozen=True)
class ActionContext:
    repo_dir: Path
    workspace: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionHandle:
    action_id: str
    candidate_id: str
    status: str
    patch_plan: PatchPlan | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    message: str = ""
    reversible: bool = False
    final_status: str | None = None
    revert_error: str | None = None

    def mark_final_status(self, final_status: str, *, revert_error: str | None = None) -> "ActionHandle":
        return replace(self, final_status=final_status, revert_error=revert_error)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "action_id": self.action_id,
            "candidate_id": self.candidate_id,
            "status": self.status,
            "patch_plan": {
                "target": self.patch_plan.target,
                "files": [str(path) for path in self.patch_plan.files],
                "description": self.patch_plan.description,
                "commands": [list(command) for command in self.patch_plan.commands],
            } if self.patch_plan is not None else None,
            "artifacts": dict(self.artifacts),
            "message": self.message,
            "reversible": self.reversible,
        }
        if self.final_status is not None:
            data["final_status"] = self.final_status
        if self.revert_error is not None:
            data["revert_error"] = self.revert_error
        return data


@dataclass(frozen=True)
class PlanHandle:
    plan_id: str
    handles: tuple[ActionHandle, ...]

    def mark_final_status(self, final_status: str, *, revert_error: str | None = None) -> "PlanHandle":
        return replace(
            self,
            handles=tuple(handle.mark_final_status(final_status, revert_error=revert_error) for handle in self.handles),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "handles": [handle.to_dict() for handle in self.handles],
        }


class ActionDispatchError(RuntimeError):
    pass


class ActionNotRegisteredError(ActionDispatchError):
    pass


class ActionNotImplementedError(ActionDispatchError):
    pass


class ActionHandler(Protocol):
    action_id: str

    def apply(self, candidate: Candidate, context: ActionContext, *, dry_run: bool = False) -> ActionHandle:
        ...

    def revert(self, handle: ActionHandle, context: ActionContext) -> None:
        ...


class PlannedActionHandler:
    """Handler for known actions that do not yet have concrete patch code."""

    def __init__(self, action: ActionSpec):
        self.action = action
        self.action_id = action.action_id

    def apply(self, candidate: Candidate, context: ActionContext, *, dry_run: bool = False) -> ActionHandle:
        patch_plan = PatchPlan(
            target=candidate.target,
            description=(
                f"{candidate.name} is registered as {self.action.status}; "
                f"apply_ref={self.action.apply_ref or 'none'}"
            ),
        )
        if dry_run:
            return ActionHandle(
                action_id=self.action_id,
                candidate_id=candidate.id,
                status="planned",
                patch_plan=patch_plan,
                message="dry-run only; no model files were changed",
                reversible=False,
            )
        raise ActionNotImplementedError(
            f"Action {self.action_id} is registered but not implemented yet "
            f"(apply_ref={self.action.apply_ref or 'none'})"
        )

    def revert(self, handle: ActionHandle, context: ActionContext) -> None:
        return None


class ActionDispatcher:
    """Resolve Candidate.action_id and apply/revert through registered handlers."""

    def __init__(
        self,
        *,
        actions: dict[str, ActionSpec] | None = None,
        handlers: dict[str, ActionHandler] | None = None,
    ):
        self.actions = actions or all_actions()
        self.handlers: dict[str, ActionHandler] = {}
        for action_id, action in self.actions.items():
            self.handlers[action_id] = PlannedActionHandler(action)
        from model_level_pipeline.strategies.handlers import default_action_handlers

        self.handlers.update(default_action_handlers())
        if handlers:
            self.handlers.update(handlers)

    def get_action(self, action_id: str) -> ActionSpec:
        action = self.actions.get(action_id)
        if action is None:
            raise ActionNotRegisteredError(f"Action is not registered: {action_id}")
        return action

    def apply_candidate(self, candidate: Candidate, context: ActionContext, *, dry_run: bool = False) -> ActionHandle:
        self.get_action(candidate.action_id)
        handler = self.handlers.get(candidate.action_id)
        if handler is None:
            raise ActionNotImplementedError(f"No handler registered for action: {candidate.action_id}")
        return handler.apply(candidate, context, dry_run=dry_run)

    def apply_plan(self, plan: Plan, context: ActionContext, *, dry_run: bool = False) -> PlanHandle:
        handles = tuple(
            self.apply_candidate(candidate, context, dry_run=dry_run)
            for candidate in plan.candidates
        )
        return PlanHandle(plan_id=plan.id, handles=handles)

    def revert(self, plan_handle: PlanHandle | ActionHandle, context: ActionContext) -> None:
        handles = plan_handle.handles if isinstance(plan_handle, PlanHandle) else (plan_handle,)
        for handle in reversed(handles):
            handler = self.handlers.get(handle.action_id)
            if handler is not None and handle.reversible:
                handler.revert(handle, context)


def build_dispatch_apply_fn(
    dispatcher: ActionDispatcher,
    context: ActionContext,
    *,
    dry_run: bool = False,
):
    def apply_fn(plan: Plan) -> PlanHandle:
        return dispatcher.apply_plan(plan, context, dry_run=dry_run)

    return apply_fn


def build_dispatch_revert_fn(dispatcher: ActionDispatcher, context: ActionContext):
    def revert_fn(handle: object) -> None:
        if isinstance(handle, (PlanHandle, ActionHandle)):
            dispatcher.revert(handle, context)

    return revert_fn
