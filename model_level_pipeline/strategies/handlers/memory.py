"""Memory-related concrete action handlers."""

from __future__ import annotations

from typing import Any

from model_level_pipeline.core.schema import Candidate
from model_level_pipeline.executors.patch_executor import ActionContext, ActionNotImplementedError
from model_level_pipeline.strategies.handlers.patch_based import PatchBasedActionHandler
from model_level_pipeline.strategies.memory import (
    CopyCastCleanupPatchActor,
    CopyCastCleanupPatchActorError,
    GeneratedCopyCastCleanupPatch,
)


class CopyCastCleanupHandler(PatchBasedActionHandler):
    """Patch-based handler for conservative copy/cast cleanup experiments.

    The handler prefers an explicit patch supplied by metadata or by the
    conventional workspace path.  If metadata provides a copy/cast patch actor
    request, the handler can generate a reviewed explicit patch and still apply
    it through ``PatchApplier``.  It does not auto-edit arbitrary ``.to()``,
    ``copy_()``, or ``contiguous()`` calls.
    """

    action_id = "memory.copy_cast_cleanup"
    action_label = "copy/cast cleanup"
    planned_description = (
        "Apply a pre-generated, reviewed patch that removes redundant "
        "copy/cast/layout conversions."
    )
    applied_description = "Applied explicit copy/cast cleanup patch."

    def __init__(self, patch_applier: Any | None = None, patch_actor: CopyCastCleanupPatchActor | None = None):
        super().__init__(patch_applier=patch_applier)
        self.patch_actor = patch_actor or CopyCastCleanupPatchActor()

    def _generate_patch(self, candidate: Candidate, context: ActionContext) -> GeneratedCopyCastCleanupPatch | None:
        actor_metadata = self._actor_metadata(context)
        if actor_metadata is None:
            return None
        try:
            return self.patch_actor.generate(
                repo_dir=context.repo_dir,
                workspace=self._action_workspace(context) / "generated",
                metadata=actor_metadata,
            )
        except CopyCastCleanupPatchActorError as exc:
            raise ActionNotImplementedError(str(exc)) from exc

    def _actor_metadata(self, context: ActionContext) -> dict[str, Any] | None:
        actors = context.metadata.get("patch_actors")
        if isinstance(actors, dict):
            actor_metadata = actors.get(self.action_id)
            if actor_metadata is False or actor_metadata is None:
                return None
            if isinstance(actor_metadata, dict):
                return actor_metadata
            raise ActionNotImplementedError(f"patch_actors['{self.action_id}'] must be an object")

        actor_metadata = context.metadata.get("patch_actor")
        if actor_metadata is False or actor_metadata is None:
            return None
        if isinstance(actor_metadata, dict):
            if actor_metadata.get("action_id") not in (None, self.action_id):
                return None
            return actor_metadata
        raise ActionNotImplementedError("patch_actor must be an object")
