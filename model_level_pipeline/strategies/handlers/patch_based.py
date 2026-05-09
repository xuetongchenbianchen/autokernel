"""Base class for explicit-patch action handlers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_level_pipeline.core.schema import Candidate
from model_level_pipeline.executors.patch_applier import PatchApplier, PatchApplyError, PatchRevertError
from model_level_pipeline.executors.patch_executor import (
    ActionContext,
    ActionHandle,
    ActionNotImplementedError,
    PatchPlan,
)


class PatchBasedActionHandler:
    """Conservative handler that only applies reviewed explicit git patches."""

    action_id: str
    action_label: str
    planned_description: str
    applied_description: str

    def __init__(self, patch_applier: PatchApplier | None = None):
        self.patch_applier = patch_applier or PatchApplier()

    def apply(self, candidate: Candidate, context: ActionContext, *, dry_run: bool = False) -> ActionHandle:
        patch_file = self._resolve_patch_file(context)
        generated_artifacts: dict[str, Any] = {}
        if (patch_file is None or not patch_file.exists()) and not dry_run:
            generated_patch = self._generate_patch(candidate, context)
            if generated_patch is not None:
                patch_file = generated_patch.patch_file
                generated_artifacts = generated_patch.artifacts()
        if patch_file is not None:
            patch_file = patch_file.resolve()
        repo_dir = context.repo_dir.resolve()
        patch_plan = PatchPlan(
            target=candidate.target,
            files=tuple(self._patch_targets(patch_file, repo_dir)) if patch_file and patch_file.exists() else (),
            description=self.planned_description,
            commands=((("git", "apply", str(patch_file)),) if patch_file else ()),
        )
        if dry_run:
            return ActionHandle(
                action_id=self.action_id,
                candidate_id=candidate.id,
                status="planned",
                patch_plan=patch_plan,
                artifacts={"patch_file": str(patch_file)} if patch_file else {},
                message="dry-run only; patch would be applied if present",
                reversible=False,
            )

        if patch_file is None or not patch_file.exists():
            raise ActionNotImplementedError(
                f"{self.action_id} requires an explicit patch file. "
                f"Set context.metadata['patches']['{self.action_id}'], "
                "context.metadata['patch_file'], or place the patch at "
                f"workspace/patches/{self.action_id}.patch. "
                "For handlers with a framework patch actor, provide "
                f"context.metadata['patch_actors']['{self.action_id}']."
            )

        action_ws = self._action_workspace(context).resolve()
        try:
            patch_result = self.patch_applier.apply(
                repo_dir=repo_dir,
                patch_file=patch_file,
                workspace=action_ws,
            )
        except PatchApplyError as exc:
            raise ActionNotImplementedError(str(exc)) from exc

        artifacts = patch_result.artifacts()
        artifacts.update(generated_artifacts)
        return ActionHandle(
            action_id=self.action_id,
            candidate_id=candidate.id,
            status="applied",
            patch_plan=PatchPlan(
                target=candidate.target,
                files=patch_result.modified_files,
                description=self.applied_description,
                commands=(patch_result.apply_command,),
            ),
            artifacts=artifacts,
            message=f"{self.action_label} patch applied",
            reversible=True,
        )

    def revert(self, handle: ActionHandle, context: ActionContext) -> None:
        backup_dir_text = handle.artifacts.get("backup_dir")
        modified = handle.artifacts.get("modified_files", "")
        if not backup_dir_text or not modified:
            return
        backup_dir = Path(backup_dir_text).resolve()
        try:
            self.patch_applier.revert_artifacts(
                repo_dir=context.repo_dir,
                backup_dir=backup_dir,
                modified_files=tuple(modified.splitlines()),
            )
        except PatchRevertError as exc:
            raise ActionNotImplementedError(str(exc)) from exc

    def _resolve_patch_file(self, context: ActionContext) -> Path | None:
        patches = context.metadata.get("patches")
        if isinstance(patches, dict) and self.action_id in patches:
            return Path(patches[self.action_id])
        if context.metadata.get("patch_file"):
            return Path(str(context.metadata["patch_file"]))
        patch_dir = Path(str(context.metadata.get("patch_dir", context.workspace / "patches")))
        return patch_dir / f"{self.action_id}.patch"

    def _action_workspace(self, context: ActionContext) -> Path:
        action_ws = context.workspace.resolve() / "actions" / self.action_id
        action_ws.mkdir(parents=True, exist_ok=True)
        return action_ws

    def _patch_targets(self, patch_file: Path, repo_dir: Path) -> list[Path]:
        try:
            return self.patch_applier.patch_targets(patch_file, repo_dir)
        except PatchApplyError as exc:
            raise ActionNotImplementedError(str(exc)) from exc

    def _generate_patch(self, candidate: Candidate, context: ActionContext) -> Any | None:
        return None
