"""Patch actor for conservative copy/cast cleanup experiments."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class CopyCastCleanupPatchActorError(RuntimeError):
    """Raised when a copy/cast cleanup patch cannot be generated safely."""


@dataclass(frozen=True)
class GeneratedCopyCastCleanupPatch:
    patch_file: Path
    target_files: tuple[Path, ...]
    patch_locations: tuple[dict[str, Any], ...]
    actor_id: str
    description: str

    def artifacts(self) -> dict[str, Any]:
        return {
            "generated_patch": str(self.patch_file),
            "patch_actor": self.actor_id,
            "patch_generation": self.description,
            "patch_locations": [dict(location) for location in self.patch_locations],
        }


@dataclass(frozen=True)
class _Replacement:
    target_file: str
    old: str
    new: str
    function: str | None
    line: int | None
    reason: str
    allow_multiple: bool = False


class CopyCastCleanupPatchActor:
    """Build explicit git patches from reviewed copy/cast cleanup requests.

    This actor is intentionally declarative.  It does not scan arbitrary model
    code for every ``.to()``, ``copy_()``, or ``contiguous()`` call; callers must
    provide the exact file and text replacement they want to test.
    """

    actor_id = "copy_cast_cleanup.literal_replace.v1"

    def generate(
        self,
        *,
        repo_dir: Path,
        workspace: Path,
        metadata: dict[str, Any],
    ) -> GeneratedCopyCastCleanupPatch:
        repo_dir = repo_dir.resolve()
        workspace = workspace.resolve()
        replacements = self._replacements(metadata)
        if not replacements:
            raise CopyCastCleanupPatchActorError("copy/cast cleanup actor requires at least one replacement")

        original_by_file: dict[Path, str] = {}
        updated_by_file: dict[Path, str] = {}
        locations: list[dict[str, Any]] = []
        for replacement in replacements:
            target = self._target_path(repo_dir, replacement.target_file)
            original = original_by_file.get(target)
            if original is None:
                if not target.is_file():
                    raise CopyCastCleanupPatchActorError(f"patch target does not exist: {target.relative_to(repo_dir)}")
                original = target.read_text(encoding="utf-8")
                original_by_file[target] = original
                updated_by_file[target] = original

            current = updated_by_file[target]
            count = current.count(replacement.old)
            if count == 0:
                raise CopyCastCleanupPatchActorError(
                    f"replacement text not found in {target.relative_to(repo_dir)}"
                )
            if count > 1 and not replacement.allow_multiple:
                raise CopyCastCleanupPatchActorError(
                    f"replacement text is ambiguous in {target.relative_to(repo_dir)}: {count} matches"
                )
            if replacement.old == replacement.new:
                raise CopyCastCleanupPatchActorError("replacement old/new text are identical")

            index = current.find(replacement.old)
            updated_by_file[target] = current.replace(
                replacement.old,
                replacement.new,
                -1 if replacement.allow_multiple else 1,
            )
            locations.append(
                self._location(
                    target,
                    repo_dir,
                    replacement,
                    line=replacement.line or current[:index].count("\n") + 1,
                )
            )

        patch_text = self._patch_text(repo_dir, original_by_file, updated_by_file)
        if not patch_text.strip():
            raise CopyCastCleanupPatchActorError("generated patch is empty")

        workspace.mkdir(parents=True, exist_ok=True)
        patch_file = workspace / "memory.copy_cast_cleanup.generated.patch"
        patch_file.write_text(patch_text, encoding="utf-8")
        return GeneratedCopyCastCleanupPatch(
            patch_file=patch_file,
            target_files=tuple(updated_by_file),
            patch_locations=tuple(locations),
            actor_id=self.actor_id,
            description="generated from reviewed literal copy/cast cleanup replacements",
        )

    def _replacements(self, metadata: dict[str, Any]) -> tuple[_Replacement, ...]:
        raw_replacements = metadata.get("replacements")
        if raw_replacements is None:
            raw_replacements = (metadata,)
        if isinstance(raw_replacements, dict):
            raw_replacements = (raw_replacements,)
        if not isinstance(raw_replacements, (list, tuple)):
            raise CopyCastCleanupPatchActorError("replacements must be a list of replacement objects")

        default_target = metadata.get("target_file") or metadata.get("file") or metadata.get("path")
        replacements: list[_Replacement] = []
        for item in raw_replacements:
            if not isinstance(item, dict):
                raise CopyCastCleanupPatchActorError("each replacement must be an object")
            target_file = item.get("target_file") or item.get("file") or item.get("path") or default_target
            old = item.get("old")
            new = item.get("new")
            if not target_file:
                raise CopyCastCleanupPatchActorError("replacement requires target_file")
            if not isinstance(old, str) or not isinstance(new, str):
                raise CopyCastCleanupPatchActorError("replacement requires string old and new values")
            replacements.append(
                _Replacement(
                    target_file=str(target_file),
                    old=old,
                    new=new,
                    function=str(item["function"]) if item.get("function") else None,
                    line=int(item["line"]) if item.get("line") else None,
                    reason=str(item.get("reason") or item.get("hint") or "remove redundant copy/cast/layout conversion"),
                    allow_multiple=bool(item.get("allow_multiple", metadata.get("allow_multiple", False))),
                )
            )
        return tuple(replacements)

    def _target_path(self, repo_dir: Path, target_file: str) -> Path:
        raw = Path(target_file)
        target = raw.resolve() if raw.is_absolute() else (repo_dir / raw).resolve()
        if not target.is_relative_to(repo_dir):
            raise CopyCastCleanupPatchActorError(f"patch target escapes repo_dir: {target_file}")
        return target

    def _location(
        self,
        target: Path,
        repo_dir: Path,
        replacement: _Replacement,
        *,
        line: int,
    ) -> dict[str, Any]:
        location: dict[str, Any] = {
            "file": str(target.relative_to(repo_dir)),
            "line": line,
            "reason": replacement.reason,
        }
        if replacement.function:
            location["function"] = replacement.function
        return location

    def _patch_text(
        self,
        repo_dir: Path,
        original_by_file: dict[Path, str],
        updated_by_file: dict[Path, str],
    ) -> str:
        chunks: list[str] = []
        for target in sorted(updated_by_file, key=lambda path: str(path.relative_to(repo_dir))):
            original = original_by_file[target]
            updated = updated_by_file[target]
            if original == updated:
                continue
            rel = target.relative_to(repo_dir)
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
            chunks.append(f"diff --git a/{rel} b/{rel}\n" + "".join(diff))
            if not chunks[-1].endswith("\n"):
                chunks[-1] += "\n"
        return "".join(chunks)
