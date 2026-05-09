"""Reusable patch apply/revert support for patch-based action handlers."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class PatchApplyError(RuntimeError):
    pass


class PatchRevertError(RuntimeError):
    pass


@dataclass(frozen=True)
class PatchApplyResult:
    repo_dir: Path
    workspace: Path
    patch_file: Path
    applied_patch: Path
    backup_dir: Path
    modified_files: tuple[Path, ...]
    patch_sha256: str
    apply_cwd: Path
    apply_command: tuple[str, ...]
    check_command: tuple[str, ...]

    @property
    def relative_modified_files(self) -> tuple[str, ...]:
        return tuple(str(path.relative_to(self.repo_dir)) for path in self.modified_files)

    def artifacts(self) -> dict[str, str]:
        return {
            "patch_file": str(self.applied_patch),
            "source_patch": str(self.patch_file),
            "patch_sha256": self.patch_sha256,
            "backup_dir": str(self.backup_dir),
            "modified_files": "\n".join(self.relative_modified_files),
            "repo_dir": str(self.repo_dir),
            "apply_cwd": str(self.apply_cwd),
            "apply_command": " ".join(self.apply_command),
            "check_command": " ".join(self.check_command),
        }


class PatchApplier:
    """Apply reviewed git patches with backup and deterministic revert support."""

    def apply(
        self,
        *,
        repo_dir: Path,
        patch_file: Path,
        workspace: Path,
    ) -> PatchApplyResult:
        repo_dir = repo_dir.resolve()
        patch_file = patch_file.resolve()
        workspace = workspace.resolve()
        if not patch_file.exists():
            raise PatchApplyError(f"Patch file does not exist: {patch_file}")

        modified_files = tuple(self.patch_targets(patch_file, repo_dir))
        workspace.mkdir(parents=True, exist_ok=True)
        applied_patch = workspace / "applied.patch"
        shutil.copy2(patch_file, applied_patch)
        patch_sha256 = self.sha256(applied_patch)

        apply_cwd, apply_command = self.git_apply_invocation(repo_dir, applied_patch)
        check_command = self._check_command(apply_command)
        check = subprocess.run(
            check_command,
            cwd=apply_cwd,
            capture_output=True,
            text=True,
        )
        if check.returncode != 0:
            raise PatchApplyError(self._format_subprocess_error("git apply --check failed", check))

        backup_dir = workspace / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for target in modified_files:
            rel = target.relative_to(repo_dir)
            backup = backup_dir / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                raise PatchApplyError(f"Patch target does not exist and create/delete patches are not supported yet: {rel}")
            shutil.copy2(target, backup)

        applied = subprocess.run(
            apply_command,
            cwd=apply_cwd,
            capture_output=True,
            text=True,
        )
        if applied.returncode != 0:
            self.revert_artifacts(repo_dir=repo_dir, backup_dir=backup_dir, modified_files=self._relative_paths(modified_files, repo_dir))
            raise PatchApplyError(self._format_subprocess_error("git apply failed", applied))

        return PatchApplyResult(
            repo_dir=repo_dir,
            workspace=workspace,
            patch_file=patch_file,
            applied_patch=applied_patch,
            backup_dir=backup_dir,
            modified_files=modified_files,
            patch_sha256=patch_sha256,
            apply_cwd=apply_cwd,
            apply_command=tuple(apply_command),
            check_command=tuple(check_command),
        )

    def revert(self, result: PatchApplyResult) -> None:
        self.revert_artifacts(
            repo_dir=result.repo_dir,
            backup_dir=result.backup_dir,
            modified_files=result.relative_modified_files,
        )

    def revert_artifacts(
        self,
        *,
        repo_dir: Path,
        backup_dir: Path,
        modified_files: tuple[str, ...] | list[str],
    ) -> None:
        repo_dir = repo_dir.resolve()
        backup_dir = backup_dir.resolve()
        errors: list[str] = []
        for rel_text in modified_files:
            rel = Path(rel_text)
            backup = backup_dir / rel
            target = repo_dir / rel
            if not backup.exists():
                errors.append(f"missing backup for {rel}")
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, target)
            except OSError as exc:
                errors.append(f"{rel}: {exc}")
        if errors:
            raise PatchRevertError("; ".join(errors))

    def patch_targets(self, patch_file: Path, repo_dir: Path) -> list[Path]:
        patch_file = patch_file.resolve()
        repo_dir = repo_dir.resolve()
        targets: list[Path] = []
        for line in patch_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("+++ "):
                continue
            raw = line[4:].strip().split("\t", 1)[0]
            if raw == "/dev/null":
                raise PatchApplyError("Create/delete patches are not supported yet")
            if raw.startswith("b/"):
                raw = raw[2:]
            target = (repo_dir / raw).resolve()
            if not target.is_relative_to(repo_dir):
                raise PatchApplyError(f"Patch target escapes repo_dir: {raw}")
            if target not in targets:
                targets.append(target)
        if not targets:
            raise PatchApplyError(f"No file targets found in patch: {patch_file}")
        return targets

    def git_apply_invocation(self, repo_dir: Path, patch_file: Path) -> tuple[Path, list[str]]:
        command = ["git", "apply", "--whitespace=nowarn", str(patch_file)]
        probe = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            return repo_dir, command

        git_root = Path(probe.stdout.strip()).resolve()
        try:
            rel_dir = repo_dir.relative_to(git_root)
        except ValueError:
            return repo_dir, command

        if rel_dir == Path("."):
            return git_root, command
        return git_root, ["git", "apply", f"--directory={rel_dir}", "--whitespace=nowarn", str(patch_file)]

    def sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _check_command(self, apply_command: list[str]) -> list[str]:
        return [*apply_command[:2], "--check", *apply_command[2:]]

    def _relative_paths(self, paths: tuple[Path, ...], repo_dir: Path) -> tuple[str, ...]:
        return tuple(str(path.relative_to(repo_dir)) for path in paths)

    def _format_subprocess_error(self, message: str, result: subprocess.CompletedProcess[str]) -> str:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or f"exit code {result.returncode}"
        return f"{message}: {detail}"
