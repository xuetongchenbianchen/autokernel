"""Repository-wide Python startup hygiene for Ascend/NPU runs.

This module is imported automatically by Python when the repository root is on
``sys.path``. Keep it lightweight: it only prevents unsafe implicit torch_npu
autoloading and makes sure stdlib ``profile`` is loaded when dependencies
import ``profile``.
"""

from __future__ import annotations

import importlib.util
import os
import pkgutil
import sys
import sysconfig
from pathlib import Path


os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


def _ensure_stdlib_profile_module() -> None:
    current = sys.modules.get("profile")
    current_file = Path(getattr(current, "__file__", "")).resolve() if current is not None and getattr(current, "__file__", None) else None
    stdlib_profile = Path(sysconfig.get_path("stdlib") or "") / "profile.py"
    if current_file == stdlib_profile and hasattr(current, "run"):
        return
    if not stdlib_profile.exists():
        return
    spec = importlib.util.spec_from_file_location("profile", stdlib_profile)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["profile"] = module
    spec.loader.exec_module(module)


_ensure_stdlib_profile_module()


def _load_autokernel_runtime_patches() -> None:
    """Import optional runtime patches installed by model-level experiments."""

    try:
        import autokernel_runtime_patches
    except Exception:
        return
    for module_info in pkgutil.iter_modules(autokernel_runtime_patches.__path__):
        if module_info.name.startswith("_"):
            continue
        try:
            __import__(f"autokernel_runtime_patches.{module_info.name}")
        except Exception:
            continue


_load_autokernel_runtime_patches()
