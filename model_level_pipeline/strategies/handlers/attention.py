"""Attention-related concrete action handlers."""

from __future__ import annotations

from model_level_pipeline.strategies.handlers.patch_based import PatchBasedActionHandler


class AttentionMaskCacheHandler(PatchBasedActionHandler):
    """Patch-based handler for conservative attention mask caching experiments."""

    action_id = "attention.mask_cache"
    action_label = "attention mask cache"
    planned_description = (
        "Apply a pre-generated, reviewed patch that caches reusable attention "
        "mask construction or conversion work."
    )
    applied_description = "Applied explicit attention mask cache patch."
