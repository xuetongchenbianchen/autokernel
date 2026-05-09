"""Concrete action handlers for strategy execution."""

from __future__ import annotations

from model_level_pipeline.strategies.handlers.attention import AttentionMaskCacheHandler
from model_level_pipeline.strategies.handlers.memory import CopyCastCleanupHandler


def default_action_handlers():
    handlers = [
        AttentionMaskCacheHandler(),
        CopyCastCleanupHandler(),
    ]
    return {handler.action_id: handler for handler in handlers}


__all__ = ["AttentionMaskCacheHandler", "CopyCastCleanupHandler", "default_action_handlers"]
