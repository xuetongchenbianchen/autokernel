"""Concrete action handlers for strategy execution."""

from __future__ import annotations

from model_level_pipeline.strategies.handlers.attention import AttentionMaskCacheHandler
from model_level_pipeline.strategies.handlers.memory import CopyCastCleanupHandler
from model_level_pipeline.strategies.handlers.operator import FusedRmsNormHandler, FusedSwiGLUHandler


def default_action_handlers():
    handlers = [
        AttentionMaskCacheHandler(),
        CopyCastCleanupHandler(),
        FusedRmsNormHandler(),
        FusedSwiGLUHandler(),
    ]
    return {handler.action_id: handler for handler in handlers}


__all__ = [
    "AttentionMaskCacheHandler",
    "CopyCastCleanupHandler",
    "FusedRmsNormHandler",
    "FusedSwiGLUHandler",
    "default_action_handlers",
]
