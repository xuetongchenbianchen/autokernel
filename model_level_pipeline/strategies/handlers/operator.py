"""Operator-fusion concrete action handlers."""

from __future__ import annotations

from model_level_pipeline.strategies.handlers.patch_based import PatchBasedActionHandler


class FusedRmsNormHandler(PatchBasedActionHandler):
    """Patch-based handler for reviewed RMSNorm fusion experiments."""

    action_id = "operator.fused_rmsnorm"
    action_label = "fused RMSNorm"
    planned_description = (
        "Apply a pre-generated, reviewed patch that replaces a supported "
        "RMSNorm decomposition with a torch_npu fused RMSNorm path and fallback."
    )
    applied_description = "Applied explicit fused RMSNorm patch."


class FusedSwiGLUHandler(PatchBasedActionHandler):
    """Patch-based handler for reviewed SwiGLU fusion experiments."""

    action_id = "operator.fused_swiglu"
    action_label = "fused SwiGLU"
    planned_description = (
        "Apply a pre-generated, reviewed patch that replaces a supported "
        "SwiGLU decomposition with a torch_npu fused SwiGLU path and fallback."
    )
    applied_description = "Applied explicit fused SwiGLU patch."
