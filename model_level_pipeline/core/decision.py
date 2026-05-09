"""Decision rules and greedy search policy for model-level optimization."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from model_level_pipeline.core.schema import (
    AnalysisReport,
    BeamState,
    Bottleneck,
    Candidate,
    CombinationPlan,
    Objective,
    Plan,
    ProfileReport,
    Result,
    Variant,
    Verdict,
)
from model_level_pipeline.core.schema import OptimizationCandidate, PipelinePlan
from model_level_pipeline.core.state import OptimizationState


@dataclass(frozen=True)
class DecisionConfig:
    risk_weight: float = 0.30
    cost_weight: float = 0.20
    unlock_weight: float = 0.10
    confidence_weight: float = 0.15
    min_expected_gain: float = 0.003
    variant_top_k: int = 2
    beam_width: int = 2
    enable_beam_search: bool = False
    max_combination_size: int = 2


class DecisionEngine:
    """Greedy closed-loop decision engine.

    The default path chooses one candidate per round.  When enabled, restricted
    per-family variant ranking and a small beam create multi-candidate plans
    while preserving the same apply/verify/measure/judge lifecycle.
    """

    def __init__(self, objective: Objective, config: DecisionConfig | None = None):
        self.objective = objective
        self.config = config or DecisionConfig()

    def propose_next(self, state: OptimizationState, profile: ProfileReport, registry: list[Candidate]) -> Plan | None:
        variants = self.rank_variants(state, profile, registry)
        return self._plan_from_variants(variants, state, profile=profile)

    def propose_next_from_analysis(
        self,
        state: OptimizationState,
        analysis: AnalysisReport,
        registry: list[Candidate],
    ) -> Plan | None:
        """Choose the next candidate from structured analyzer output."""

        variants = self.rank_variants_from_analysis(state, analysis, registry)
        return self._plan_from_variants(variants, state, analysis=analysis)

    def rank_variants(
        self,
        state: OptimizationState,
        profile: ProfileReport,
        registry: list[Candidate],
    ) -> tuple[Variant, ...]:
        """Return top-k variants per optimization family from profile evidence."""

        candidates = self._select_relevant_candidates(profile, registry)
        scored_by_family: dict[str, list[Variant]] = {}
        for candidate in candidates:
            if not self._candidate_searchable(candidate, state):
                continue
            score, expected_gain = self.score_candidate(candidate, profile)
            if expected_gain < self.config.min_expected_gain:
                continue
            family = self._family_for_candidate(candidate)
            scored_by_family.setdefault(family, []).append(
                Variant(
                    id=self._variant_id(candidate, family),
                    family=family,
                    candidate=candidate,
                    score=score,
                    expected_gain=expected_gain,
                    reason=self._build_reason(candidate, profile, score, expected_gain),
                )
            )
        return self._bounded_family_variants(scored_by_family)

    def rank_variants_from_analysis(
        self,
        state: OptimizationState,
        analysis: AnalysisReport,
        registry: list[Candidate],
    ) -> tuple[Variant, ...]:
        """Return top-k variants per optimization family from AnalysisReport."""

        candidates = self._select_analysis_candidates(analysis, registry)
        scored_by_family: dict[str, list[Variant]] = {}
        for candidate in candidates:
            if not self._candidate_searchable(candidate, state):
                continue
            bottleneck = self._best_bottleneck_for_candidate(candidate, analysis)
            score, expected_gain = self.score_candidate_from_analysis(candidate, analysis, bottleneck)
            if expected_gain < self.config.min_expected_gain:
                continue
            family = self._family_for_candidate(candidate)
            scored_by_family.setdefault(family, []).append(
                Variant(
                    id=self._variant_id(candidate, family),
                    family=family,
                    candidate=candidate,
                    score=score,
                    expected_gain=expected_gain,
                    reason=self._build_analysis_reason(candidate, analysis, score, expected_gain, bottleneck),
                )
            )
        return self._bounded_family_variants(scored_by_family)

    def build_beam(
        self,
        variants: tuple[Variant, ...] | list[Variant],
        state: OptimizationState,
        *,
        initial_states: tuple[BeamState, ...] | list[BeamState] = (),
    ) -> tuple[CombinationPlan, ...]:
        """Build a restricted combination beam without full Cartesian search."""

        width = self._beam_width()
        max_size = self._max_combination_size()
        if width <= 0 or max_size <= 0:
            return ()

        source_variants = tuple(variants)
        if not source_variants:
            return ()

        beams = tuple(initial_states) or (BeamState(id="beam_root"),)
        selected_by_key: dict[tuple[str, ...], CombinationPlan] = {}
        rejected: list[dict[str, str]] = []
        seen: set[tuple[str, ...]] = set()
        truncated = False

        for _depth in range(max_size):
            expansions: list[tuple[float, CombinationPlan]] = []
            for beam in beams:
                for variant in source_variants:
                    if variant.candidate.id in beam.candidate_ids:
                        continue
                    if variant.family in beam.families:
                        rejected.append(self._rejected_variant(variant, beam, "same_family"))
                        continue
                    candidate_ids = (*beam.candidate_ids, variant.candidate.id)
                    candidate_key = tuple(sorted(candidate_ids))
                    if candidate_key in seen:
                        continue
                    seen.add(candidate_key)
                    if len(candidate_ids) > max_size:
                        rejected.append(self._rejected_variant(variant, beam, "max_combination_size"))
                        continue
                    if not self._variant_can_extend(variant, beam, state):
                        rejected.append(self._rejected_variant(variant, beam, "dependency_or_conflict"))
                        continue

                    next_variants = (*beam.variants, variant)
                    next_score = beam.score + variant.score
                    next_gain = self._combined_expected_gain(beam.expected_gain, variant.expected_gain)
                    next_beam = BeamState(
                        id=f"beam_{uuid.uuid4().hex[:8]}",
                        variants=next_variants,
                        score=next_score,
                        expected_gain=next_gain,
                        parent_id=None if beam.id == "beam_root" else beam.id,
                    )
                    plan = CombinationPlan(
                        id=f"combo_{uuid.uuid4().hex[:8]}",
                        beam_state=next_beam,
                        reason=self._build_combination_reason(next_beam),
                        rejected=tuple(rejected),
                    )
                    expansions.append((next_score, plan))

            if not expansions:
                break
            expansions.sort(key=lambda item: item[0], reverse=True)
            if len(expansions) > width:
                truncated = True
            next_plans = [plan for _score, plan in expansions[:width]]
            for plan in next_plans:
                selected_by_key[tuple(sorted(plan.beam_state.candidate_ids))] = plan
            beams = tuple(plan.beam_state for plan in next_plans)

        selected = sorted(selected_by_key.values(), key=lambda plan: plan.beam_state.score, reverse=True)[:width]
        return tuple(
            CombinationPlan(
                id=plan.id,
                beam_state=plan.beam_state,
                rank=index,
                reason=plan.reason,
                truncated=truncated,
                rejected=plan.rejected,
            )
            for index, plan in enumerate(selected)
        )

    def judge_result(self, result: Result) -> tuple[Verdict, str]:
        if not result.correctness_pass:
            return Verdict.REVERT, "correctness failed"

        for metric_name, max_value in self.objective.max_constraints.items():
            metric = result.after_metrics.get(metric_name)
            if metric is not None and metric.value > max_value:
                return Verdict.REVERT, f"constraint violated: {metric_name}={metric.value} > {max_value}"

        for metric_name, min_value in self.objective.min_constraints.items():
            metric = result.correctness_metrics.get(metric_name) or result.after_metrics.get(metric_name)
            if metric is not None and metric.value < min_value:
                return Verdict.REVERT, f"constraint violated: {metric_name}={metric.value} < {min_value}"

        primary = self.objective.primary_metric
        improvement = result.primary_improvement(primary)
        before = result.before_metrics.get(primary)
        after = result.after_metrics.get(primary)
        noise_margin = 0.0
        if before is not None:
            noise_margin += before.noise
        if after is not None:
            noise_margin += after.noise
        required_gain = max(self.objective.min_gain, noise_margin * 2)

        if improvement >= required_gain:
            return Verdict.KEEP, f"{primary} improved by {improvement:.4f}, required {required_gain:.4f}"
        if improvement < -required_gain:
            return Verdict.REVERT, f"{primary} regressed by {improvement:.4f}"
        return Verdict.MOVE_ON, f"{primary} improvement {improvement:.4f} below threshold {required_gain:.4f}"

    def _plan_from_variants(
        self,
        variants: tuple[Variant, ...],
        state: OptimizationState,
        *,
        profile: ProfileReport | None = None,
        analysis: AnalysisReport | None = None,
    ) -> Plan | None:
        if not variants:
            return None
        if self.config.enable_beam_search:
            combinations = self.build_beam(variants, state)
            if combinations:
                return self._plan_from_combination(combinations[0])

        applicable_variants = tuple(variant for variant in variants if state.can_apply(variant.candidate))
        if not applicable_variants:
            return None
        best = max(applicable_variants, key=lambda item: item.score)
        if best.expected_gain < self.config.min_expected_gain:
            return None
        candidate = best.candidate
        reason = best.reason
        if not reason and analysis is not None:
            bottleneck = self._best_bottleneck_for_candidate(candidate, analysis)
            reason = self._build_analysis_reason(candidate, analysis, best.score, best.expected_gain, bottleneck)
        elif not reason and profile is not None:
            reason = self._build_reason(candidate, profile, best.score, best.expected_gain)
        return Plan(
            id=f"plan_{uuid.uuid4().hex[:8]}",
            candidates=(candidate,),
            reason=reason,
            expected_gain=best.expected_gain,
            expected_risk=candidate.risk,
            expected_cost=candidate.cost,
            variants=(best,),
            experiment_kind="variant",
        )

    def _plan_from_combination(self, combination: CombinationPlan) -> Plan | None:
        candidates = combination.candidates
        if not candidates:
            return None
        return Plan(
            id=f"plan_{uuid.uuid4().hex[:8]}",
            candidates=candidates,
            reason=combination.reason,
            expected_gain=combination.beam_state.expected_gain,
            expected_risk=sum(candidate.risk for candidate in candidates) / len(candidates),
            expected_cost=sum(candidate.cost for candidate in candidates),
            variants=combination.variants,
            beam_state=combination.beam_state,
            combination=combination,
            experiment_kind="combination" if len(candidates) > 1 else "variant",
        )

    def _select_relevant_candidates(self, profile: ProfileReport, registry: list[Candidate]) -> list[Candidate]:
        hot_targets = {hotspot.target for hotspot in profile.hotspots if hotspot.ratio >= 0.03}
        selected: list[Candidate] = []
        for candidate in registry:
            if candidate.target in hot_targets:
                selected.append(candidate)
            elif candidate.category in {"memory", "dtype", "layout"} and candidate.risk <= 0.2:
                selected.append(candidate)
        return selected

    def _select_analysis_candidates(self, analysis: AnalysisReport, registry: list[Candidate]) -> list[Candidate]:
        hot_targets = {hotspot.target for hotspot in analysis.hotspots if hotspot.ratio >= 0.03}
        candidate_tags = {tag for bottleneck in analysis.bottlenecks for tag in bottleneck.candidate_tags}
        selected: list[Candidate] = []
        for candidate in registry:
            if self._candidate_matches_tags(candidate, candidate_tags):
                selected.append(candidate)
            elif candidate.target in hot_targets:
                selected.append(candidate)
            elif candidate.category in {"memory", "dtype", "layout"} and candidate.risk <= 0.2:
                selected.append(candidate)
        return selected

    def _bounded_family_variants(self, scored_by_family: dict[str, list[Variant]]) -> tuple[Variant, ...]:
        top_k = self._variant_top_k()
        bounded: list[Variant] = []
        for family in sorted(scored_by_family):
            variants = scored_by_family[family]
            variants.sort(key=lambda item: item.score, reverse=True)
            for rank, variant in enumerate(variants[:top_k]):
                bounded.append(
                    Variant(
                        id=variant.id,
                        family=variant.family,
                        candidate=variant.candidate,
                        score=variant.score,
                        expected_gain=variant.expected_gain,
                        rank=rank,
                        reason=variant.reason,
                    )
                )
        bounded.sort(key=lambda item: item.score, reverse=True)
        return tuple(bounded)

    def _variant_top_k(self) -> int:
        return max(1, min(int(self.config.variant_top_k), 3))

    def _beam_width(self) -> int:
        return max(1, min(int(self.config.beam_width), 2))

    def _max_combination_size(self) -> int:
        return max(1, min(int(self.config.max_combination_size), 3))

    def _family_for_candidate(self, candidate: Candidate) -> str:
        return candidate.strategy_target or candidate.target or candidate.category

    def _variant_id(self, candidate: Candidate, family: str) -> str:
        return f"{family}:{candidate.id}"

    def _variant_can_extend(self, variant: Variant, beam: BeamState, state: OptimizationState) -> bool:
        candidate = variant.candidate
        selected = set(beam.candidate_ids)
        applied = set(state.applied_candidates)
        blocked = set(state.reverted_candidates) | set(state.moved_on_candidates)
        if candidate.id in blocked:
            return False
        if any(conflict in selected or conflict in applied for conflict in candidate.conflicts):
            return False
        for existing in beam.variants:
            if existing.candidate.id in candidate.conflicts or candidate.id in existing.candidate.conflicts:
                return False
        available = applied | selected
        if any(dep not in available for dep in candidate.dependencies):
            return False
        if any(prereq not in state.facts for prereq in candidate.prerequisites):
            return False
        return True

    def _candidate_searchable(self, candidate: Candidate, state: OptimizationState) -> bool:
        if candidate.id in state.applied_candidates:
            return False
        if candidate.id in state.reverted_candidates:
            return False
        if candidate.id in state.moved_on_candidates:
            return False
        if any(conflict in state.applied_candidates for conflict in candidate.conflicts):
            return False
        if any(prereq not in state.facts for prereq in candidate.prerequisites):
            return False
        return True

    def _rejected_variant(self, variant: Variant, beam: BeamState, reason: str) -> dict[str, str]:
        return {
            "variant_id": variant.id,
            "candidate_id": variant.candidate.id,
            "beam_id": beam.id,
            "reason": reason,
        }

    def _combined_expected_gain(self, before_gain: float, variant_gain: float) -> float:
        return 1.0 - ((1.0 - before_gain) * (1.0 - variant_gain))

    def _build_combination_reason(self, beam: BeamState) -> str:
        pieces = [
            f"{variant.candidate.id}(family={variant.family}, expected_gain={variant.expected_gain:.3f}, score={variant.score:.3f})"
            for variant in beam.variants
        ]
        return (
            f"choose combination {beam.id}: variants="
            f"{'; '.join(pieces)}, expected_gain={beam.expected_gain:.3f}, score={beam.score:.3f}"
        )

    def _candidate_matches_tags(self, candidate: Candidate, tags: set[str]) -> bool:
        if not tags:
            return False
        candidate_values = {
            candidate.id,
            candidate.name.lower().replace(" ", "_"),
            candidate.category,
            candidate.target,
            candidate.action_id,
            *candidate.tags,
        }
        return any(self._tag_matches_candidate(tag, candidate_values) for tag in tags)

    def _tag_matches_candidate(self, tag: str, candidate_values: set[str]) -> bool:
        normalized = tag.lower()
        if normalized in candidate_values:
            return True
        aliases = {
            "fused_attention": {"attention", "attention_layout"},
            "decode_path": {"attention", "kv_cache"},
            "attention_layout": {"attention", "attention_layout"},
            "copy_cast_cleanup": {"copy_cast", "memory"},
            "dtype_policy": {"copy_cast", "dtype_quantization", "quantization"},
            "layout_cleanup": {"layout_transform", "layout", "memory"},
            "paged_cache": {"kv_cache", "kv_cache_layout"},
            "cache_layout": {"kv_cache", "kv_cache_layout"},
            "kv_cache_quant": {"kv_cache", "dtype_quantization", "quantization"},
            "allreduce_overlap": {"communication", "communication_overlap"},
            "allgather_overlap": {"communication", "communication_overlap"},
            "hccl_tuning": {"communication", "communication_overlap"},
            "tensor_parallel": {"tensor_parallel", "parallel", "matmul"},
            "fused_swiglu": {"swiglu", "swiglu_fusion"},
            "module_rewrite_mlp": {"swiglu", "graph"},
            "fused_rmsnorm": {"rmsnorm", "rmsnorm_fusion"},
            "fused_add_rmsnorm": {"rmsnorm", "rmsnorm_fusion"},
            "fused_rope": {"rotary", "rotary_fusion"},
            "rotary_cache": {"rotary", "rotary_fusion"},
            "custom_kernel": {"op_level_kernel", "matmul", "operator"},
            "op_replacement": {"op_level_kernel", "operator"},
            "graph_fusion": {"graph", "graph_rewrite", "swiglu", "attention"},
            "torch_compile": {"graph", "graph_rewrite"},
            "weight_quant": {"dtype_quantization", "quantization"},
            "batching": {"serving", "serving_latency"},
            "scheduler": {"serving", "serving_latency"},
            "ttft_tpot_policy": {"serving", "serving_latency"},
        }
        return bool(aliases.get(normalized, set()) & candidate_values)

    def _best_bottleneck_for_candidate(self, candidate: Candidate, analysis: AnalysisReport) -> Bottleneck | None:
        matches = [
            bottleneck
            for bottleneck in analysis.bottlenecks
            if self._candidate_matches_tags(candidate, set(bottleneck.candidate_tags))
            or candidate.target == self._target_from_bottleneck_type(bottleneck.type)
        ]
        return max(matches, key=lambda item: item.score, default=None)

    def _target_from_bottleneck_type(self, bottleneck_type: str) -> str:
        mapping = {
            "attention_decode": "attention",
            "attention_prefill": "attention",
            "attention": "attention",
            "copy_cast": "copy_cast",
            "layout_transform": "layout_transform",
            "kv_cache_memory": "kv_cache",
            "communication": "communication",
            "mlp_swiglu": "swiglu",
            "rmsnorm": "rmsnorm",
            "rope": "rotary",
            "op_level_kernel": "matmul",
            "dtype_quantization": "dtype_quantization",
            "serving_latency": "serving",
        }
        return mapping.get(bottleneck_type, bottleneck_type)

    def score_candidate(self, candidate: Candidate, profile: ProfileReport) -> tuple[float, float]:
        hotspot_ratio = profile.hotspot_ratio(candidate.target, candidate.phase)
        if hotspot_ratio == 0.0:
            hotspot_ratio = profile.hotspot_ratio(candidate.target)
        local_speedup = max(candidate.expected_local_speedup, 1.0)
        local_gain = 1.0 - 1.0 / local_speedup
        expected_global_gain = hotspot_ratio * local_gain
        unlock_bonus = len(candidate.unlocks) * self.config.unlock_weight
        score = (
            expected_global_gain
            + unlock_bonus
            - self.config.risk_weight * candidate.risk
            - self.config.cost_weight * candidate.cost
        )
        return score, expected_global_gain

    def score_candidate_from_analysis(
        self,
        candidate: Candidate,
        analysis: AnalysisReport,
        bottleneck: Bottleneck | None = None,
    ) -> tuple[float, float]:
        hotspot_ratio = analysis.to_profile_report().hotspot_ratio(candidate.target, candidate.phase)
        if hotspot_ratio == 0.0:
            hotspot_ratio = analysis.to_profile_report().hotspot_ratio(candidate.target)
        if hotspot_ratio == 0.0 and bottleneck is not None:
            hotspot_ratio = bottleneck.severity

        local_speedup = max(candidate.expected_local_speedup, 1.0)
        local_gain = 1.0 - 1.0 / local_speedup
        expected_global_gain = hotspot_ratio * local_gain
        confidence_bonus = (bottleneck.confidence if bottleneck is not None else 0.5) * self.config.confidence_weight
        unlock_bonus = len(candidate.unlocks) * self.config.unlock_weight
        fact_bonus = self._fact_bonus(candidate, analysis)
        score = (
            expected_global_gain
            + confidence_bonus
            + unlock_bonus
            + fact_bonus
            - self.config.risk_weight * candidate.risk
            - self.config.cost_weight * candidate.cost
        )
        return score, expected_global_gain

    def _fact_bonus(self, candidate: Candidate, analysis: AnalysisReport) -> float:
        bonus = 0.0
        if candidate.category in {"communication", "parallel"} and (
            analysis.scenario.tp_size > 1 or "parallel:communication_seen" in analysis.facts
        ):
            bonus += 0.03
        if candidate.category == "kv_cache" and (analysis.scenario.output_len > 1 or "decode:kv_cache_seen" in analysis.facts):
            bonus += 0.03
        if candidate.category in {"memory", "dtype"} and "memory:copy_cast_seen" in analysis.facts:
            bonus += 0.02
        if candidate.category == "attention" and (
            "phase:decode_seen" in analysis.facts or "phase:prefill_seen" in analysis.facts
        ):
            bonus += 0.02
        return bonus

    def _build_reason(self, candidate: Candidate, profile: ProfileReport, score: float, gain: float) -> str:
        hotspot = profile.hotspot_ratio(candidate.target, candidate.phase) or profile.hotspot_ratio(candidate.target)
        return (
            f"choose {candidate.id}: target={candidate.target}, "
            f"hotspot_ratio={hotspot:.3f}, expected_gain={gain:.3f}, score={score:.3f}"
        )

    def _build_analysis_reason(
        self,
        candidate: Candidate,
        analysis: AnalysisReport,
        score: float,
        gain: float,
        bottleneck: Bottleneck | None,
    ) -> str:
        if bottleneck is None:
            return (
                f"choose {candidate.id}: target={candidate.target}, "
                f"expected_gain={gain:.3f}, score={score:.3f}, source=analysis"
            )
        tags = ",".join(bottleneck.candidate_tags)
        evidence = "; ".join(bottleneck.evidence[:3])
        return (
            f"choose {candidate.id}: bottleneck={bottleneck.type}, "
            f"severity={bottleneck.severity:.3f}, confidence={bottleneck.confidence:.2f}, "
            f"candidate_tags={tags}, expected_gain={gain:.3f}, score={score:.3f}, "
            f"evidence={evidence}"
        )


def choose_next_candidate(plan: PipelinePlan, *, completed_targets: set[str] | None = None) -> OptimizationCandidate | None:
    completed = completed_targets or set()
    for candidate in sorted(plan.candidates, key=lambda item: (item.priority, -item.duration_ms)):
        if candidate.target not in completed:
            return candidate
    return None


def should_drilldown(candidate: OptimizationCandidate) -> bool:
    return candidate.op_level_drilldown
