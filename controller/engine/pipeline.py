"""DecisionPipeline orchestrating Filters -> Scorers -> TargetSelector."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

from engine.filters.base import BaseFilter
from engine.models import (
    ClusterState,
    Node,
    NodeEvaluation,
    PlacementError,
    PlacementResult,
    Workload,
)
from engine.scorers.base import BaseScorer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeightedScorer:
    """Binds a BaseScorer strategy plugin with its composite pipeline weight."""

    scorer: BaseScorer
    weight: float = 1.0


class TargetSelector:
    """Selects optimal node n* = argmax_{n in N_f} F(n, p) with optional hysteresis."""

    def __init__(self, reschedule_improvement_factor: float = 1.0) -> None:
        self._improvement_factor = reschedule_improvement_factor

    def select(
        self,
        evaluations: list[NodeEvaluation],
        workload: Workload,
    ) -> tuple[NodeEvaluation, bool, str]:
        """Select the winning node evaluation from non-empty sorted `evaluations`.

        Returns:
            Tuple of `(chosen_evaluation, rescheduled_flag, reason)`.
        """
        sorted_evals = sorted(evaluations, key=lambda e: e.total_score, reverse=True)
        best_eval = sorted_evals[0]

        if not workload.current_node:
            return (
                best_eval,
                True,
                f"Initial placement: selected optimal node '{best_eval.node.name}' "
                f"(F={best_eval.total_score:.4f}).",
            )

        current_eval = next(
            (e for e in sorted_evals if e.node.name == workload.current_node),
            None,
        )
        if current_eval is None:
            return (
                best_eval,
                True,
                f"Current node '{workload.current_node}' is no longer feasible; "
                f"migrating to '{best_eval.node.name}' (F={best_eval.total_score:.4f}).",
            )

        if best_eval.node.name == current_eval.node.name:
            return (
                current_eval,
                False,
                f"Current node '{current_eval.node.name}' remains optimal "
                f"(F={current_eval.total_score:.4f}).",
            )

        if self._improvement_factor > 1.0 and current_eval.total_score > 0.0:
            required_score = current_eval.total_score * self._improvement_factor
            if best_eval.total_score < required_score:
                return (
                    current_eval,
                    False,
                    f"Hysteresis kept workload on '{current_eval.node.name}' "
                    f"(F={current_eval.total_score:.4f}); best alternative "
                    f"'{best_eval.node.name}' (F={best_eval.total_score:.4f}) "
                    f"< {self._improvement_factor:.2f}x current score ({required_score:.4f}).",
                )

        return (
            best_eval,
            True,
            f"Rescheduling from '{current_eval.node.name}' (F={current_eval.total_score:.4f}) "
            f"to '{best_eval.node.name}' (F={best_eval.total_score:.4f}).",
        )


class DecisionPipeline:
    """Modular two-stage placement pipeline: Stage 1 (Filters) -> Stage 2 (Scorers) -> TargetSelector.

    Designed around the Open/Closed Principle and Strategy Pattern so future filters
    (e.g. LatencyFilter, KVCacheFilter) and scorers (e.g. TrafficLocalityScorer) can
    be registered without modifying the pipeline orchestration logic.
    """

    def __init__(
        self,
        filters: list[BaseFilter] | None = None,
        scorers: list[WeightedScorer] | None = None,
        target_selector: TargetSelector | None = None,
    ) -> None:
        self._filters: list[BaseFilter] = list(filters or [])
        self._scorers: list[WeightedScorer] = list(scorers or [])
        self._target_selector = target_selector or TargetSelector(
            reschedule_improvement_factor=1.0
        )

    def register_filter(self, filter_plugin: BaseFilter) -> DecisionPipeline:
        """Register a Stage 1 hard-constraint filter plugin."""
        self._filters.append(filter_plugin)
        return self

    def register_scorer(
        self, scorer_plugin: BaseScorer, weight: float = 1.0
    ) -> DecisionPipeline:
        """Register a Stage 2 soft-constraint scorer plugin with weight."""
        self._scorers.append(WeightedScorer(scorer=scorer_plugin, weight=weight))
        return self

    def evaluate(
        self,
        nodes: list[Node],
        workload: Workload,
        slo_metrics: dict[str, Any] | None = None,
        mobility_metrics: dict[str, Any] | None = None,
        raise_on_unfeasible: bool = False,
    ) -> PlacementResult:
        """Execute Stage 1 Filtering, Stage 2 Scoring, and Optimal Node Selection.

        Args:
            nodes: All candidate cluster nodes N.
            workload: Target workload p with resource demands R(p).
            slo_metrics: Optional SLO snapshot for future closed-loop triggers.
            mobility_metrics: Optional UE mobility snapshot for future locality scoring.
            raise_on_unfeasible: Whether to raise `PlacementError` when N_f is empty.

        Returns:
            `PlacementResult` containing the optimal node `n*`, score breakdowns,
            and rejection reasons for filtered-out nodes.
        """
        if not nodes:
            msg = "Cluster node list N is empty; cannot schedule workload."
            logger.error(msg)
            if raise_on_unfeasible:
                raise PlacementError(msg)
            return PlacementResult(
                workload=workload,
                feasible=False,
                selected_node=None,
                selected_score=None,
                feasible_evaluations=[],
                rejected_nodes={},
                rescheduled=False,
                reason=msg,
            )

        # Build ClusterState across ALL nodes N so C_k_max is computed cluster-wide
        cluster_state = ClusterState.from_nodes(
            nodes=nodes,
            slo_metrics=slo_metrics,
            mobility_metrics=mobility_metrics,
        )

        # =====================================================================
        # Stage 1: Filtering (Hard Constraints) -> form feasible set N_f
        # =====================================================================
        feasible_nodes = list(nodes)
        rejected_nodes: dict[str, str] = {}

        for filter_plugin in self._filters:
            survivors, newly_rejected = filter_plugin.filter_with_reasons(
                feasible_nodes, workload
            )
            rejected_nodes.update(newly_rejected)
            feasible_nodes = survivors
            if not feasible_nodes:
                break

        if not feasible_nodes:
            msg = (
                f"Placement failed for workload '{workload.name}': "
                f"feasible node set N_f is empty ({len(rejected_nodes)}/{len(nodes)} nodes rejected)."
            )
            logger.warning(msg)
            if raise_on_unfeasible:
                raise PlacementError(msg)
            return PlacementResult(
                workload=workload,
                feasible=False,
                selected_node=None,
                selected_score=None,
                feasible_evaluations=[],
                rejected_nodes=rejected_nodes,
                rescheduled=False,
                reason=msg,
            )

        # =====================================================================
        # Stage 2: Scoring (Soft Constraints) -> compute F(n, p) for n in N_f
        # =====================================================================
        evaluations: list[NodeEvaluation] = []
        for node in feasible_nodes:
            breakdown: dict[str, float] = {}
            total_fitness = 0.0

            for ws in self._scorers:
                raw_score = ws.scorer.score(node, workload, cluster_state)
                breakdown[ws.scorer.name] = raw_score
                total_fitness += ws.weight * raw_score

            evaluations.append(
                NodeEvaluation(
                    node=node,
                    total_score=total_fitness,
                    scorer_breakdown=breakdown,
                )
            )

        # Sort evaluations descending by total_score for deterministic inspection
        evaluations.sort(key=lambda e: e.total_score, reverse=True)

        # =====================================================================
        # Stage 3: Target Selection -> n* = argmax_{n in N_f} F(n, p)
        # =====================================================================
        chosen_eval, rescheduled, reason = self._target_selector.select(
            evaluations, workload
        )

        logger.info(
            "[Pipeline] Workload '%s' -> Selected '%s' (tier=%s, score=%.4f, rescheduled=%s) | %s",
            workload.name,
            chosen_eval.node.name,
            chosen_eval.node.tier,
            chosen_eval.total_score,
            rescheduled,
            reason,
        )

        return PlacementResult(
            workload=workload,
            feasible=True,
            selected_node=chosen_eval.node,
            selected_score=chosen_eval.total_score,
            feasible_evaluations=evaluations,
            rejected_nodes=rejected_nodes,
            rescheduled=rescheduled,
            reason=reason,
        )

