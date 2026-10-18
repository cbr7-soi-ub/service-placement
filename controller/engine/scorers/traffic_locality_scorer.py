"""TrafficLocalityScorer for UE mobility and gNodeB request arrival rate (lambda_n) affinity."""

from __future__ import annotations

import logging

from engine.models import ClusterState, Node, Workload
from engine.scorers.base import BaseScorer

logger = logging.getLogger(__name__)


class TrafficLocalityScorer(BaseScorer):
    """Computes UE Mobility & Traffic Locality Score S_loc(n, p) in [0.0, 1.0].

    Formulation:
      1. Under active UE traffic (sum_{m in N} lambda_m > 0):
           S_loc(n, p) = lambda_n / sum_{m in N} lambda_m
         where lambda_n is the request arrival rate originating from the serving
         gNodeB attached to or co-located with node n (recorded via Envoy).
      2. Under idle traffic / cold start (sum_{m} lambda_m == 0):
           S_loc(n, p) = 0.0 (mobility ignored on cold start, all nodes equal 0.0).
      3. Workload gNB Affinity Bonus:
           If workload.associated_gnb_id is set and matches node n, an affinity bonus
           (+0.20, clamped to 1.0) is added.
    """

    def __init__(self, affinity_bonus: float = 0.20) -> None:
        self._affinity_bonus = affinity_bonus

    @property
    def name(self) -> str:
        return "traffic-locality-scorer"

    def _extract_node_lambda(self, node: Node, cluster_state: ClusterState) -> float:
        """Resolve the UE request arrival rate lambda_n for this node."""
        if node.ue_arrival_rate_lambda > 0.0:
            return node.ue_arrival_rate_lambda

        metrics = cluster_state.mobility_metrics or {}
        rates_map = (
            metrics.get("node_arrival_rates_lambda")
            or metrics.get("gnb_arrival_rates")
            or metrics.get("node_lambda")
            or {}
        )
        if isinstance(rates_map, dict):
            if node.name in rates_map:
                return float(rates_map[node.name])
            for k, val in rates_map.items():
                if node.matches_gnb(k):
                    return float(val)
        return 0.0

    def _extract_node_share(self, node: Node, cluster_state: ClusterState) -> float | None:
        """Extract precomputed traffic share M_n if available in mobility metrics."""
        metrics = cluster_state.mobility_metrics or {}
        shares_map = metrics.get("traffic_shares") or {}
        if isinstance(shares_map, dict) and shares_map:
            if node.name in shares_map:
                return float(shares_map[node.name])
            for k, val in shares_map.items():
                if node.matches_gnb(k):
                    return float(val)
        return None

    def score(
        self, node: Node, workload: Workload, cluster_state: ClusterState
    ) -> float:
        """Calculate normalized locality score S_loc(n, p) in [0.0, 1.0]."""
        share = self._extract_node_share(node, cluster_state)
        if share is not None and share > 0.0:
            base_score = share
        else:
            node_lambda = self._extract_node_lambda(node, cluster_state)
            all_lambdas = [
                self._extract_node_lambda(n, cluster_state) for n in cluster_state.nodes
            ]
            total_lambda = sum(all_lambdas)

            if total_lambda > 0.0:
                base_score = node_lambda / total_lambda
            else:
                # Cold start: Ignore mobility, all nodes have equal 0.0 score
                base_score = 0.0

        # Workload-level explicit gNB affinity
        if workload.associated_gnb_id and node.matches_gnb(workload.associated_gnb_id):
            base_score += self._affinity_bonus

        final_score = round(min(1.0, max(0.0, base_score)), 4)
        logger.debug(
            "[Locality Scorer] Node '%s' -> S_loc=%.4f (lambda=%.2f, gnb_assoc=%s)",
            node.name,
            final_score,
            node.ue_arrival_rate_lambda,
            workload.associated_gnb_id,
        )
        return final_score
