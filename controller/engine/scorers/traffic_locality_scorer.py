"""Stub TrafficLocalityScorer placeholder for future UE mobility / lambda_n affinity scoring."""

from __future__ import annotations

import logging

from engine.models import ClusterState, Node, Workload
from engine.scorers.base import BaseScorer

logger = logging.getLogger(__name__)


class TrafficLocalityScorer(BaseScorer):
    """Placeholder scorer for UE Mobility & Traffic Locality (S_loc(n, p)).

    Future Iteration Hook:
      Will compute `S_loc(n, p) = lambda_n / sum_{m in N} lambda_m` (or inverse
      weighted hop distance from attached gNodeBs) using telemetry from
      `MobilityCollector` (5G Core AMF / UPF / Envoy request rates).
    """

    @property
    def name(self) -> str:
        return "traffic-locality-scorer-stub"

    def score(
        self, node: Node, workload: Workload, cluster_state: ClusterState
    ) -> float:
        """Return 0.0 in the current scope until UE mobility telemetry is active."""
        total_lambda = sum(n.ue_arrival_rate_lambda for n in cluster_state.nodes)
        if total_lambda <= 0.0:
            return 0.0
        return node.ue_arrival_rate_lambda / total_lambda

