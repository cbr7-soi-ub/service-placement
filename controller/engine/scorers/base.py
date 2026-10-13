"""Abstract BaseScorer interface for Stage 2 soft-constraint node scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod

from engine.models import ClusterState, Node, Workload


class BaseScorer(ABC):
    """Strategy interface for Stage 2 Node Scoring (Soft Constraints).

    Each concrete scorer computes a dimensionless fitness score in [0.0, 1.0]
    for a feasible node `n in N_f`. `DecisionPipeline` aggregates registered
    scorers using a weighted linear combination:
      F(n, p) = sum_i w_i * Scorer_i.score(n, p, cluster_state)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique scorer identifier for logging and score breakdown attribution."""

    @abstractmethod
    def score(
        self, node: Node, workload: Workload, cluster_state: ClusterState
    ) -> float:
        """Compute fitness score for placing `workload` onto `node` given `cluster_state`."""

