"""Resource-Aware Headroom Best-Fit Scorer implementing S_res(n, p)."""

from __future__ import annotations

import logging

from config.settings import ResourceWeights
from engine.models import RESOURCE_KEYS, ClusterState, Node, Workload
from engine.scorers.base import BaseScorer

logger = logging.getLogger(__name__)


class ResourceHeadroomScorer(BaseScorer):
    """Implements Stage 2 Resource-Aware Headroom Scoring:

        S_res(n, p) = sum_{k in K} alpha_k * ((C_k(n) - U_k_current(n) - R_k(p)) / C_k_max)

    where:
      - K = {CPU, RAM, GPU, VRAM}
      - C_k_max = max_{m in N} C_k(m) across all cluster nodes
      - Default weights:
          alpha_vram = 0.40
          alpha_gpu  = 0.30
          alpha_cpu  = 0.15
          alpha_ram  = 0.15
    """

    def __init__(self, weights: ResourceWeights | None = None) -> None:
        self._weights = weights or ResourceWeights()

    @property
    def name(self) -> str:
        return "resource-headroom-scorer"

    @property
    def weights(self) -> ResourceWeights:
        return self._weights

    def compute_dimension_scores(
        self,
        node: Node,
        workload: Workload,
        cluster_state: ClusterState,
        is_current_node: bool | None = None,
    ) -> dict[str, float]:
        """Compute normalized post-placement headroom ratio for each resource k in K:

            h_k(n, p) = (C_k(n) - U_k_current(n) - R_k(p)) / C_k_max
        """
        if is_current_node is None:
            is_current_node = (
                workload.current_node is not None and node.name == workload.current_node
            )
        c_max = cluster_state.max_capacity
        dim_scores: dict[str, float] = {}

        for k in RESOURCE_KEYS:
            max_cap_k = c_max.get(k)
            if max_cap_k <= 0.0:
                dim_scores[k] = 0.0
                continue

            c_k = node.capacity.get(k)
            u_k = node.used.get(k)
            r_k = workload.requests.get(k)

            # Projected utilization:
            # - If workload is ALREADY hosted on this node, u_k already includes its usage (and any other instances).
            # - If node is a candidate (not current), placing it there adds r_k to the existing usage (u_k + r_k).
            projected_used = u_k if is_current_node else (u_k + r_k)
            residual_k = max(0.0, c_k - projected_used)
            dim_scores[k] = residual_k / max_cap_k

        return dim_scores

    def score(
        self,
        node: Node,
        workload: Workload,
        cluster_state: ClusterState,
        is_current_node: bool | None = None,
    ) -> float:
        """Compute total weighted resource headroom score S_res(n, p)."""
        dim_scores = self.compute_dimension_scores(
            node, workload, cluster_state, is_current_node=is_current_node
        )
        alpha = self._weights.as_dict()

        s_res = sum(alpha[k] * dim_scores[k] for k in RESOURCE_KEYS)

        logger.debug(
            "[Scorer:%s] Node '%s' -> S_res=%.4f (cpu=%.3f, ram=%.3f, gpu=%.3f, vram=%.3f)",
            self.name,
            node.name,
            s_res,
            dim_scores["cpu"],
            dim_scores["ram"],
            dim_scores["gpu"],
            dim_scores["vram"],
        )
        return s_res

