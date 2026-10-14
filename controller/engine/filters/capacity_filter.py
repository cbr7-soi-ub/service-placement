"""Capacity and Saturation Guardrail Filter implementing Stage 1 hard constraints."""

from __future__ import annotations

import logging

from config.settings import SaturationThresholds
from engine.filters.base import BaseFilter
from engine.models import Node, Workload

logger = logging.getLogger(__name__)


class CapacityFilter(BaseFilter):
    """Stage 1 Hard Constraint Filter: Resource Feasibility + Node Saturation Guardrail.

    Mathematical Formulation:
      A cluster node n in N is admitted into feasible set N_f iff:
        1. Resource Feasibility:
             C_avail(n) >= R(p)
           where C_avail(n) = C(n) - U_current(n) across K = {CPU, RAM, GPU, VRAM}.
        2. Node Saturation Guardrail:
             U_CPU(n) < theta_crit  AND  U_GPU(n) < theta_crit
           (default theta_crit = 0.80).
    """

    def __init__(self, thresholds: SaturationThresholds | None = None) -> None:
        self._thresholds = thresholds or SaturationThresholds()

    @property
    def name(self) -> str:
        return "capacity-and-saturation-filter"

    def evaluate_node(self, node: Node, workload: Workload) -> tuple[bool, str]:
        """Evaluate a single node against readiness, resource feasibility, and saturation guardrails."""
        if not node.is_ready:
            return False, "Node is not Ready in Kubernetes"

        # 1. Resource Feasibility: C_avail(n) >= R(p)
        is_current_node = (
            workload.current_node is not None and node.name == workload.current_node
        )
        avail = node.available
        req = workload.requests
        # On the node already hosting the workload, the current workload's consumption is already in used.
        # Its effective available headroom to keep hosting this workload is avail + req (capped at capacity).
        if is_current_node:
            check_avail = node.capacity
        else:
            check_avail = avail

        deficits = check_avail.deficits_against(req)
        if deficits:
            deficit_str = ", ".join(
                f"{k.upper()}(avail={a:.2f} < req={r:.2f})"
                for k, (a, r) in deficits.items()
            )
            return False, f"Insufficient available capacity: {deficit_str}"

        # 2. Node Saturation Guardrail: U_CPU(n) < theta_crit AND U_GPU(n) < theta_crit
        u_cpu = node.cpu_utilization
        if u_cpu >= self._thresholds.cpu_crit:
            return (
                False,
                f"CPU saturation guardrail exceeded: U_CPU={u_cpu:.2%} >= theta_crit={self._thresholds.cpu_crit:.2%}",
            )

        u_gpu = node.gpu_utilization
        if u_gpu >= self._thresholds.gpu_crit:
            return (
                False,
                f"GPU saturation guardrail exceeded: U_GPU={u_gpu:.2%} >= theta_crit={self._thresholds.gpu_crit:.2%}",
            )

        return True, "Feasible"

    def filter(self, nodes: list[Node], workload: Workload) -> list[Node]:
        """Filter `nodes` to only those meeting capacity and saturation constraints."""
        feasible, _ = self.filter_with_reasons(nodes, workload)
        return feasible

    def filter_with_reasons(
        self, nodes: list[Node], workload: Workload
    ) -> tuple[list[Node], dict[str, str]]:
        """Filter nodes and record detailed diagnostic reasons for each rejected node."""
        feasible: list[Node] = []
        rejected: dict[str, str] = {}

        for node in nodes:
            ok, reason = self.evaluate_node(node, workload)
            if ok:
                feasible.append(node)
                logger.debug(
                    "[Filter:%s] Node '%s' (%s) PASSED.",
                    self.name,
                    node.name,
                    node.tier,
                )
            else:
                rejected[node.name] = reason
                logger.info(
                    "[Filter:%s] Node '%s' (%s) REJECTED: %s",
                    self.name,
                    node.name,
                    node.tier,
                    reason,
                )

        return feasible, rejected

