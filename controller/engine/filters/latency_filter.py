"""Stub LatencyFilter placeholder for future propagation latency hard bounds."""

from __future__ import annotations

import logging

from engine.filters.base import BaseFilter
from engine.models import Node, Workload

logger = logging.getLogger(__name__)


class LatencyFilter(BaseFilter):
    """Placeholder hard-constraint filter for network propagation latency bounds.

    Future Iteration Hook:
      Will reject nodes where inter-site propagation RTT `d(gnb_u, n) > L_max(p)`
      once UE mobility and inter-site RTT telemetry are integrated.
    """

    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled

    @property
    def name(self) -> str:
        return "latency-bound-filter-stub"

    def filter(self, nodes: list[Node], workload: Workload) -> list[Node]:
        """Pass all candidate nodes through while disabled or when no latency bound is set."""
        if not self._enabled or workload.max_latency_ms is None:
            return list(nodes)

        feasible: list[Node] = []
        for node in nodes:
            if (
                node.propagation_latency_ms is None
                or node.propagation_latency_ms <= workload.max_latency_ms
            ):
                feasible.append(node)
            else:
                logger.info(
                    "[Filter:%s] Node '%s' REJECTED: latency %.2fms > max %.2fms",
                    self.name,
                    node.name,
                    node.propagation_latency_ms,
                    workload.max_latency_ms,
                )
        return feasible

