"""Abstract BaseFilter interface for Stage 1 hard-constraint node filtering."""

from __future__ import annotations

from abc import ABC, abstractmethod

from engine.models import Node, Workload


class BaseFilter(ABC):
    """Strategy interface for Stage 1 Node Filtering (Hard Constraints).

    Each concrete filter narrows the candidate node list `N` down to feasible
    nodes `N_f`. New hard constraints (e.g., propagation latency, KV-cache locality,
    node taints/affinities) can be registered in `DecisionPipeline` without
    modifying existing filter logic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique filter name for structured logging and diagnostics."""

    @abstractmethod
    def filter(self, nodes: list[Node], workload: Workload) -> list[Node]:
        """Return the subset of `nodes` that satisfy this hard constraint for `workload`."""

    def filter_with_reasons(
        self, nodes: list[Node], workload: Workload
    ) -> tuple[list[Node], dict[str, str]]:
        """Filter nodes and return `(feasible_nodes, {rejected_node_name: reason})`.

        Subclasses may override this to provide fine-grained diagnostic rejection reasons.
        """
        feasible = self.filter(nodes, workload)
        feasible_names = {n.name for n in feasible}
        rejected = {
            n.name: f"Rejected by {self.name}"
            for n in nodes
            if n.name not in feasible_names
        }
        return feasible, rejected

