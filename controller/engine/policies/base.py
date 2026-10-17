"""Base definitions and decision data structures for placement and scaling policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from engine.models import ClusterState, Node, Workload
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


@dataclass(frozen=True)
class PolicyDecision:
    """Actionable decision output produced by a Placement and Scaling Policy."""

    policy_name: str
    target_replicas: int
    current_replicas: int
    pending_replicas: int
    target_nodes: list[str]
    scale_direction: str  # "UP", "DOWN", "NONE"
    scale_reason: str
    placement_reason: str
    latency_ratio: float
    estimated_mu_rps: float
    node_scores: dict[str, float] = field(default_factory=dict)
    deschedule_nodes: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class BasePolicy(ABC):
    """Abstract Strategy interface for closed-loop placement and scaling policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this policy."""
        ...

    @abstractmethod
    def evaluate(
        self,
        cluster_state: ClusterState,
        workload: Workload,
        slo_snapshot: SLOMetricsSnapshot,
        mobility_snapshot: MobilityMetricsSnapshot,
        current_replicas: int,
        pending_replicas: int,
        current_nodes: list[str] | None = None,
    ) -> PolicyDecision:
        """Evaluate telemetry and return scaling and node placement decisions."""
        ...

