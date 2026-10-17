"""Static placement and scaling policy (fixed replica baseline)."""

from __future__ import annotations

from engine.models import ClusterState, Workload
from engine.policies.base import BasePolicy, PolicyDecision
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


class StaticPolicy(BasePolicy):
    """Maintains a fixed replica count (e.g. 1 or 2) placed across top available nodes."""

    def __init__(self, target_replicas: int = 1) -> None:
        self._target_replicas = max(1, target_replicas)

    @property
    def name(self) -> str:
        return f"static-{self._target_replicas}"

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
        # Filter nodes with GPU
        gpu_nodes = [
            n for n in cluster_state.nodes
            if n.capacity.gpu > 0 and n.is_ready
        ]
        # Sort by available VRAM descending, giving preference to currently occupied nodes
        curr_set = set(current_nodes or [])
        gpu_nodes.sort(
            key=lambda n: (1 if n.name in curr_set else 0, n.available.vram),
            reverse=True,
        )

        chosen_nodes = [n.name for n in gpu_nodes[: self._target_replicas]]
        scale_direction = "NONE"
        if current_replicas < self._target_replicas:
            scale_direction = "UP"
        elif current_replicas > self._target_replicas:
            scale_direction = "DOWN"

        scale_reason = (
            f"Static baseline fixed target of {self._target_replicas} replica(s) "
            f"(currently {current_replicas} ready, {pending_replicas} pending)."
        )
        placement_reason = f"Placed onto top available GPU node(s): {chosen_nodes}."

        return PolicyDecision(
            policy_name=self.name,
            target_replicas=self._target_replicas,
            current_replicas=current_replicas,
            pending_replicas=pending_replicas,
            target_nodes=chosen_nodes,
            scale_direction=scale_direction,
            scale_reason=scale_reason,
            placement_reason=placement_reason,
            latency_ratio=0.0,
            estimated_mu_rps=17.0,
            metrics={"p90_ms": slo_snapshot.p90_latency_ms},
        )

