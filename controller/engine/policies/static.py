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

        # Build diagnostic breakdown for verbose terminal dashboard
        node_breakdowns = {}
        for n in cluster_state.nodes:
            is_curr = n.name in curr_set
            h_c = max(0.0, (n.capacity.cpu - n.used.cpu) / max(1.0, n.capacity.cpu))
            h_m = max(0.0, (n.capacity.ram - n.used.ram) / max(1.0, n.capacity.ram))
            h_g = max(0.0, (n.capacity.gpu - n.used.gpu) / max(1.0, n.capacity.gpu))
            h_v = max(0.0, (n.capacity.vram - n.used.vram) / max(1.0, n.capacity.vram))

            node_breakdowns[n.name] = {
                "capacity": n.capacity.to_dict(),
                "telemetry_used": n.used.to_dict(),
                "is_current_host": is_curr,
                "dimension_headroom": {
                    "cpu": round(h_c, 3),
                    "ram": round(h_m, 3),
                    "gpu": round(h_g, 3),
                    "vram": round(h_v, 3),
                },
                "resource_score": round(n.available.vram / max(1.0, n.capacity.vram), 3) if n.capacity.vram > 0 else 0.0,
                "mobility_score": 0.0,
                "total_score": round(n.available.vram, 2),
            }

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
            metrics={
                "p90_ms": slo_snapshot.p90_latency_ms,
                "active_metric": getattr(slo_snapshot, "active_metric", "rtt"),
                "rtt_p90_ms": getattr(slo_snapshot, "rtt_p90_ms", slo_snapshot.p90_latency_ms),
                "ttft_p90_ms": getattr(slo_snapshot, "ttft_p90_ms", 0.0),
                "chosen_nodes": chosen_nodes,
                "node_breakdowns": node_breakdowns,
                "workload_requests": workload.requests.to_dict(),
            },
        )

