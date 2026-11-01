"""Pure ratio-reactive scaling policy driven by observed P90 latency vs SLO."""

from __future__ import annotations

import math
from typing import Any

from engine.models import ClusterState, Workload
from engine.policies.base import BasePolicy, PolicyDecision
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


class PureRatioPolicy(BasePolicy):
    """Scales replicas reactively based strictly on ratio = P90_observed / SLO (Section 5.1).

    Replicas target is:
      ratio = P90 / SLO
      target = ceil(effective_replicas * ratio)
    where effective_replicas = ready + pending (pending prevents overshoot during startup lag).
    """

    def __init__(
        self,
        slo_target_ms: float = 3000.0,
        min_replicas: int = 1,
        max_replicas: int = 2,
    ) -> None:
        self._slo_target_ms = slo_target_ms
        self._min_replicas = min_replicas
        self._max_replicas = max_replicas

    @property
    def name(self) -> str:
        return "pure-ratio-reactive"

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
        p90 = slo_snapshot.p90_latency_ms
        effective_replicas = max(1, current_replicas + pending_replicas)

        if p90 <= 0.0:
            ratio = 1.0
        else:
            ratio = p90 / self._slo_target_ms

        # Compute raw desired replica count
        if ratio > 1.0:
            raw_target = int(math.ceil(effective_replicas * ratio))
        elif ratio < 0.6 and p90 > 0.0:
            # Latency is well below SLO, scale down
            raw_target = int(math.ceil(effective_replicas * ratio))
        else:
            raw_target = effective_replicas

        target_replicas = max(self._min_replicas, min(self._max_replicas, raw_target))

        scale_direction = "NONE"
        if target_replicas > (current_replicas + pending_replicas):
            scale_direction = "UP"
        elif target_replicas < (current_replicas + pending_replicas):
            scale_direction = "DOWN"

        # Placement: Pick top GPU nodes ranked by available VRAM, prioritizing current nodes
        gpu_nodes = [
            n for n in cluster_state.nodes
            if n.capacity.gpu > 0 and n.is_ready
        ]
        curr_set = set(current_nodes or [])
        gpu_nodes.sort(
            key=lambda n: (1 if n.name in curr_set else 0, n.available.vram),
            reverse=True,
        )
        chosen_nodes = [n.name for n in gpu_nodes[:target_replicas]]
        node_scores_dict = {n.name: round(n.available.vram, 2) for n in gpu_nodes}
        deschedule_candidates = sorted(
            [name for name in (current_nodes or []) if name not in chosen_nodes],
            key=lambda name: node_scores_dict.get(name, 0.0),
        )

        scale_reason = (
            f"Pure ratio rule: P90={p90:.1f}ms / SLO={self._slo_target_ms:.1f}ms "
            f"-> ratio={ratio:.2f} | effective={effective_replicas} (ready={current_replicas}, "
            f"pending={pending_replicas}) -> target={target_replicas} replica(s)."
        )
        placement_reason = f"Allocated onto top GPU node(s): {chosen_nodes}."
        if deschedule_candidates:
            placement_reason += f" [DESCHEDULER] Marked worst node(s) {deschedule_candidates} for eviction."

        # Build diagnostic breakdown for verbose terminal dashboard
        node_breakdowns: dict[str, dict[str, Any]] = {}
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

        active_metric = getattr(slo_snapshot, "active_metric", "rtt")
        rtt_p90 = getattr(slo_snapshot, "rtt_p90_ms", p90 if active_metric == "rtt" else 0.0)
        ttft_p90 = getattr(slo_snapshot, "ttft_p90_ms", p90 if active_metric == "ttft" else 0.0)

        return PolicyDecision(
            policy_name=self.name,
            target_replicas=target_replicas,
            current_replicas=current_replicas,
            pending_replicas=pending_replicas,
            target_nodes=chosen_nodes,
            scale_direction=scale_direction,
            scale_reason=scale_reason,
            placement_reason=placement_reason,
            latency_ratio=ratio,
            estimated_mu_rps=17.0,
            node_scores=node_scores_dict,
            deschedule_nodes=deschedule_candidates,
            metrics={
                "p90_ms": p90,
                "active_metric": active_metric,
                "rtt_p90_ms": rtt_p90,
                "ttft_p90_ms": ttft_p90,
                "ratio": ratio,
                "slo_target_ms": self._slo_target_ms,
                "chosen_nodes": chosen_nodes,
                "node_breakdowns": node_breakdowns,
                "workload_requests": workload.requests.to_dict(),
            },
        )

