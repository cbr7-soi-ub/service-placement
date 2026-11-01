"""Kubernetes standard GPU Utilization Horizontal Pod Autoscaler (GPU-Util HPA) baseline.

Simulates standard Kubernetes Horizontal Pod Autoscaler (HPA) using GPU compute utilization
(DCGM_FI_DEV_GPU_UTIL) collected via Prometheus / dcgm-exporter:
- Desired replicas:
    ratio = avg_gpu_util / target_gpu_util
    target = ceil(effective_replicas * ratio)
  where effective_replicas = ready + pending (standard HPA pending pod accounting).
- Standard Kubernetes HPA tolerance band: 10% (0.10).
- Placement: Simulates native kube-scheduler (allocates across all GPU-capable nodes
  including core servers, without UE mobility awareness, Little's Law guards, or descheduling).
"""

from __future__ import annotations

import math
import time
from typing import Any

from engine.models import ClusterState, Workload
from engine.policies.base import BasePolicy, PolicyDecision
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


class GPUHpaPolicy(BasePolicy):
    """Standard Kubernetes GPU Utilization Horizontal Pod Autoscaler baseline.

    Implements:
      ratio = average_gpu_util_pct / target_gpu_util_pct
      if abs(ratio - 1.0) <= tolerance:
          target = effective_replicas
      else:
          target = ceil(effective_replicas * ratio)
    """

    def __init__(
        self,
        target_gpu_util_pct: float = 80.0,
        tolerance: float = 0.10,
        slo_target_ms: float = 3000.0,
        min_replicas: int = 1,
        max_replicas: int = 3,
        cooldown_down_sec: float = 90.0,
    ) -> None:
        self._target_gpu_util_pct = max(1.0, target_gpu_util_pct)
        self._tolerance = tolerance
        self._slo_target_ms = slo_target_ms
        self._min_replicas = min_replicas
        self._max_replicas = max(min_replicas, max_replicas)
        self._cooldown_down_sec = max(0.0, cooldown_down_sec)

        # Scale-down stabilization tracking (standard K8s behavior.scaleDown.stabilizationWindowSeconds)
        self._last_scale_action_time: float = 0.0
        self._last_scale_down_candidate_time: float | None = None

    @property
    def name(self) -> str:
        return "gpu-hpa"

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
        now = time.time()
        effective_replicas = max(1, current_replicas + pending_replicas)
        curr_set = set(current_nodes or [])

        # Filter GPU-capable ready nodes
        gpu_nodes = [
            n for n in cluster_state.nodes
            if n.capacity.gpu > 0 and n.is_ready
        ]

        # Calculate GPU compute utilization (%) per node
        node_gpu_utils: dict[str, float] = {}
        for n in gpu_nodes:
            cap_gpu = max(1.0, n.capacity.gpu)
            util_pct = (n.used.gpu / cap_gpu) * 100.0
            node_gpu_utils[n.name] = round(util_pct, 1)

        # Average GPU utilization across active replica nodes (weighted per pod replica)
        if current_nodes:
            avg_gpu_util = sum(node_gpu_utils.get(node_name, 0.0) for node_name in current_nodes) / len(current_nodes)
        elif gpu_nodes:
            active_gpu_nodes = [n for n in gpu_nodes if n.name in curr_set]
            if active_gpu_nodes:
                avg_gpu_util = sum(node_gpu_utils[n.name] for n in active_gpu_nodes) / len(active_gpu_nodes)
            else:
                avg_gpu_util = max(node_gpu_utils.values()) if node_gpu_utils else 0.0
        else:
            avg_gpu_util = 0.0

        # Calculate HPA scaling ratio
        ratio = avg_gpu_util / self._target_gpu_util_pct

        if abs(ratio - 1.0) <= self._tolerance:
            raw_target = effective_replicas
        elif ratio > 1.0 + self._tolerance:
            raw_target = int(math.ceil(effective_replicas * ratio))
        elif ratio < 1.0 - self._tolerance:
            raw_target = int(math.ceil(effective_replicas * ratio))
        else:
            raw_target = effective_replicas

        bounded_raw_target = max(self._min_replicas, min(self._max_replicas, raw_target))

        scale_direction = "NONE"
        if bounded_raw_target > effective_replicas:
            # Scale UP immediately without delay (standard Kubernetes HPA behavior)
            target_replicas = bounded_raw_target
            scale_direction = "UP"
            self._last_scale_action_time = now
            self._last_scale_down_candidate_time = None
            scale_reason = (
                f"K8s GPU-HPA rule: avg(GPU_util)={avg_gpu_util:.1f}% / target={self._target_gpu_util_pct:.1f}% "
                f"-> ratio={ratio:.2f} (tol=±{int(self._tolerance*100)}%) | effective={effective_replicas} "
                f"(ready={current_replicas}, pending={pending_replicas}) -> Scaling UP to {target_replicas} replica(s)."
            )
        elif bounded_raw_target < effective_replicas and pending_replicas == 0:
            # Scale DOWN requires stabilization window (behavior.scaleDown.stabilizationWindowSeconds)
            if self._cooldown_down_sec == 0.0 or (
                self._last_scale_down_candidate_time is not None
                and (now - self._last_scale_down_candidate_time) >= self._cooldown_down_sec
            ):
                target_replicas = bounded_raw_target
                scale_direction = "DOWN"
                self._last_scale_action_time = now
                self._last_scale_down_candidate_time = None
                scale_reason = (
                    f"K8s GPU-HPA rule: sustained low GPU util ({avg_gpu_util:.1f}%) for {self._cooldown_down_sec:.0f}s "
                    f"-> Scaling DOWN from {current_replicas} to {target_replicas} replica(s)."
                )
            elif self._last_scale_down_candidate_time is None:
                self._last_scale_down_candidate_time = now
                target_replicas = effective_replicas
                scale_direction = "NONE"
                scale_reason = (
                    f"K8s GPU-HPA rule: avg(GPU_util)={avg_gpu_util:.1f}% / target={self._target_gpu_util_pct:.1f}% "
                    f"-> ratio={ratio:.2f}. Lower recommendation ({bounded_raw_target}) observed. "
                    f"Stabilizing for {self._cooldown_down_sec:.0f}s before downscaling."
                )
            else:
                target_replicas = effective_replicas
                scale_direction = "NONE"
                remaining = self._cooldown_down_sec - (now - self._last_scale_down_candidate_time)
                scale_reason = (
                    f"K8s GPU-HPA rule: lower recommendation ({bounded_raw_target}) active. "
                    f"Stabilizing ({remaining:.1f}s remaining in stabilization window)."
                )
        else:
            self._last_scale_down_candidate_time = None
            target_replicas = effective_replicas
            scale_direction = "NONE"
            scale_reason = (
                f"K8s GPU-HPA rule: avg(GPU_util)={avg_gpu_util:.1f}% / target={self._target_gpu_util_pct:.1f}% "
                f"-> ratio={ratio:.2f} (tol=±{int(self._tolerance*100)}%) | effective={effective_replicas} "
                f"(ready={current_replicas}, pending={pending_replicas}) -> target={target_replicas} replica(s)."
            )

        # Native kube-scheduler placement simulation:
        # Standard Kubernetes HPA only adjusts replica count. Running pods remain on their
        # scheduled nodes; only new replicas are scheduled onto candidate GPU nodes.
        # Scale-down terminates the most recently added replicas, preserving existing pods.
        chosen_nodes: list[str] = []
        if current_nodes:
            # Preserve existing pod placements up to target_replicas
            chosen_nodes = list(current_nodes[:target_replicas])

        if len(chosen_nodes) < target_replicas:
            # Need additional nodes for scale-up
            needed = target_replicas - len(chosen_nodes)
            available_gpu_nodes = [
                n for n in gpu_nodes
                if n.name not in chosen_nodes
            ]
            sorted_candidates = sorted(
                available_gpu_nodes,
                key=lambda n: (n.available.vram, n.available.gpu),
                reverse=True,
            )
            for cand in sorted_candidates[:needed]:
                chosen_nodes.append(cand.name)

        if not chosen_nodes and gpu_nodes:
            # Cold start fallback
            sorted_candidates = sorted(
                gpu_nodes,
                key=lambda n: (n.available.vram, n.available.gpu),
                reverse=True,
            )
            chosen_nodes = [n.name for n in sorted_candidates[:target_replicas]]

        placement_reason = (
            f"Allocated via simulated default kube-scheduler onto top GPU node(s): {chosen_nodes} "
            f"(blind to UE mobility & backhaul latency)."
        )

        # Build diagnostic breakdown for verbose terminal dashboard
        node_breakdowns: dict[str, dict[str, Any]] = {}
        for n in cluster_state.nodes:
            is_curr = n.name in curr_set
            gpu_cap = max(1.0, n.capacity.gpu)
            gpu_pct = (n.used.gpu / gpu_cap) * 100.0 if n.capacity.gpu > 0 else 0.0

            # Compute dimension headroom
            h_c = max(0.0, (n.capacity.cpu - n.used.cpu) / max(1.0, n.capacity.cpu))
            h_m = max(0.0, (n.capacity.ram - n.used.ram) / max(1.0, n.capacity.ram))
            h_g = max(0.0, (n.capacity.gpu - n.used.gpu) / max(1.0, n.capacity.gpu))
            h_v = max(0.0, (n.capacity.vram - n.used.vram) / max(1.0, n.capacity.vram))

            node_breakdowns[n.name] = {
                "capacity": n.capacity.to_dict(),
                "telemetry_used": n.used.to_dict(),
                "is_current_host": is_curr,
                "gpu_util_pct": round(gpu_pct, 1),
                "dimension_headroom": {
                    "cpu": round(h_c, 3),
                    "ram": round(h_m, 3),
                    "gpu": round(h_g, 3),
                    "vram": round(h_v, 3),
                },
                "resource_score": round(gpu_pct, 1),
                "mobility_score": 0.0,
                "total_score": round(n.available.vram, 2),
            }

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
            node_scores={n.name: node_gpu_utils.get(n.name, 0.0) for n in gpu_nodes},
            deschedule_nodes=[],
            metrics={
                "policy_type": "gpu-hpa",
                "avg_gpu_util_pct": round(avg_gpu_util, 1),
                "target_gpu_util_pct": self._target_gpu_util_pct,
                "tolerance": self._tolerance,
                "ratio": round(ratio, 2),
                "p90_ms": slo_snapshot.p90_latency_ms,
                "active_metric": getattr(slo_snapshot, "active_metric", "rtt"),
                "rtt_p90_ms": getattr(slo_snapshot, "rtt_p90_ms", slo_snapshot.p90_latency_ms),
                "ttft_p90_ms": getattr(slo_snapshot, "ttft_p90_ms", 0.0),
                "slo_target_ms": self._slo_target_ms,
                "chosen_nodes": chosen_nodes,
                "node_breakdowns": node_breakdowns,
                "workload_requests": workload.requests.to_dict(),
            },
        )
