"""Scaling from calibrated vLLM running plus waiting request demand."""

from __future__ import annotations

import math
import time

from engine.models import ClusterState, Workload
from engine.policies.base import BasePolicy, PolicyDecision
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


class ConcurrencyPolicy(BasePolicy):
    def __init__(self, n_safe_per_replica: float, min_replicas: int = 1,
                 max_replicas: int = 3, cooldown_down_sec: float = 180.0,
                 max_sample_age_sec: float = 30.0) -> None:
        if not math.isfinite(n_safe_per_replica) or n_safe_per_replica <= 0:
            raise ValueError("n_safe_per_replica must be finite and positive")
        if min_replicas < 1 or max_replicas < min_replicas:
            raise ValueError("invalid replica bounds")
        if not math.isfinite(cooldown_down_sec) or cooldown_down_sec < 0:
            raise ValueError("cooldown_down_sec must be finite and nonnegative")
        if not math.isfinite(max_sample_age_sec) or max_sample_age_sec <= 0:
            raise ValueError("max_sample_age_sec must be finite and positive")
        self._safe = n_safe_per_replica
        self._min = min_replicas
        self._max = max_replicas
        self._cooldown = cooldown_down_sec
        self._max_age = max_sample_age_sec
        self._down_since: float | None = None
        self._down_target: int | None = None

    @property
    def name(self) -> str:
        return "concurrency-only"

    def evaluate(self, cluster_state: ClusterState, workload: Workload,
                 slo_snapshot: SLOMetricsSnapshot, mobility_snapshot: MobilityMetricsSnapshot,
                 current_replicas: int, pending_replicas: int,
                 current_nodes: list[str] | None = None) -> PolicyDecision:
        now = time.monotonic()
        allocated = current_replicas + pending_replicas
        demand = slo_snapshot.vllm_outstanding_requests
        sampled_at = slo_snapshot.vllm_demand_sampled_at
        valid = (demand is not None and math.isfinite(demand) and demand >= 0
                 and sampled_at is not None and math.isfinite(sampled_at)
                 and 0 <= now - sampled_at <= self._max_age
                 and current_replicas > 0
                 and slo_snapshot.vllm_demand_ready_endpoints == current_replicas)
        target = max(self._min, allocated)
        reason = "Demand telemetry unavailable, incomplete or stale; holding allocated replicas."
        raw_target = None
        if valid:
            raw_target = max(self._min, min(self._max, math.ceil(demand / self._safe)))
            if raw_target >= allocated:
                target = raw_target
                self._down_since = self._down_target = None
                reason = f"vLLM demand {demand:g} / safe {self._safe:g} -> {raw_target}."
            elif pending_replicas:
                self._down_since = self._down_target = None
                reason = "Holding pending replicas until Ready before scale-down."
            else:
                if self._down_target != raw_target:
                    self._down_target, self._down_since = raw_target, now
                if now - self._down_since >= self._cooldown:
                    target = raw_target
                    self._down_since = self._down_target = None
                    reason = f"Demand target {raw_target} persisted for scale-down stabilization."
                else:
                    reason = f"Demand target {raw_target} awaiting scale-down stabilization."
        else:
            self._down_since = self._down_target = None
        direction = "UP" if target > allocated else "DOWN" if target < allocated else "NONE"
        # Do not trigger relocation while holding or while replicas are starting.
        current = set(current_nodes or [])
        nodes = [n for n in cluster_state.nodes if n.is_ready and n.capacity.gpu > 0]
        nodes.sort(key=lambda n: (n.name in current, n.available.vram), reverse=True)
        chosen = [n.name for n in nodes[:target]] if direction != "NONE" and valid else []
        return PolicyDecision(
            policy_name=self.name, target_replicas=target, current_replicas=current_replicas,
            pending_replicas=pending_replicas, target_nodes=chosen, scale_direction=direction,
            scale_reason=reason, placement_reason="Retain current GPU nodes, then select available VRAM.",
            latency_ratio=0.0, estimated_mu_rps=0.0,
            node_scores={n.name: round(n.available.vram, 2) for n in nodes},
            metrics={"vllm_outstanding_requests": demand, "demand_valid": valid,
                     "demand_sample_age_sec": now - sampled_at if sampled_at is not None else None,
                     "demand_ready_endpoints": slo_snapshot.vllm_demand_ready_endpoints,
                     "n_safe_per_replica": self._safe, "raw_demand_target": raw_target,
                     "ready_replicas": current_replicas, "pending_replicas": pending_replicas},
        )
