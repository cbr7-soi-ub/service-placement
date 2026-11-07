"""Adaptive placement and scaling policy with online capacity estimation and guardrails."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from engine.models import ClusterState, Node, Workload
from engine.policies.base import BasePolicy, PolicyDecision
from engine.scorers.resource_headroom_scorer import ResourceHeadroomScorer
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot

logger = logging.getLogger(__name__)


class AdaptiveGuardedPolicy(BasePolicy):
    """Adaptive SLO-driven scaling with online saturation tracking and placement guards.

    Implements:
      1. Latency ratio: ratio = P90 / SLO.
      2. Online capacity estimation: tracks completed req/s and tokens/s (mu_hat)
         per replica during saturated periods (no per-token-class manual profiling).
      3. Guards:
         - Queueing guard: Only scale up if in-flight requests per ready replica
           exceed estimated knee (prevents scaling during cold-start or network delays).
         - Startup cooldown: Respects T_startup (e.g. 60s) before subsequent scale-up.
         - Scale-down hysteresis and step caps.
      4. Placement:
         - Resource Freeness R_n = S_res(n, p) across CPU, RAM, GPU, VRAM.
         - Mobility M_n = lambda_n / sum(lambda) (traffic locality / in-flight share).
    """

    def __init__(
        self,
        slo_target_ms: float = 3000.0,
        startup_lag_sec: float = 60.0,
        cooldown_down_sec: float = 180.0,
        min_replicas: int = 1,
        max_replicas: int = 2,
        initial_mu_rps: float = 3.8,
        initial_mu_tokens_sec: float = 500.0,
        target_utilization: float = 0.80,
        ema_beta: float = 0.80,
        resource_weight: float = 0.70,
        mobility_weight: float = 0.30,
        resource_scorer: ResourceHeadroomScorer | None = None,
        n_knee_per_replica: float = 7.0,
        n_safe_per_replica: float = 6.0,
    ) -> None:
        for name, value in (
            ("initial_mu_rps", initial_mu_rps),
            ("n_knee_per_replica", n_knee_per_replica),
            ("n_safe_per_replica", n_safe_per_replica),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero")
        if n_safe_per_replica > n_knee_per_replica:
            raise ValueError("n_safe_per_replica must not exceed n_knee_per_replica")
        self._slo_target_ms = slo_target_ms
        self._startup_lag_sec = startup_lag_sec
        self._cooldown_down_sec = cooldown_down_sec
        self._min_replicas = min_replicas
        self._max_replicas = max_replicas
        self._target_utilization = target_utilization
        self._ema_beta = ema_beta
        self._resource_weight = resource_weight
        self._mobility_weight = mobility_weight
        self._resource_scorer = resource_scorer or ResourceHeadroomScorer()
        self._n_knee_per_replica = n_knee_per_replica
        self._n_safe_per_replica = n_safe_per_replica

        # Online estimated capacity per replica
        self._mu_hat_rps: float = initial_mu_rps
        self._mu_hat_tokens_sec: float = initial_mu_tokens_sec

        # State timestamps
        self._last_scale_action_time: float = 0.0
        self._last_scale_down_candidate_time: float | None = None

    @property
    def name(self) -> str:
        return "adaptive-guarded"

    @property
    def estimated_mu_rps(self) -> float:
        return self._mu_hat_rps

    @property
    def estimated_mu_tokens(self) -> float:
        return self._mu_hat_tokens_sec

    def _update_online_capacity(
        self,
        ready_replicas: int,
        total_lambda: float,
        p90_ms: float,
        inflight: int,
    ) -> None:
        """Dynamically update mu_hat per replica when the system is saturated."""
        if ready_replicas <= 0 or total_lambda <= 0.0:
            return

        # Saturated condition: P90 is near or above SLO, or in-flight is high
        is_saturated = (
            p90_ms >= (0.80 * self._slo_target_ms)
            or (inflight / ready_replicas) >= max(15.0, 2.0 * self._n_knee_per_replica)
        )
        if not is_saturated:
            return

        # Observed completed throughput per ready replica
        observed_rps_per_replica = total_lambda / float(ready_replicas)
        if 1.0 <= observed_rps_per_replica <= 20.0:
            self._mu_hat_rps = (self._ema_beta * self._mu_hat_rps) + (
                (1.0 - self._ema_beta) * observed_rps_per_replica
            )
            # Estimate tokens per second assuming ~128 tokens/req
            self._mu_hat_tokens_sec = self._mu_hat_rps * 128.0
            logger.debug(
                "[Online Capacity] Updated mu_hat: %.2f req/s per replica (~%.0f tok/s)",
                self._mu_hat_rps,
                self._mu_hat_tokens_sec,
            )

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
        p90 = slo_snapshot.p90_latency_ms
        inflight = slo_snapshot.active_inflight_requests
        total_lambda = mobility_snapshot.total_lambda
        effective_replicas = max(1, current_replicas + pending_replicas)

        # 1. Update online capacity estimate mu_hat
        self._update_online_capacity(
            ready_replicas=current_replicas,
            total_lambda=total_lambda,
            p90_ms=p90,
            inflight=inflight,
        )

        # Little's law knee estimate per replica: N_knee = mu_hat * W_slo (calibrated to physical hardware)
        knee_from_mu = self._mu_hat_rps * (self._slo_target_ms / 1000.0)
        if self._mu_hat_rps <= 5.0:
            # LLM decode regime: calibrated physical capacity per replica
            n_knee_per_replica = self._n_knee_per_replica
            n_safe_per_replica = self._n_safe_per_replica
        else:
            n_knee_per_replica = max(self._n_knee_per_replica, knee_from_mu)
            n_safe_per_replica = max(self._n_safe_per_replica, n_knee_per_replica * self._target_utilization)
        inflight_per_replica = inflight / float(max(1, current_replicas))

        # Proactive Little's Law queue target based on active in-flight concurrency
        queue_target = (
            min(self._max_replicas, int(math.ceil(inflight / n_safe_per_replica)))
            if inflight > n_safe_per_replica
            else self._min_replicas
        )

        # Latency ratio
        ratio = (p90 / self._slo_target_ms) if p90 > 0.0 else 0.0

        # Capacity demand estimate: lambda / (mu * target_utilization)
        capacity_target = int(
            math.ceil(total_lambda / (self._mu_hat_rps * self._target_utilization))
        ) if total_lambda > 0 else 1

        scale_direction = "NONE"
        scale_reason = "Operating within SLO boundaries."
        target_replicas = current_replicas + pending_replicas
        # Unconditionally reset scale-down timer if load is high or queue requires current capacity
        if ratio >= 0.60 or queue_target >= current_replicas:
            self._last_scale_down_candidate_time = None

        # 2. Evaluate Scale-Up Conditions / Cold-Start Bootstrap
        time_since_last_action = now - self._last_scale_action_time
        if (current_replicas + pending_replicas) < self._min_replicas:
            # Cold-start bootstrap: Replicas are below minimum configured threshold
            target_replicas = self._min_replicas
            scale_direction = "UP"
            self._last_scale_action_time = now
            self._last_scale_down_candidate_time = None
            scale_reason = (
                f"Cold start bootstrap: current replicas ({current_replicas} ready, {pending_replicas} pending) "
                f"below minimum threshold ({self._min_replicas}). Scaling UP to {target_replicas}."
            )
        elif ratio > 1.0:
            # Latency violation observed! Check Guards (Section 5.2):
            if pending_replicas > 0:
                scale_reason = (
                    f"SLO violation (P90={p90:.1f}ms > {self._slo_target_ms:.1f}ms), "
                    f"but {pending_replicas} replica(s) are already pending/starting. Suppressing scale-up."
                )
            elif time_since_last_action < self._startup_lag_sec:
                scale_reason = (
                    f"SLO violation (P90={p90:.1f}ms > {self._slo_target_ms:.1f}ms), "
                    f"but within startup stabilization cooldown ({time_since_last_action:.1f}s < "
                    f"{self._startup_lag_sec:.0f}s). Suppressing scale-up."
                )
            elif inflight_per_replica < (0.40 * n_knee_per_replica):
                # Queueing guard: Latency is high, but in-flight is low!
                scale_reason = (
                    f"SLO violation (P90={p90:.1f}ms), but in-flight per replica ({inflight_per_replica:.1f}) "
                    f"is below saturation knee ({n_knee_per_replica:.1f}). Treated as cold-cache or "
                    f"network path latency; suppressing scale-up."
                )
            elif current_replicas >= self._max_replicas:
                scale_reason = (
                    f"SLO violation (P90={p90:.1f}ms), but already at max replicas ({self._max_replicas})."
                )
            else:
                # Formula (3.1) Marchese & Tomarchio (2025) combined with Little's Law queue target
                ratio_target = int(math.ceil(ratio * current_replicas))
                target_replicas = min(
                    self._max_replicas,
                    max(current_replicas + 1, ratio_target, queue_target),
                )
                scale_direction = "UP"
                self._last_scale_action_time = now
                self._last_scale_down_candidate_time = None
                scale_reason = (
                    f"SLO violation (P90={p90:.1f}ms > {self._slo_target_ms:.1f}ms, ratio={ratio:.2f}) "
                    f"with active queueing ({inflight_per_replica:.1f} inflight/replica > 0.4*N_knee) "
                    f"-> Scaling UP from {current_replicas} to {target_replicas} "
                    f"(Formula 3.1 target={ratio_target}, queue_target={queue_target}, R_max={self._max_replicas})."
                )
        elif (
            queue_target > (current_replicas + pending_replicas)
            and pending_replicas == 0
            and time_since_last_action >= self._startup_lag_sec
            and current_replicas < self._max_replicas
        ):
            # Proactive Little's Law Feed-Forward Scale-Up:
            # In-flight concurrency already exceeds safe single/multi-replica knee capacity
            # (inflight > current_replicas * N_safe), so scale up immediately without waiting
            # for Prometheus histogram lag.
            target_replicas = min(self._max_replicas, queue_target)
            scale_direction = "UP"
            self._last_scale_action_time = now
            self._last_scale_down_candidate_time = None
            scale_reason = (
                f"Proactive queueing scale-up: in-flight concurrency ({inflight} reqs, "
                f"{inflight_per_replica:.1f}/replica) exceeds safe Little's Law knee "
                f"({n_safe_per_replica:.1f}/replica at {self._target_utilization*100:.0f}% util) "
                f"-> Scaling UP from {current_replicas} to {target_replicas}."
            )

        # 3. Evaluate Scale-Down Conditions (Hysteresis & Stabilization)
        elif (
            ratio < 0.60
            and current_replicas > self._min_replicas
            and pending_replicas == 0
            and queue_target < current_replicas
        ):
            if self._last_scale_down_candidate_time is None:
                self._last_scale_down_candidate_time = now
                scale_reason = f"Low load observed (ratio={ratio:.2f}). Beginning scale-down stabilization window."
            elif (now - self._last_scale_down_candidate_time) >= self._cooldown_down_sec:
                # Check if 1 fewer replica can comfortably absorb current lambda and in-flight queue
                reduced_capacity = (current_replicas - 1) * self._mu_hat_rps * self._target_utilization
                reduced_capacity_with_headroom = 0.70 * reduced_capacity
                reduced_safe_queue = (current_replicas - 1) * n_safe_per_replica
                if total_lambda < reduced_capacity_with_headroom and inflight <= reduced_safe_queue:
                    target_replicas = current_replicas - 1
                    scale_direction = "DOWN"
                    self._last_scale_action_time = now
                    self._last_scale_down_candidate_time = None
                    scale_reason = (
                        f"Low latency sustained for {self._cooldown_down_sec:.0f}s (P90={p90:.1f}ms, "
                        f"ratio={ratio:.2f}) and traffic {total_lambda:.1f} req/s < 70% of reduced "
                        f"capacity ({reduced_capacity:.1f} req/s). Scaling DOWN to {target_replicas}."
                    )
                else:
                    scale_reason = (
                        "Scale-down suppressed: traffic lacks 30% headroom in reduced capacity."
                    )
            else:
                scale_reason = (
                    f"Scale-down candidate active ({now - self._last_scale_down_candidate_time:.1f}s / "
                    f"{self._cooldown_down_sec:.0f}s window)."
                )
        else:
            self._last_scale_down_candidate_time = None
            if current_replicas <= self._min_replicas and ratio < 0.60:
                scale_reason = f"Operating at minimum replicas ({self._min_replicas})."
            else:
                scale_reason = "Operating within SLO boundaries."

        # 4. Placement Scoring across Feasible GPU Nodes (Section 5.4)
        gpu_nodes = [
            n for n in cluster_state.nodes
            if n.capacity.gpu > 0 and n.is_ready
        ]
        node_scores: list[tuple[Node, float, float, float]] = []
        curr_set = set(current_nodes or [])

        for node in gpu_nodes:
            # Resource Freeness R_n = S_res(n, p) based on residual CPU, RAM, GPU, VRAM capacity
            resource_rn = self._resource_scorer.score(
                node, workload, cluster_state, is_current_node=(node.name in curr_set)
            )

            # Mobility term M_n: If active traffic exists, use traffic share / lambda;
            # fall back to active in-flight request distribution if lambda has scraper lag.
            node_lambda = mobility_snapshot.node_arrival_rates_lambda.get(node.name, 0.0)
            if node_lambda == 0.0:
                for k, v in mobility_snapshot.node_arrival_rates_lambda.items():
                    if node.matches_gnb(k):
                        node_lambda = v
                        break

            if total_lambda > 0.0:
                mobility_mn = mobility_snapshot.traffic_shares.get(node.name, 0.0)
                if mobility_mn == 0.0:
                    for k, v in mobility_snapshot.traffic_shares.items():
                        if node.matches_gnb(k):
                            mobility_mn = v
                            break
                if mobility_mn == 0.0 and total_lambda > 0.0:
                    mobility_mn = node_lambda / total_lambda
            else:
                # Cold start or zero lambda: check if active in-flight exists across nodes
                total_inflight = sum(slo_snapshot.node_active_inflight.values())
                if total_inflight > 0:
                    node_inflight = slo_snapshot.node_active_inflight.get(node.name, 0)
                    mobility_mn = node_inflight / float(total_inflight)
                else:
                    mobility_mn = 0.0

            # If an explicit serving gNodeB association is requested on the workload,
            # prioritize the matching node.
            explicit_gnb_match = bool(
                workload.associated_gnb_id and node.matches_gnb(workload.associated_gnb_id)
            )
            if explicit_gnb_match and mobility_mn == 0.0:
                mobility_mn = 1.0

            # In 5G MEC, core-5g is the central datacenter, NOT an edge site.
            # Edge nodes (gnb-2, gnb-3) are co-located with gNodeBs and take precedence.
            # core-5g should NEVER get sticky affinity bonus over edge nodes.
            is_core = (node.name == "core-5g" or (getattr(node, "labels", None) and node.labels.get("site") == "core"))
            affinity_bonus = (
                0.15 if not is_core else 0.0
            ) if node.name in curr_set else 0.0
            if explicit_gnb_match:
                affinity_bonus += 0.35

            # Combined score: Resource freeness (R_n) + Mobility locality (M_n) + affinity
            score = (self._resource_weight * resource_rn) + (self._mobility_weight * mobility_mn) + affinity_bonus
            node_scores.append((node, score, resource_rn, mobility_mn))

        # Sort descending by score
        node_scores.sort(key=lambda item: item[1], reverse=True)

        # Placement Retention & Anti-Flapping:
        # 1. If scaling UP: Retain current healthy nodes, add highest-scoring new nodes up to target_replicas.
        # 2. If scaling DOWN: Retain highest-scoring subset of current nodes, mark worst for descheduling.
        # 3. If NONE: Retain current healthy nodes to prevent disruptive pod destruction during steady-state
        #    (unless an explicit serving gNodeB handover target is specified via workload.associated_gnb_id).
        # 4. If cold start (no current nodes): Choose top-scoring nodes.
        has_explicit_gnb = bool(workload.associated_gnb_id) and any(
            n.matches_gnb(workload.associated_gnb_id) for n in gpu_nodes
        )
        allow_single_replica_handover = (
            has_explicit_gnb
            or (self._max_replicas == 1 and total_lambda > 0.0)
        )
        if curr_set:
            valid_curr = [node_name for node_name in (current_nodes or []) if any(n.name == node_name for n in gpu_nodes)]
            if (
                scale_direction == "NONE"
                and len(valid_curr) == target_replicas
                and not allow_single_replica_handover
            ):
                if target_replicas >= 2 and total_lambda > 0.0:
                    edge_curr = [n for n in valid_curr if not (n == "core-5g" or n.startswith("core"))]
                    chosen_nodes = list(edge_curr)
                    for item in node_scores:
                        if len(chosen_nodes) >= target_replicas:
                            break
                        if item[0].name not in chosen_nodes:
                            chosen_nodes.append(item[0].name)
                else:
                    chosen_nodes = valid_curr
            elif scale_direction == "NONE" and allow_single_replica_handover:
                chosen_nodes = [item[0].name for item in node_scores[:target_replicas]]
            elif scale_direction == "DOWN":
                valid_curr_sorted = sorted(
                    valid_curr,
                    key=lambda name: next((s for n, s, _, _ in node_scores if n.name == name), 0.0),
                    reverse=True,
                )
                chosen_nodes = valid_curr_sorted[:target_replicas]
            else:  # UP or pending/stabilizing
                if allow_single_replica_handover:
                    chosen_nodes = [item[0].name for item in node_scores[:target_replicas]]
                else:
                    # Retain current edge nodes to prevent flapping, but do not force retention
                    # of core-5g over higher-scoring edge candidates when scaling out.
                    edge_curr = [n for n in valid_curr if not (n == "core-5g" or n.startswith("core"))]
                    chosen_nodes = list(edge_curr)
                    for item in node_scores:
                        if len(chosen_nodes) >= target_replicas:
                            break
                        if item[0].name not in chosen_nodes:
                            chosen_nodes.append(item[0].name)
        else:
            chosen_nodes = [item[0].name for item in node_scores[:target_replicas]]

        node_scores_dict = {n.name: round(s, 3) for n, s, _, _ in node_scores}

        # Descheduler candidate selection: pods on nodes not retained in chosen_nodes
        # sorted ascending by score (worst node first).
        # MUST ONLY mark for descheduling when new target replicas are ready (make-before-break)!
        if pending_replicas > 0 or current_replicas < target_replicas:
            deschedule_candidates = []
        else:
            deschedule_candidates = sorted(
                [name for name in (current_nodes or []) if name not in chosen_nodes],
                key=lambda name: node_scores_dict.get(name, 0.0),
            )

        placement_breakdown = ", ".join(
            f"{n.name}(Score={s:.2f}, R={r:.2f}, M={m:.2f})"
            for n, s, r, m in node_scores
        )
        placement_reason = (
            f"Selected nodes {chosen_nodes} based on headroom feasibility & locality: {placement_breakdown}."
        )
        if deschedule_candidates:
            placement_reason += f" [DESCHEDULER] Marked worst-scoring node(s) {deschedule_candidates} for eviction."

        # Build detailed diagnostic breakdown for verbose UI reporting
        node_breakdowns: dict[str, dict[str, Any]] = {}
        for n, s, r, m in node_scores:
            is_curr = n.name in curr_set
            dim_scores = self._resource_scorer.compute_dimension_scores(
                n, workload, cluster_state, is_current_node=is_curr
            )
            node_lambda = mobility_snapshot.node_arrival_rates_lambda.get(n.name, 0.0)
            if node_lambda == 0.0:
                for k, v in mobility_snapshot.node_arrival_rates_lambda.items():
                    if n.matches_gnb(k):
                        node_lambda = v
                        break
            aff_bonus = 0.15 if is_curr else 0.0
            node_breakdowns[n.name] = {
                "capacity": n.capacity.to_dict(),
                "telemetry_used": n.used.to_dict(),
                "is_current_host": is_curr,
                "dimension_headroom": {k: round(v, 3) for k, v in dim_scores.items()},
                "resource_score": round(r, 3),
                "w_res_contribution": round(self._resource_weight * r, 3),
                "mobility_score": round(m, 3),
                "mobility_lambda": round(node_lambda, 2),
                "w_mob_contribution": round(self._mobility_weight * m, 3),
                "affinity_bonus": round(aff_bonus, 3),
                "total_score": round(s, 3),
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
            estimated_mu_rps=self._mu_hat_rps,
            node_scores=node_scores_dict,
            deschedule_nodes=deschedule_candidates,
            metrics={
                "p90_ms": p90,
                "active_metric": active_metric,
                "rtt_p90_ms": rtt_p90,
                "ttft_p90_ms": ttft_p90,
                "slo_target_ms": self._slo_target_ms,
                "ratio": ratio,
                "mu_hat_rps": round(self._mu_hat_rps, 2),
                "mu_hat_tokens": round(self._mu_hat_tokens_sec, 1),
                "inflight_total": inflight,
                "inflight_per_replica": round(inflight_per_replica, 1),
                "n_knee_per_replica": round(n_knee_per_replica, 1),
                "total_lambda": round(total_lambda, 2),
                "chosen_nodes": chosen_nodes,
                "node_breakdowns": node_breakdowns,
                "resource_weight": self._resource_weight,
                "mobility_weight": self._mobility_weight,
                "workload_requests": workload.requests.to_dict(),
            },
        )

