"""Core domain models shared across Telemetry, Filtering, Scoring, and Orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


RESOURCE_KEYS: tuple[str, ...] = ("cpu", "ram", "gpu", "vram")


@dataclass(frozen=True)
class ResourceVector:
    """Four-dimensional resource vector K = {CPU, RAM, GPU, VRAM}.

    Attributes:
        cpu: CPU cores.
        ram: System memory in Gigabytes (GB).
        gpu: GPU compute units / CUDA cores.
        vram: GPU video memory in Gigabytes (GB).
    """

    cpu: float = 0.0
    ram: float = 0.0
    gpu: float = 0.0
    vram: float = 0.0

    def get(self, key: str) -> float:
        """Return value for resource dimension k in {'cpu', 'ram', 'gpu', 'vram'}."""
        if key not in RESOURCE_KEYS:
            raise KeyError(f"Unknown resource key '{key}'. Expected one of {RESOURCE_KEYS}.")
        return float(getattr(self, key))

    def meets_or_exceeds(self, requirement: ResourceVector) -> bool:
        """Check vector inequality: self >= requirement across all k in K."""
        return (
            self.cpu >= requirement.cpu
            and self.ram >= requirement.ram
            and self.gpu >= requirement.gpu
            and self.vram >= requirement.vram
        )

    def deficits_against(self, requirement: ResourceVector) -> dict[str, tuple[float, float]]:
        """Return dimensions where self < requirement as {k: (available, requested)}."""
        deficits: dict[str, tuple[float, float]] = {}
        for k in RESOURCE_KEYS:
            avail_val = self.get(k)
            req_val = requirement.get(k)
            if avail_val < req_val:
                deficits[k] = (avail_val, req_val)
        return deficits

    def to_dict(self) -> dict[str, float]:
        """Serialize resource vector to a dictionary."""
        return {
            "cpu": self.cpu,
            "ram": self.ram,
            "gpu": self.gpu,
            "vram": self.vram,
        }


@dataclass
class Node:
    """Represents a K3s MEC cluster node (RAN-MEC or CN-MEC) and its live telemetry.

    Attributes:
        name: Kubernetes node hostname (e.g. 'mec-ran-gnb1', 'mec-cn-core').
        tier: MEC architectural tier ('RAN-MEC' or 'CN-MEC').
        capacity: Total node hardware capacity vector C(n).
        used: Current resource usage vector U_current(n) (e.g. 30s moving average).
        labels: Kubernetes node labels.
        is_ready: Whether the node is Ready in K3s.
        propagation_latency_ms: Optional RTT/propagation latency for future LatencyFilter.
        ue_arrival_rate_lambda: Optional local UE request arrival rate for TrafficLocalityScorer.
        cached_kv_prefixes: Optional set of KV-cache prefix hashes for KV-aware rescheduling.
    """

    name: str
    capacity: ResourceVector
    used: ResourceVector
    tier: str = "RAN-MEC"
    labels: dict[str, str] = field(default_factory=dict)
    is_ready: bool = True
    # Future extensibility fields
    propagation_latency_ms: float | None = None
    ue_arrival_rate_lambda: float = 0.0
    cached_kv_prefixes: set[str] = field(default_factory=set)

    @property
    def available(self) -> ResourceVector:
        """Compute available resource capacity C_avail(n) = max(0, C(n) - U_current(n))."""
        return ResourceVector(
            cpu=max(0.0, self.capacity.cpu - self.used.cpu),
            ram=max(0.0, self.capacity.ram - self.used.ram),
            gpu=max(0.0, self.capacity.gpu - self.used.gpu),
            vram=max(0.0, self.capacity.vram - self.used.vram),
        )

    def matches_gnb(self, gnb_identifier: str) -> bool:
        """Check if this node corresponds to a given gNodeB identifier.

        Matches against:
          1. Exact match on node name or labels (e.g. 'site', 'kubernetes.io/hostname').
          2. Normalized alphanumeric name (e.g. 'gnb-3' matches 'gnb3', 'ran-mec-gnb-3').
          3. Numeric ID (e.g. '3' or 'gnb-3' matches 'gnb3').
        """
        if not gnb_identifier:
            return False
        raw_id = str(gnb_identifier).strip().lower()
        clean_id = raw_id.replace("-", "").replace("_", "")

        candidates = [self.name.lower()]
        for v in self.labels.values():
            candidates.append(str(v).lower())

        for cand in candidates:
            cand_clean = cand.replace("-", "").replace("_", "")
            if raw_id == cand or clean_id == cand_clean:
                return True
            if clean_id in cand_clean:
                return True
            if clean_id.isdigit() and f"gnb{clean_id}" in cand_clean:
                return True
            if cand_clean.isdigit() and f"gnb{cand_clean}" in clean_id:
                return True
        return False

    @property
    def cpu_utilization(self) -> float:
        """Compute CPU utilization ratio U_CPU(n) in [0.0, 1.0]."""
        if self.capacity.cpu <= 0.0:
            return 1.0
        return min(1.0, max(0.0, self.used.cpu / self.capacity.cpu))

    @property
    def ram_utilization(self) -> float:
        """Compute RAM utilization ratio U_RAM(n) in [0.0, 1.0]."""
        if self.capacity.ram <= 0.0:
            return 1.0
        return min(1.0, max(0.0, self.used.ram / self.capacity.ram))

    @property
    def gpu_utilization(self) -> float:
        """Compute GPU utilization ratio U_GPU(n) in [0.0, 1.0].

        Note: Returns 0.0 if the node has no GPU (capacity.gpu == 0); GPU-requiring
        workloads are filtered out by C_avail(n) >= R.
        """
        if self.capacity.gpu <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self.used.gpu / self.capacity.gpu))

    @property
    def vram_utilization(self) -> float:
        """Compute VRAM utilization ratio U_VRAM(n) in [0.0, 1.0]."""
        if self.capacity.vram <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self.used.vram / self.capacity.vram))

    def release_workload_usage(self, workload_requests: ResourceVector) -> Node:
        """Return a projected copy of this node with an already-hosted workload's demand discounted."""
        adjusted_used = ResourceVector(
            cpu=max(0.0, self.used.cpu - workload_requests.cpu),
            ram=max(0.0, self.used.ram - workload_requests.ram),
            gpu=max(0.0, self.used.gpu - workload_requests.gpu),
            vram=max(0.0, self.used.vram - workload_requests.vram),
        )
        return Node(
            name=self.name,
            capacity=self.capacity,
            used=adjusted_used,
            tier=self.tier,
            labels=dict(self.labels),
            is_ready=self.is_ready,
            propagation_latency_ms=self.propagation_latency_ms,
            ue_arrival_rate_lambda=self.ue_arrival_rate_lambda,
            cached_kv_prefixes=set(self.cached_kv_prefixes),
        )


@dataclass(frozen=True)
class Workload:
    """Represents a microservice/pod workload p to be placed on the MEC cluster.

    Attributes:
        name: Kubernetes Deployment or Pod name (e.g. 'vllm-edge-inference').
        namespace: Kubernetes namespace (e.g. 'services').
        requests: Resource demand vector R(p) = (R_cpu, R_ram, R_gpu, R_vram).
        current_node: Node currently hosting this workload, if any.
        target_kind: 'Deployment' (default) or 'Pod'.
        max_latency_ms: Optional propagation latency bound for future LatencyFilter.
        associated_gnb_id: Optional gNodeB identifier for future TrafficLocalityScorer.
        kv_session_id: Optional session/prefix identifier for future KV-cache affinity.
    """

    name: str
    requests: ResourceVector
    namespace: str = "services"
    current_node: str | None = None
    target_kind: str = "Deployment"
    # Future extensibility fields
    max_latency_ms: float | None = None
    associated_gnb_id: str | None = None
    kv_session_id: str | None = None


@dataclass
class ClusterState:
    """Global snapshot of the cluster state passed to Scorers.

    Computes C_k_max = max_{n in N} C_k(n) across ALL cluster nodes N prior to filtering,
    preventing normalization bias across heterogeneous RAN-MEC and CN-MEC nodes.
    """

    nodes: list[Node]
    max_capacity: ResourceVector
    slo_metrics: dict[str, Any] = field(default_factory=dict)
    mobility_metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_nodes(
        cls,
        nodes: list[Node],
        slo_metrics: dict[str, Any] | None = None,
        mobility_metrics: dict[str, Any] | None = None,
    ) -> ClusterState:
        """Build ClusterState and compute cluster-wide maximum capacity C_k_max."""
        if not nodes:
            max_cap = ResourceVector(0.0, 0.0, 0.0, 0.0)
        else:
            max_cap = ResourceVector(
                cpu=max((n.capacity.cpu for n in nodes), default=0.0),
                ram=max((n.capacity.ram for n in nodes), default=0.0),
                gpu=max((n.capacity.gpu for n in nodes), default=0.0),
                vram=max((n.capacity.vram for n in nodes), default=0.0),
            )
        return cls(
            nodes=list(nodes),
            max_capacity=max_cap,
            slo_metrics=slo_metrics or {},
            mobility_metrics=mobility_metrics or {},
        )


@dataclass(frozen=True)
class NodeEvaluation:
    """Detailed scoring record for a single feasible node n in N_f."""

    node: Node
    total_score: float
    scorer_breakdown: dict[str, float]


@dataclass(frozen=True)
class PlacementResult:
    """Structured output returned by DecisionPipeline.run()."""

    workload: Workload
    feasible: bool
    selected_node: Node | None
    selected_score: float | None
    feasible_evaluations: list[NodeEvaluation]
    rejected_nodes: dict[str, str]
    rescheduled: bool
    reason: str


class PlacementError(RuntimeError):
    """Raised when no feasible node N_f exists and strict mode is enabled."""

