"""Configuration settings and dataclasses for the Custom Placement Controller."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os


@dataclass(frozen=True)
class ResourceWeights:
    """Normalized weights (alpha_k) for Resource-Aware Headroom Scoring S_res(n, p).

    Default weights per specification:
      - alpha_vram = 0.40
      - alpha_gpu  = 0.30
      - alpha_cpu  = 0.15
      - alpha_ram  = 0.15
      Sum = 1.00
    """

    vram: float = 0.55
    gpu: float = 0.15
    cpu: float = 0.15
    ram: float = 0.15

    def __post_init__(self) -> None:
        total = self.vram + self.gpu + self.cpu + self.ram
        if not math.isclose(total, 1.0, rel_tol=1e-5):
            raise ValueError(
                f"ResourceWeights must sum to 1.0, got {total:.4f} "
                f"(vram={self.vram}, gpu={self.gpu}, cpu={self.cpu}, ram={self.ram})"
            )
        for name, val in (
            ("vram", self.vram),
            ("gpu", self.gpu),
            ("cpu", self.cpu),
            ("ram", self.ram),
        ):
            if val < 0.0:
                raise ValueError(f"Weight '{name}' must be non-negative, got {val}")

    def as_dict(self) -> dict[str, float]:
        """Return mapping of resource key k in K to weight alpha_k."""
        return {
            "cpu": self.cpu,
            "ram": self.ram,
            "gpu": self.gpu,
            "vram": self.vram,
        }


@dataclass(frozen=True)
class SaturationThresholds:
    """Node saturation guardrails (theta_crit) for hard-constraint filtering."""

    cpu_crit: float = 0.80
    gpu_crit: float = 0.80

    def __post_init__(self) -> None:
        if not (0.0 < self.cpu_crit <= 1.0):
            raise ValueError(f"cpu_crit must be in (0, 1], got {self.cpu_crit}")
        if not (0.0 < self.gpu_crit <= 1.0):
            raise ValueError(f"gpu_crit must be in (0, 1], got {self.gpu_crit}")


@dataclass(frozen=True)
class PrometheusSettings:
    """Prometheus telemetry configuration for 30s moving-average node queries."""

    base_url: str = field(
        default_factory=lambda: os.getenv("PROM_URL", "http://10.34.211.140:30990")
    )
    timeout_seconds: float = 5.0
    moving_average_window: str = "30s"
    default_cuda_cores_per_gpu: float = 4608.0  # RTX 5060 Ti default in testbed
    fallback_to_mock_on_error: bool = True


def _resolve_default_kubeconfig() -> str | None:
    """Resolve kubeconfig path, automatically checking K3s's /etc/rancher/k3s/k3s.yaml."""
    env_cfg = os.getenv("KUBECONFIG")
    if env_cfg:
        return env_cfg
    std_cfg = os.path.expanduser("~/.kube/config")
    if os.path.isfile(std_cfg):
        return std_cfg
    k3s_cfg = "/etc/rancher/k3s/k3s.yaml"
    if os.path.isfile(k3s_cfg):
        return k3s_cfg
    return None


def _resolve_default_manifest_path() -> str:
    """Resolve default vLLM Deployment manifest path across repository layouts."""
    env_path = os.getenv("VLLM_MANIFEST_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path
    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.abspath(os.path.join(base_dir, "../../vllm/02-vllm-lmcache-pod.yaml")),
        os.path.abspath(
            os.path.join(
                base_dir,
                "../../../open5gs/open5gs-k3s-calico/05-edge-apps/vllm/02-vllm-lmcache-pod.yaml",
            )
        ),
        os.path.abspath(
            os.path.join(
                base_dir,
                "../../open5gs/open5gs-k3s-calico/05-edge-apps/vllm/02-vllm-lmcache-pod.yaml",
            )
        ),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


@dataclass(frozen=True)
class KubernetesSettings:
    """Kubernetes / K3s API client settings for workload placement actuation."""

    in_cluster: bool = False
    kubeconfig_path: str | None = field(default_factory=_resolve_default_kubeconfig)
    kube_context: str | None = field(default_factory=lambda: os.getenv("CONTROLLER_KUBE_CONTEXT") or None)
    default_namespace: str = "services"
    node_selector_key: str = "kubernetes.io/hostname"
    default_replicas: int = 1
    manifest_path: str | None = field(default_factory=_resolve_default_manifest_path)
    dry_run: bool = False
    # When set, the campaign Deployment requires durable, fail-closed ownership.
    deployment_journal_path: str | None = field(
        default_factory=lambda: os.getenv("CONTROLLER_DEPLOYMENT_JOURNAL") or None
    )


@dataclass(frozen=True)
class LMCacheSettings:
    """LMCache & Mooncake P2P KV-Cache migration settings."""

    enabled: bool = True
    coordinator_url: str = field(
        default_factory=lambda: os.getenv(
            "LMCACHE_COORDINATOR_URL", "http://10.34.211.140:30930"
        )
    )
    registry_path: str | None = field(
        default_factory=lambda: os.getenv("LMCACHE_REGISTRY_PATH", None)
    )
    chunk_size: int = int(os.getenv("LMCACHE_CHUNK_SIZE", "128"))
    kv_bytes_per_token: int = 147456
    verify_timeout: float = 30.0
    cache_salt: str = ""
    world_size: int = 1
    fallback_on_failure: bool = True
    target_ready_timeout: float = 240.0
    p2p_bandwidth_bytes_per_sec: int = 50_000_000  # Conservative 50 MB/s over 1 GbE
    max_migration_bytes: int = 3 * 1024 * 1024 * 1024  # 3 GiB top-K transfer budget
    min_hold_seconds: int = 60
    max_hold_seconds: int = 300


@dataclass(frozen=True)
class ControllerSettings:
    """Top-level configuration bundle for the closed-loop placement controller."""

    prometheus: PrometheusSettings = field(default_factory=PrometheusSettings)
    weights: ResourceWeights = field(default_factory=ResourceWeights)
    thresholds: SaturationThresholds = field(default_factory=SaturationThresholds)
    kubernetes: KubernetesSettings = field(default_factory=KubernetesSettings)
    lmcache: LMCacheSettings = field(default_factory=LMCacheSettings)
    poll_interval_seconds: float = 15.0
    metric_mode: str = "ttft"  # "ttft" (E2E TTFT from UE Collector) or "rtt"
    # Hysteresis multiplier for rescheduling an already-placed workload
    reschedule_improvement_factor: float = 1.5
    # Scorer pipeline weights: 0.70 resource headroom, 0.30 UE mobility locality
    resource_scorer_weight: float = 0.70
    locality_scorer_weight: float = 0.30

