"""Stub collector for upcoming 5G Core / AMF / Envoy UE mobility & traffic locality data."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MobilityMetricsSnapshot:
    """Placeholder data structure for dynamic lambda_n and gNodeB UE attachment state."""

    node_arrival_rates_lambda: dict[str, float] = field(default_factory=dict)
    gnb_attached_ues: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class MobilityCollector(MetricCollector[MobilityMetricsSnapshot]):
    """Stub collector for 5G Core (AMF/UPF) UE attachment and Envoy request arrival rates.

    Future Iteration Hook:
      Will scrape Open5GS AMF/UPF metrics (`fivegs_amffunction_*`, `fivegs_upffunction_upf_qosflows`,
      and Envoy per-site request rate `lambda_n`) to populate `TrafficLocalityScorer`.
    """

    @property
    def name(self) -> str:
        return "mobility-collector-stub"

    def collect(self) -> MobilityMetricsSnapshot:
        """Return an empty mobility snapshot until 5G Core UE mobility telemetry is enabled."""
        logger.debug("MobilityCollector stub invoked (no-op in current scope).")
        return MobilityMetricsSnapshot()

