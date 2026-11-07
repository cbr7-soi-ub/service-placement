"""Read-only, explicitly scoped Linux interface and TCP namespace counters."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any

_FIELDS = ("rx_bytes", "rx_packets", "rx_errors", "rx_dropped", "tx_bytes", "tx_packets", "tx_errors", "tx_dropped")
_INDEXES = (0, 1, 2, 3, 8, 9, 10, 11)


def _read(source: dict[str, Any], path: str) -> str:
    kind = source["kind"]
    if kind == "local":
        return Path(path).read_text()
    if kind == "ssh":
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", source["host"], "cat", path]
    elif kind in ("kubectl", "ssh_kubectl"):
        command = ["kubectl", "-n", source["kube_namespace"], "exec", source["pod"]]
        if source.get("container"):
            command += ["-c", source["container"]]
        command += ["--", "cat", path]
        if kind == "ssh_kubectl":
            command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                       source["host"], shlex.join(command)]
    else:
        raise ValueError(f"unsupported source kind: {kind}")
    return subprocess.run(command, text=True, capture_output=True, check=True, timeout=10).stdout


def _interfaces(text: str) -> dict[str, dict[str, int]]:
    result = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, values = line.rsplit(":", 1)
        values = values.split()
        if len(values) >= 16:
            result[name.strip()] = {field: int(values[index]) for field, index in zip(_FIELDS, _INDEXES)}
    return result


def _retransmits(text: str) -> int:
    lines = [line.split() for line in text.splitlines() if line.startswith("Tcp:")]
    if len(lines) != 2 or "RetransSegs" not in lines[0]:
        raise ValueError("Tcp RetransSegs unavailable")
    return int(lines[1][lines[0].index("RetransSegs")])


class NetworkCounterCollector:
    """Append raw snapshots; never infer per-interface TCP retransmissions."""

    def __init__(self, sources: list[dict[str, Any]], output: Path, context: dict[str, Any]):
        self.sources = sources
        self.output = output
        self.context = context
        self.previous: dict[tuple[str, str], dict[str, int]] = {}
        self.issues: list[dict[str, Any]] = []
        if not sources:
            self.issues.append({"error": "no network counter sources"})

    def _append(self, record: dict[str, Any], boundary: bool) -> None:
        if record.get("error") or record.get("discontinuity") or record.get("discontinuity_fields"):
            self.issues.append({key: record.get(key) for key in
                                ("event", "source", "scope", "interface", "error",
                                 "discontinuity", "discontinuity_fields")})
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**self.context, **record}) + "\n")
            stream.flush()
            if boundary:
                os.fsync(stream.fileno())

    def sample(self, event: str) -> None:
        boundary = event != "periodic"
        for source in self.sources:
            started = time.time()
            base = {"event": event, "source": source["name"], "namespace": source["namespace"],
                    "source_kind": source["kind"], "host": source.get("host"),
                    "kube_namespace": source.get("kube_namespace"), "pod": source.get("pod"),
                    "container": source.get("container"), "proc_root": source.get("proc_root", "/proc"),
                    "read_started_timestamp": started}
            proc = source.get("proc_root", "/proc").rstrip("/")
            try:
                rows = _interfaces(_read(source, proc + "/net/dev"))
                for iface in source["interfaces"]:
                    values = rows.get(iface)
                    key = (source["name"], iface)
                    previous = self.previous.get(key)
                    resets = [field for field in _FIELDS if previous is not None and values is not None
                              and values[field] < previous[field]]
                    if values is not None:
                        self.previous[key] = values
                    else:
                        self.previous.pop(key, None)
                    self._append({**base, "timestamp": time.time(), "scope": "interface",
                                  "interface": iface, "counters": values,
                                  "discontinuity_fields": resets,
                                  "continuity": "unknown" if previous is None or values is None else
                                                ("discontinuity" if resets else "no_decrease_observed"),
                                  "error": None if values is not None else "interface_not_found"}, boundary)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                for iface in source["interfaces"]:
                    self.previous.pop((source["name"], iface), None)
                self._append({**base, "timestamp": time.time(), "scope": "interface_source",
                              "interfaces": source["interfaces"],
                              "error": f"{type(exc).__name__}: {exc}"}, boundary)
            try:
                value = _retransmits(_read(source, proc + "/net/snmp"))
                key = (source["name"], "__namespace_tcp__")
                previous = self.previous.get(key)
                self.previous[key] = {"retrans_segs": value}
                self._append({**base, "timestamp": time.time(), "scope": "network_namespace_tcp",
                              "tcp_retrans_segs": value,
                              "discontinuity": previous is not None and value < previous["retrans_segs"],
                              "interface_attribution": None}, boundary)
            except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
                self.previous.pop((source["name"], "__namespace_tcp__"), None)
                self._append({**base, "timestamp": time.time(), "scope": "network_namespace_tcp",
                              "interface_attribution": None, "error": f"{type(exc).__name__}: {exc}"}, boundary)

    async def periodic(self, stop: asyncio.Event, interval: float = 5.0) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                await asyncio.to_thread(self.sample, "periodic")


def load_sources(path: Path) -> list[dict[str, Any]]:
    sources = json.loads(path.read_text())
    names = set()
    for source in sources:
        if not isinstance(source, dict) or not all(source.get(key) for key in ("name", "namespace", "kind", "interfaces")):
            raise ValueError("each network source needs name, namespace, kind and nonempty interfaces")
        if source["name"] in names or source["kind"] not in ("local", "ssh", "kubectl", "ssh_kubectl"):
            raise ValueError("duplicate name or unsupported network source kind")
        if not isinstance(source["interfaces"], list) or not all(isinstance(i, str) and i for i in source["interfaces"]):
            raise ValueError("interfaces must be a nonempty list of names")
        if source["kind"] in ("ssh", "ssh_kubectl") and (not source.get("host") or source["host"].startswith("-")):
            raise ValueError("ssh source requires a host that is not an option")
        if source["kind"] in ("kubectl", "ssh_kubectl") and not all(source.get(k) for k in ("kube_namespace", "pod")):
            raise ValueError("kubectl source requires kube_namespace and pod")
        if source.get("proc_root", "/proc") not in ("/proc", "/host/proc/1"):
            raise ValueError("proc_root must be /proc or /host/proc/1")
        names.add(source["name"])
    return sources
