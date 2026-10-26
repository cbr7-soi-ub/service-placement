import requests

PROM_URL = "http://10.34.211.140:30990"  # Placement Prometheus NodePort

METRIC_RULES = {
    "cpu_used": "node:cpu_cores:used",
    "cpu_total": "node:cpu_cores:total",
    "ram_used_gb": "node:memory_gb:used",
    "ram_total_gb": "node:memory_gb:total",
    "gpu_util": "node:gpu_utilization:percent",
    "vram_used_gb": "node:vram_gb:used",
    "vram_total_gb": "node:vram_gb:total",
}


def get_node_metric(recording_rule: str) -> dict[str, float]:
    """Queries a recording rule and returns a mapping of node_name -> value."""
    try:
        resp = requests.get(
            f"{PROM_URL}/api/v1/query",
            params={"query": recording_rule},
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "success":
            print(f"[WARN] Query failed for '{recording_rule}': {data.get('error')}")
            return {}

        results = data.get("data", {}).get("result", [])
        metric_by_node = {}

        for r in results:
            # Fallback between 'node', 'instance', or 'kubernetes_node' labels
            node_name = (
                r["metric"].get("node")
                or r["metric"].get("instance")
                or r["metric"].get("kubernetes_node")
                or "unknown"
            )
            try:
                metric_by_node[node_name] = float(r["value"][1])
            except (ValueError, TypeError, IndexError):
                continue

        return metric_by_node

    except requests.RequestException as exc:
        print(f"[ERROR] Failed to query '{recording_rule}': {exc}")
        return {}


def main():
    # 1. Fetch all telemetry metrics
    raw_data = {key: get_node_metric(rule) for key, rule in METRIC_RULES.items()}

    # 2. Get union of all unique node names across all metrics
    all_nodes = sorted(
        set(
            node
            for metric_dict in raw_data.values()
            for node in metric_dict.keys()
            if node != "unknown"
        )
    )

    if not all_nodes:
        print("No metrics returned. Check Prometheus URL and recording rules.")
        return

    # 3. Print Tabular Overview
    print("\n" + "=" * 90)
    print(f"{'CLUSTER NODE TELEMETRY OVERVIEW':^90}")
    print("=" * 90)
    header = f"{'Node':<20} | {'CPU (Cores)':<15} | {'RAM (GB)':<18} | {'GPU %':<8} | {'VRAM (GB)':<16}"
    print(header)
    print("-" * 90)

    for node in all_nodes:
        cpu_u = raw_data["cpu_used"].get(node)
        cpu_t = raw_data["cpu_total"].get(node)
        ram_u = raw_data["ram_used_gb"].get(node)
        ram_t = raw_data["ram_total_gb"].get(node)
        gpu_u = raw_data["gpu_util"].get(node)
        vram_u = raw_data["vram_used_gb"].get(node)
        vram_t = raw_data["vram_total_gb"].get(node)

        cpu_str = (
            f"{cpu_u:.1f}/{cpu_t:.1f} ({cpu_u/cpu_t*100:.0f}%)"
            if cpu_u is not None and cpu_t
            else "N/A"
        )
        ram_str = (
            f"{ram_u:.1f}/{ram_t:.1f} ({ram_u/ram_t*100:.0f}%)"
            if ram_u is not None and ram_t
            else "N/A"
        )
        gpu_str = f"{gpu_u:.1f}%" if gpu_u is not None else "-"
        vram_str = (
            f"{vram_u:.1f}/{vram_t:.1f} GB"
            if vram_u is not None and vram_t
            else "-"
        )

        print(
            f"{node:<20} | {cpu_str:<15} | {ram_str:<18} | {gpu_str:<8} | {vram_str:<16}"
        )

    print("-" * 90)

    # 4. Print Detailed Per-Node Breakdown (Ready for Placement Controller consumption)
    print("\n" + "=" * 90)
    print(f"{'DETAILED PER-NODE BREAKDOWN':^90}")
    print("=" * 90)

    for node in all_nodes:
        cpu_u = raw_data["cpu_used"].get(node)
        cpu_t = raw_data["cpu_total"].get(node)
        ram_u = raw_data["ram_used_gb"].get(node)
        ram_t = raw_data["ram_total_gb"].get(node)
        gpu_u = raw_data["gpu_util"].get(node)
        vram_u = raw_data["vram_used_gb"].get(node)
        vram_t = raw_data["vram_total_gb"].get(node)

        print(f"\n[Node: {node}]")
        if cpu_u is not None and cpu_t:
            print(
                f"  • CPU Cores : {cpu_u:.2f} used / {cpu_t:.1f} total ({(cpu_u / cpu_t) * 100:.1f}%)"
            )
        else:
            print("  • CPU Cores : N/A")

        if ram_u is not None and ram_t:
            print(
                f"  • RAM       : {ram_u:.2f} GB used / {ram_t:.2f} GB total ({(ram_u / ram_t) * 100:.1f}%)"
            )
        else:
            print("  • RAM       : N/A")

        if gpu_u is not None:
            print(f"  • GPU Util  : {gpu_u:.1f}%")
        else:
            print("  • GPU Util  : N/A (CPU-only node)")

        if vram_u is not None and vram_t:
            print(
                f"  • VRAM      : {vram_u:.2f} GB used / {vram_t:.2f} GB total ({(vram_u / vram_t) * 100:.1f}%)"
            )
        else:
            print("  • VRAM      : N/A (CPU-only node)")

    # 5. Print Serving gNodeB Origin & UE Mobility Overview (15s Sliding Window)
    gnb_rules = {
        "window15s": "gnb:requests:window15s",
        "lambda": "gnb:request_rate:lambda",
        "active": "gnb:requests:active",
        "share": "gnb:mobility:share",
    }
    gnb_data = {}
    for k, rule in gnb_rules.items():
        try:
            resp = requests.get(f"{PROM_URL}/api/v1/query", params={"query": rule}, timeout=5)
            if resp.status_code == 200:
                res = resp.json().get("data", {}).get("result", [])
                gnb_data[k] = {
                    r["metric"].get("gnb", "unknown"): float(r["value"][1])
                    for r in res
                    if "value" in r and len(r["value"]) > 1
                }
        except Exception:
            gnb_data[k] = {}

    all_gnbs = sorted(set(g for m in gnb_data.values() for g in m.keys() if g != "unknown"))
    if all_gnbs:
        print("\n" + "=" * 90)
        print(f"{'SERVING gNodeB ORIGIN & UE MOBILITY OVERVIEW (15s Window Average)':^90}")
        print("=" * 90)
        header_gnb = f"{'gNodeB':<12} | {'15s Requests':<16} | {'Arrival Rate λ (req/s)':<24} | {'Active In-Flight':<18} | {'Mobility Share':<14}"
        print(header_gnb)
        print("-" * 90)
        for g in all_gnbs:
            w15 = gnb_data["window15s"].get(g, 0.0)
            lam = gnb_data["lambda"].get(g, 0.0)
            if w15 == 0.0 and lam > 0.0:
                w15 = round(lam * 15.0)
            act = int(gnb_data["active"].get(g, 0.0))
            sh = gnb_data["share"].get(g, 0.0) * 100.0
            print(f"{g:<12} | {w15:>14.0f} | {lam:>22.2f} | {act:>16} | {sh:>12.1f}%")
        print("-" * 90)


if __name__ == "__main__":
    main()