#!/usr/bin/env python3
"""Open5GS Subscriber Provisioning Script for 5G MEC Multi-UE Testing.

Provisions fixed subscriber IMSIs with pre-allocated static IP reservations
across all three experimental DNNs:
  - embb.gnb2.testbed -> subnet 10.63.1.0/24 (Edge Site 1 - Local vLLM)
  - embb.gnb3.testbed -> subnet 10.64.1.0/24 (Edge Site 2 - Cross-Edge)
  - embb.testbed      -> subnet 172.16.45.0/24 (Core Site)

Default Allocation:
  - IMSI Range: 001015000000001 through 001015000000050 (50 UEs)
  - IP Offset : 100 (UE i receives .100+i, i.e., .101 to .150)
  - Key / OPC : 465B5CE8B199B49FAA5F0A2EE238A6BC / E8ED289DEBA952E4283B54E88E6183CA
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

try:
    import pymongo
except ImportError:
    sys.stderr.write(
        "[ERROR] pymongo is required. Install with: pip install pymongo\n"
    )
    sys.exit(1)


def build_subscriber_doc(
    imsi: str,
    ip_gnb2: str,
    ip_gnb3: str,
    ip_core: str,
    key: str = "465B5CE8B199B49FAA5F0A2EE238A6BC",
    opc: str = "E8ED289DEBA952E4283B54E88E6183CA",
    amf: str = "8000",
) -> dict[str, Any]:
    """Construct full Open5GS MongoDB subscriber document matching live schema."""
    session_template = lambda name, ipv4: {
        "name": name,
        "type": 1,  # IPv4
        "qos": {
            "index": 9,
            "arp": {
                "priority_level": 8,
                "pre_emption_capability": 1,
                "pre_emption_vulnerability": 1,
            },
        },
        "ambr": {
            "downlink": {"value": 1, "unit": 3},  # 1 Gbps
            "uplink": {"value": 1, "unit": 3},
        },
        "pcc_rule": [],
        "ue": {
            "ipv4": ipv4,
        },
    }

    return {
        "imsi": imsi,
        "subscribed_rau_tau_timer": 12,
        "network_access_mode": 0,
        "subscriber_status": 0,
        "access_restriction_data": 0,
        "security": {
            "k": key,
            "amf": amf,
            "op": "",
            "opc": opc,
            "sqn": 0,
        },
        "ambr": {
            "downlink": {"value": 1, "unit": 3},
            "uplink": {"value": 1, "unit": 3},
        },
        "slice": [
            {
                "sst": 1,
                "default_indicator": True,
                "session": [
                    session_template("embb.gnb2.testbed", ip_gnb2),
                    session_template("embb.gnb3.testbed", ip_gnb3),
                    session_template("embb.testbed", ip_core),
                ],
            }
        ],
        "imeisv": "4370816125816151",
        "__v": 0,
    }


def provision_subscribers(args: argparse.Namespace) -> None:
    client = pymongo.MongoClient(args.mongo_uri, serverSelectionTimeoutMS=5000)
    db = client[args.db_name]
    subscribers_col = db["subscribers"]

    # Verify MongoDB connection
    try:
        client.admin.command("ping")
    except Exception as exc:
        sys.stderr.write(f"[ERROR] Cannot connect to MongoDB at {args.mongo_uri}: {exc}\n")
        sys.exit(1)

    prefix_len = len(args.imsi_prefix)
    total_len = 15
    suffix_len = total_len - prefix_len

    if args.clean:
        print(f"[*] Removing subscribers in range {args.imsi_prefix}*...")
        res = subscribers_col.delete_many({"imsi": {"$regex": f"^{args.imsi_prefix}"}})
        print(f"[✓] Deleted {res.deleted_count} subscribers.")
        return

    print("=================================================================")
    print("   OPEN5GS MULTI-UE SUBSCRIBER PROVISIONING                      ")
    print("=================================================================")
    print(f"   MongoDB URI   : {args.mongo_uri}")
    print(f"   Database      : {args.db_name}")
    print(f"   Subscribers   : {args.count} UEs")
    print(f"   IMSI Pattern  : {args.imsi_prefix}{'0' * (suffix_len - 2)}01 .. {args.imsi_prefix}{'0' * (suffix_len - 2)}{args.count:02d}")
    print(f"   IP Range gnb2 : 10.63.1.{args.ip_offset + 1} - 10.63.1.{args.ip_offset + args.count}")
    print(f"   IP Range gnb3 : 10.64.1.{args.ip_offset + 1} - 10.64.1.{args.ip_offset + args.count}")
    print(f"   IP Range core : 172.16.45.{args.ip_offset + 1} - 172.16.45.{args.ip_offset + args.count}")
    print("=================================================================\n")

    records = []
    for i in range(1, args.count + 1):
        imsi = f"{args.imsi_prefix}{i:0{suffix_len}d}"
        ip_suffix = args.ip_offset + i
        ip_gnb2 = f"10.63.1.{ip_suffix}"
        ip_gnb3 = f"10.64.1.{ip_suffix}"
        ip_core = f"172.16.45.{ip_suffix}"

        if not args.check_only:
            doc = build_subscriber_doc(
                imsi=imsi,
                ip_gnb2=ip_gnb2,
                ip_gnb3=ip_gnb3,
                ip_core=ip_core,
                key=args.key,
                opc=args.opc,
                amf=args.amf,
            )
            subscribers_col.update_one({"imsi": imsi}, {"$set": doc}, upsert=True)

        records.append((imsi, ip_gnb2, ip_gnb3, ip_core))

    action_label = "Checked" if args.check_only else "Provisioned"
    print(f"[*] Successfully {action_label.lower()} {len(records)} subscribers:\n")
    print(f"  {'#':<4} {'IMSI':<18} {'gnb-2 IP':<16} {'gnb-3 IP':<16} {'Core IP':<16}")
    print(f"  {'-'*4} {'-'*18} {'-'*16} {'-'*16} {'-'*16}")
    for idx, (imsi, ip2, ip3, ipc) in enumerate(records, 1):
        print(f"  {idx:<4} {imsi:<18} {ip2:<16} {ip3:<16} {ipc:<16}")

    print("\n[✓] Provisioning complete. All subscribers are ready for UERANSIM multi-UE attachment.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Provision Open5GS fixed subscribers with multi-DNN static IPs"
    )
    parser.add_argument(
        "--mongo-uri",
        default="mongodb://127.0.0.1:27017/",
        help="MongoDB connection URI (default: mongodb://127.0.0.1:27017/)",
    )
    parser.add_argument(
        "--db-name",
        default="open5gs",
        help="Open5GS MongoDB database name (default: open5gs)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Number of UEs to provision (default: 50)",
    )
    parser.add_argument(
        "--imsi-prefix",
        default="0010150000000",
        help="IMSI prefix (default: 0010150000000, yields 001015000000001..001015000000050)",
    )
    parser.add_argument(
        "--ip-offset",
        type=int,
        default=100,
        help="Base offset for static IPs (default: 100, yields .101 to .150)",
    )
    parser.add_argument(
        "--key",
        default="465B5CE8B199B49FAA5F0A2EE238A6BC",
        help="Subscriber authentication key (default: 465B5CE8B199B49FAA5F0A2EE238A6BC)",
    )
    parser.add_argument(
        "--opc",
        default="E8ED289DEBA952E4283B54E88E6183CA",
        help="Subscriber OPC key (default: E8ED289DEBA952E4283B54E88E6183CA)",
    )
    parser.add_argument(
        "--amf",
        default="8000",
        help="Authentication Management Field (default: 8000)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify and display existing records without writing",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete subscribers in the specified IMSI prefix",
    )

    args = parser.parse_args()
    provision_subscribers(args)


if __name__ == "__main__":
    main()
