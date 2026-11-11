# 5G MEC: Mobility Traffic Ratio & SLO Evaluation Guide

> **Current autoscaling execution:** Use the [unified vLLM autoscaling runbook](runbooks/RUNBOOK_UNIFIED_EXECUTION.md). KEDA v2.21.0 is installed; apply its waiting-queue ScaledObject only for the KEDA baseline arm, with no concurrent Python replica writer.
>
> **Latest completed experiment record:** [2026-11-08 handoff](runbooks/2026_11_06_EXPERIMENT_HANDOFF.md). Historical statuses in older plans are not live state; verify cluster and campaign state before acting.
>
> New traces require `success`/`stream_valid`, not HTTP 200 alone. `completion_tokens` comes from server usage; `itl_*` compatibility fields are content-chunk gaps, not token ITL. Use `scripts/overnight_plot.py --results-dir results/<campaign>` for overnight-format traces. The historical unattended campaign supervisor is not an authorized campaign launcher.
>
> **Grouped historical graphs:** [22 curated figures](results/overnight_20261104T155730Z_grouped/README.md); rebuild only when reproducing that archived campaign.

## Exact ordered UE schedules

`test/unified_benchmark_runner.py --phase-schedule TOTAL:GNB2:GNB3,...`
executes integer UE allocations in order and records each as a distinct phase.
With `--auto-switch-ues`, owned UEs are assigned by those exact counts rather
than rounded percentages. For example, use
`2:1:1,8:4:4,16:8:8,32:16:16,50:25:25,32:16:16,16:8:8,8:4:4,2:1:1`
for the balanced ramp, or
`16:14:2,16:12:4,16:10:6,16:8:8,16:6:10,16:4:12,16:2:14`
for seven-phase mobility. `--cooldown` controls the wait between scheduled
phases; set it explicitly for reproducible runs.

For completed matched KEDA/adaptive summaries, generate a
phase-indexed pilot comparison with
`python3 test/scripts/plot_keda_adaptive_pilot.py --baseline BASELINE.csv --proposed PROPOSED.csv --output NEW.svg [--sequence U1,U2,...]`.
The script validates the ordered workload sequence (auto-detected from baseline if omitted)
and refuses to overwrite existing SVG or PNG output. A fixed-order pair is exploratory,
not an independent-replication estimate.

For paired TTFT P50/P90 and Ready-pod placement, run
`python3 test/scripts/plot_autoscaler_ttft_placement.py --baseline BASELINE_DIR --proposed PROPOSED_DIR --out-dir NEW_DIR [--sequence U1,U2,...]`.
The stacked placement bars report the arithmetic mean Ready-pod count per node
across each phase's inventory samples; samples can miss short transitions.
## Worker outcomes and adaptive parameters

New `worker.json` terminal records retain the child's raw `returncode` and an explicit
`terminal_reason`: `natural_exit`, `child_signal`, `stop_request`, `restore_request`,
`deadline`, or `signal`. `worker_signal` identifies an observed supervisor signal;
`termination_signal` records the last signal sent to the child process group.
A stop marker alone never makes a crashed child successful. A `stop.request`
must be JSON containing the exact `worker.json` identity (PID, start ticks and
boot ID); missing, malformed or stale identities are ignored. An intentional
`stop_request` is completed only after the worker observes a live child and sends
termination, with a zero or expected termination-signal exit, subject to the
client cleanup gate below. Deadline, restoration, and supervisor-signal stops are
interruptions; unexpected child exit codes remain failures. These semantics
apply to new worker records, not historical metadata.

Client workers verify owned UE lifecycle journals against local process identities,
routing tables, rules and addresses. After an abnormal runner exit, the worker
attempts journal- and identity-checked recovery under the subscriber lock before
verifying cleanup; ambiguous or legacy journals fail closed.
Recovery also removes exact UERANSIM source rules for journaled UE IPs, including
registration timeouts before route-intent entries exist; ambiguous rules fail closed.
Normal owned cleanup inspects each recorded routing table before deleting exact
owned rules and routes. A route already removed with its TUN is not deleted
again; ambiguous occupants, failed deletions, or surviving entries fail closed.
UE sessions are registered serially, waiting for each owned TUN before launching
the next; a 300 ms post-TUN gap avoids overlapping UERANSIM interface setup.
An abnormal exit or unverifiable cleanup still marks the worker failed. This does not establish
complete campaign rollback. A remote spawn writes exclusive durable launch intent before
starting the worker; if its outcome is unknown, inspect the existing attempt
instead of launching it again. The launch intent also freezes a same-boot monotonic
deadline before detachment;
the worker stops at the earlier of that deadline and the wall-clock deadline,
and refuses to start if the original monotonic deadline has expired or belongs
to another boot. This is not an autonomous Deployment rollback guard.
Controller workers may receive `--deployment-journal ABSOLUTE_PATH` together
with `--kube-context CONTEXT`. These are passed as
`CONTROLLER_DEPLOYMENT_JOURNAL` and `CONTROLLER_KUBE_CONTEXT` to the controller.
The armed controller worker accepts `--scaling-only` only with
`--role controller --policy adaptive`; it passes replica-only actuation to the
controller. Client workers accept `--phase-schedule` with exact
`total:gnb2:gnb3` entries. An armed `--policy keda_observer --kube-context
CONTEXT` controller worker watches KEDA ownership and serving health without
mutating Kubernetes. For a journaled Python controller, `--health-owner python`
starts the same read-only ownership/health watchdog; an early watchdog exit
stops and fails that worker. These workers do not themselves coordinate KEDA
handoffs, network-delay rollback, or an autonomous campaign.
On the controller/rollback host, `scripts/ramp_journal.py --capture CAPTURE
--capture-sha256 SHA256 --journal ABSOLUTE_PATH` initializes the new journal
read-only and requires its live UID and initial spec to match the pinned capture
and approved snapshot. It uses the capture's context and controller kubeconfig
resolution. Preserve the journal and lock even after an error; a mismatch or
uncertain initialization does not authorize a launch. These commands do not
authorize or supervise a campaign.
`ramp_supervisor.py launch-monitor RUN CONDITION
ROLE DEADLINE [HEARTBEAT_TIMEOUT]` starts a detached, host-local monitor of an
already running worker; it never launches a worker or replaces a missing one.
It records heartbeat, identity and terminal status and requests a graceful stop
on a stale heartbeat or deadline. A request does not establish that the worker,
UEs or descendants have drained. Monitor results alone are not experiment gates.
For collection, capture `artifact-manifest RUN CONDITION ROLE DEADLINE` on the
source after the worker and monitor stop, rsync the condition directory, capture
the manifest again, and run `verify-collection BEFORE_JSON AFTER_JSON LOCAL_DIR`
on the destination. Both source manifests and every local hash must match.
The supervisor's campaign command remains blocked; `rehearse` is a harmless
local fixture, not a production campaign. `scripts/cross_host_guard.py launch
DIRECTORY PLAN` launches an independently monitored cross-host coordinator.
For a workstation-origin guard, both hosts in the plan are remote: the client
entry has `"sudo": true` and an absolute, previously nonexistent `"guard_path"`
on the NUC; omit `"local"` (or set it false). The controller entry and the
rollback's `remote_host` point to core. Install the same `test/scripts` files
on all three machines. The workstation must have noninteractive SSH to each
host and `sudo -n python3` permission on the NUC; the NUC needs no SSH to core.
The lease path's existing parent must be a private, trusted NUC directory
writable by root. Use a new attempt directory and lease path for every launch;
never delete or reuse uncertain evidence. Synchronize clocks: a source heartbeat
more than five seconds old or more than two seconds in the future is rejected.

For example, edit the following plan with the actual absolute paths, condition,
future Unix deadlines, captured Deployment SHA-256 and initialized journal:

```json
{
  "condition": "arm_b_attempt_01", "deadline": 2000000000,
  "drain_grace_seconds": 300,
  "hosts": [
    {"host": "nuc", "role": "client", "run": "/runs/arm_b_01",
     "script": "/repo/test/scripts/ramp_supervisor.py", "sudo": true,
     "guard_path": "/runs/arm_b_01/guard-lease.json"},
    {"host": "core", "role": "controller", "run": "/runs/arm_b_01",
     "script": "/repo/test/scripts/ramp_supervisor.py"}
  ],
  "rollback": {
    "capture": "/runs/arm_b_01/deployment-capture.json",
    "capture_sha256": "REPLACE_WITH_CAPTURE_SHA256",
    "journal": "/runs/arm_b_01/deployment-journal.json",
    "deadline": 2000000600, "remote_host": "core",
    "remote_script": "/repo/test/scripts/ramp_rollback.py",
    "remote_coordinator": "/runs/arm_b_01/drain-evidence.json",
    "remote_result": "/runs/arm_b_01/rollback-result.json"
  }
}
```

On the workstation run `python3 test/scripts/cross_host_guard.py launch
/runs/arm_b_01_guard /path/to/plan.json`. Configure the armed NUC client with
`--cross-host-guard /runs/arm_b_01/guard-lease.json` and the exact same
condition and deadline; check both workstation `guard.json` and the NUC lease
are `armed` before allowing work. The lease binds the workstation guard and
coordinator identities to a live NUC relay identity and expires on lost SSH or
stale heartbeat. Workstation PIDs are never interpreted as NUC PIDs. Existing
local-client plans may continue to use the local `guard.json` directly.
The relay trusts the workstation's SSH account and the protected lease path;
it is not protection against a compromised host, privileged user, or loss of
both monitors. A full zero-workload crash/drain exercise requires an isolated,
explicitly approved worker and Kubernetes fixture with disposable capture and
journal; the normal client starts a benchmark and a prearmed monitor alone
does not establish a verified drain. This exercise can trigger rollback; never
point it at production evidence or unapproved resources. Do not run a workload
when the result or rollback ownership is uncertain.
After a coordinator crash, the guard requests identity-checked stops and may
perform one host-monitor rescue followed by a single guarded rollback if both
drains are verified. Unknown outcomes remain blocked and are never retried.
Rollback rollout verification can use the remaining recovery deadline rather
than a 60-second limit; reserve enough time for model startup and KEDA restore.
The optional KEDA restore stage recreates a captured ScaledObject only after
verified worker drain and Deployment restoration, using a one-shot create.
These components do not cover the entire setup, network-delay cleanup, or an
unattended multi-arm campaign. Do not treat them as a campaign launcher.
`network-preflight OUTPUT --max-clock-bound-ms LIMIT` records read-only network
inventory and clock evidence and exits nonzero when the network gate is blocked.
It does not prove active UE attribution or establish campaign readiness.

When the client host cannot SSH to core, pod inventory can instead be
collected by a workstation with independently verified, noninteractive SSH
access and pinned SSH host keys for both hosts. This is an alternative to
`--resource-kubectl-host`, not a second inventory source. Synchronize the
workstation and client clocks first: a snapshot more than two seconds in the
future or 30 seconds old on the client is rejected. The timestamp is taken
before the core query, so query and transfer time count against that limit.

On the workstation, choose a new client directory under an existing parent
and a fresh identity for this attempt, and run the publisher for the full
condition (including phase collection):

```bash
ID="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
NUC_DIR="/absolute/client/path/inventory-$ID"
DEADLINE="<future Unix deadline>"
python3 test/scripts/workstation_inventory.py \
  --core member@CORE --nuc member@NUC --directory "$NUC_DIR" \
  --id "$ID" --deadline "$DEADLINE"
```

Keep this process running in a supervised workstation terminal and retain its
output. It creates the directory exclusively, with mode 0700, and refuses to
reuse an existing path; it writes only its own atomic `inventory.json` there.
The NUC worker (including its sudo context) must be able to read that path.
Wait for a `Published snapshot` line before launching the worker. Pass the
same path and identity to the client `overnight_remote.py spawn` invocation:

```text
--resource-inventory-file /absolute/client/path/inventory-IDENTITY/inventory.json
--resource-inventory-id IDENTITY
```

Substitute the actual values of `NUC_DIR` and `ID`; do not pass
`--resource-kubectl-host` simultaneously. The identity binds snapshots to
this attempt, not to a cryptographically authenticated producer; protect the
private directory and trust the workstation and NUC accounts. A missing,
malformed, mismatched, stale, or future snapshot fails the resource gate and
never falls back to another source. Publisher SSH, kubectl, or write errors
stop publishing; investigate and preserve the attempt rather than assuming
inventory remains valid. Publisher termination or transport loss makes the
last snapshot stale automatically. These snapshots do not replace the other
campaign readiness and coverage gates.

`scripts/ramp_campaign_preflight.py launch --run NEW_DIRECTORY --plan PLAN.json`
detaches a **read-only assessment**, not a campaign launcher. The plan requires
`context` (explicit Kubernetes context) and `deadline` (future Unix seconds
within one hour); `max_clock_bound_ms` is optional and requests a positive
clock-bound diagnostic. The new directory contains frozen intent, launch
identity, `assessment.json`, the network report when requested and collected,
and the approved Deployment capture when available. Inspect an unfinished
assessment rather than retrying it. Deadline expiration or failure to capture
the approved Deployment is blocking; network attribution is diagnostic only.
The assessment remains blocked pending an end-to-end campaign and verified
recovery path. It starts neither workers nor rollback.

`scripts/ramp_cross_host.py launch NEW_DIRECTORY PLAN.json` detaches a
coordinator. The plan has `condition`, `deadline` (worker Unix deadline),
`drain_grace_seconds`, and two `hosts` entries (`host`, `role`, `run`,
`script`), one each for `client` and `controller`. Each script is the absolute
path to `ramp_supervisor.py`. A host entry may set `"local": true` to inspect
its worker locally instead of SSH.
The client entry may set `"sudo": true` to run identity-checked status and
stop commands with `sudo -n` when the UE monitor and worker are root-owned.
The coordinator must still have independently verified noninteractive SSH and
sudo access for the entire drain period. Workers must use
`overnight_remote.py spawn --armed` with the same condition, role and
deadline; the controller must also use the initialized deployment journal and
explicit context described above. No unknown spawn or stop may be retried.
An optional `rollback` object contains absolute `capture` and `journal` paths,
the pinned lowercase `capture_sha256`, and an absolute Unix `deadline` later
than the worker deadline plus drain grace. After both monitors prove owned
workers and UEs drained, the coordinator invokes the one-shot journal-locked
rollback, which can patch only the approved services Deployment under UID,
resource-version and last-owned-spec preconditions. `coordinator.json` is
immutable drain evidence; `workflow.json` reports the combined outcome, and
`rollback.json` records the one-shot result when attempted. Missing terminal
evidence, a dead coordinator, an unverified drain, a pending journal or an
indeterminate patch is a blocker requiring inspection, not permission to retry.
The coordinator does not modify Open5GS.

When the coordinator runs on the client host, the rollback object additionally
requires `remote_host`, `remote_script`, `remote_coordinator`, and
`remote_result`: the controller host, an absolute rollback script, a fresh
absolute path for pinned coordinator evidence, and a fresh result path. An
optional absolute `remote_python` selects the interpreter. For a KEDA arm,
use `keda_rollback.py`, the virtualenv interpreter, and the pre-captured
`keda_uid`; the helper verifies drain and KEDA ownership, deletes the
ScaledObject with UID/resourceVersion preconditions, adopts only replica drift
into the Deployment journal, and restores the captured spec. Its one-shot
handoff record is preserved on failure. Evidence transfer is exclusive and
hash-checked; a failed or uncertain remote operation is never retried
automatically. Synthetic cross-host drain and rollback and a local fake-API
KEDA handoff exercise passed; the full campaign, network shaping, and health
monitor still require end-to-end integration and live verification.

An optional remote rollback intent may also supply `restart_script`,
`restart_journal`, and `restart_context` for the `coordinator_restart.py`
journal. After verified serving rollback, the coordinator restores the captured
LMCache coordinator spec with UID/resourceVersion/spec preconditions; a pending
or failed restore remains unverified and is never retried automatically.

Adaptive `initial_mu_rps`, `n_knee_per_replica`, and `n_safe_per_replica` must be
finite and positive, with `n_safe_per_replica <= n_knee_per_replica`. The safe
queue threshold controls proactive scaling; the knee also sets the online
capacity estimator's concurrency saturation gate (`max(15, 2 * knee)` per ready
replica). Parameter validity does not establish experimental calibration validity.
Single-replica active-traffic relocation remains enabled when `max_replicas=1`;
idle placement stays sticky, and pending replacements must not trigger eviction.

For concurrency-only scaling, pass `--policy concurrency --concurrency-n-safe N` to the controller. `N` is the independently measured safe outstanding request count (vLLM running plus waiting) per Ready replica at the frozen joint SLO; it is not the vLLM `--max-num-seqs` scheduler cap. Missing, incomplete or stale demand telemetry holds the current allocation. Calibrate `N` from measured SLO-compliant load and confirm it independently before using it for scale-up.

## Network preflight

`network_gate.collect_network_gate(output, max_clock_bound_ms=...)` writes a new
exclusive JSON artifact with read-only host routes, addresses, UPF pod identity,
routes and counters, and workstation-relative SSH clock intervals. The chosen
limit is the maximum pairwise offset, including the workstation, not an RTT;
use a predeclared experiment-specific limit and capture evidence before and
after each condition. Intervals assume the remote clock does not step during
each exchange, and do not establish stability between samples. The diagnostic
does not start UEs, capture packets or modify Open5GS.

The gate deliberately returns `ready: false`: route inventory is not proof of
the actual N3/N6 packet path, active UE mappings and phase-wide collection must
be validated, and namespace TCP retransmits are not interface-attributed.
Do not use a passing clock bound or aggregate interface counters as evidence
that the campaign's network instrumentation requirements are satisfied.

The client worker accepts `--max-clock-bound-ms LIMIT` and passes it to the
benchmark runner. When specified, the runner saves exclusive before/after
network-gate artifacts and records their combined result and counter failures
or resets in the phase checkpoint. Incomplete network/clock attribution is
reported but does not invalidate the phase; it cannot support detailed path or
interface-attributed retransmission claims. An interrupted phase may lack its
after artifact.

The benchmark runner's `--resource-coverage` enables a read-only, fail-closed
resource gate. It records generator `/proc` and filesystem samples and
Prometheus serving-node samples at phase start, periodically, generation end
and drain in `resources_*.jsonl`. CPU cores, RAM, GPU cores and VRAM use the
controller's recording rules; node disk I/O, filesystem capacity and network
receive/transmit use node-exporter counters. Each observed serving pod must
have an identity and node, and every serving node must have these series.
Missing required data, collection errors, counter decreases or gaps over three
five-second intervals invalidate the phase. Start coverage is checked before
request workers launch. The phase checkpoint records the result; interrupted
or missing boundary records are not valid coverage. GPU data is node/device
scoped, not pod-attributed; pod filesystem and PVC metrics and detailed
network path attribution are not prerequisites. This gate does not authorize
a live experiment or establish clock synchronization.

The 2026-11-05 read-only preflight artifact
`results/network_preflight_20261105_established_ssh.json` recorded a worst
pairwise clock-offset bound of 82.14 ms using a **diagnostic** 100 ms limit,
not a frozen campaign acceptance criterion. At that observation, the NUC had
no UE TUN; the edge UPF pods exposed `eth0` and, respectively, `ogstun2s`
and `ogstun3s`. Their route tables associate the latter with the 10.63.x and
10.64.x UE subnets. Node routing and overlay interfaces must be rechecked
against actual serving and UE paths for each condition. The earlier
`results/network_preflight_20261105.json` used the whole SSH connection
interval and includes a timed-out core address read; neither observation
establishes phase-wide coverage.

The N3 user plane is encapsulated rather than an ordinary end-to-end TCP
interface: endpoint TCP retransmit events alone do not identify the eventual
GTP-U/overlay egress device. No independently validated device correlation
or payload-free packet-level method is supplied; namespace retransmit totals
remain aggregate evidence only.

## Directory Structure

```text
test/
├── run-multi-ue.sh                         # Owned UERANSIM lifecycle and policy routing
├── unified_benchmark_runner.py             # Current UE workload and request telemetry
├── runbooks/
│   ├── RUNBOOK_UNIFIED_EXECUTION.md        # Canonical KEDA baseline vs. Python policy workflow
│   └── 2026_11_06_EXPERIMENT_HANDOFF.md    # Completed experiment evidence and prior decisions
├── scripts/                                # Current campaign, safety, mobility and analysis tools
│   ├── legacy_plotters/                    # Historical result reproduction only
│   └── legacy_tests/                       # Earlier tests/load tools; verify usage before cleanup
└── results/                                # Preserved experiment artifacts
```

---

The remaining sections preserve the historical static single-replica mobility test description. They are not current execution instructions; use the canonical runbook above.

---

## 1. Experimental Architecture & Traffic Flow

The testbed cluster topology:
- **`gnb-2`** (Edge Site 1, Node IP: `10.34.211.196`): **Host of the single vLLM pod**. UPF UE subnet: `10.63.1.0/24`.
- **`gnb-3`** (Edge Site 2, Node IP: `10.34.210.3`): Remote Edge Cell (no local vLLM pod). UPF UE subnet: `10.64.1.0/24`.
- **`core-5g`** (5G Core & Kubernetes Master, IP: `10.34.211.140`): Open5GS Control Plane (AMF, SMF, UDR, NRF).

The vLLM inference engine is exposed via a **Kubernetes NodePort service on port `30090`**:
- Target URL for **ALL UEs** by default:
  `http://10.34.211.196:30090/v1/chat/completions`

### End-to-End Path Differences:
1. **Traffic from gnb-2 UEs** (IP `10.63.1.x` on `uesimtun*` connected to gnb-2):
   - Ingresses through `gnb-2`'s UPF locally on node `gnb-2`.
   - Reaches the local vLLM container on `gnb-2` directly.
   - Zero cross-edge WAN traversal; minimal latency (~1,200–1,500 ms).
2. **Traffic from gnb-3 UEs** (IP `10.64.1.x` on `uesimtun*` connected to gnb-3):
   - Ingresses through `gnb-3`'s UPF on node `gnb-3`.
   - Must traverse the edge-to-edge routed network (`gnb-3` $\to$ `gnb-2`) to reach `10.34.211.196:30090`.
   - Incurs network serialization delay, cross-edge hops, and packet queueing.
   - As traffic shifts to `gnb-3` ($t_3 = 80\%$ on gnb-3, $t_4 = 90\%$ on gnb-3), cross-edge congestion elevates P90 latency and triggers SLO breaches (> 3,000 ms).

```text
  Phase t1 (80% gnb-2 : 20% gnb-3)  ===> 80% Local (Fast),  20% Remote Cross-Edge
  Phase t2 (50% gnb-2 : 50% gnb-3)  ===> 50% Local,         50% Remote Cross-Edge
  Phase t3 (20% gnb-2 : 80% gnb-3)  ===> 20% Local,         80% Remote Cross-Edge (Latency Rises)
  Phase t4 (10% gnb-2 : 90% gnb-3)  ===> 10% Local,         90% Remote Cross-Edge (SLO Violations!)
```

---

## 2. Deploying the Single Static Replica on `gnb-2`

A single pinned manifest is provided in the repository:
```bash
kubectl apply -f /home/member/5g-placement-controller/manifests/vllm-single-replica-gnb2.yaml
```

Verify that the vLLM pod is running on `gnb-2`:
```bash
kubectl get pods -n services -l app=vllm-edge-inference -o wide
```
*Expected Output:*
```text
NAME                                   READY   STATUS    IP              NODE    
vllm-edge-inference-5bb58bbf75-76knm   2/2     Running   172.16.20.117   gnb-2   
```

Verify the endpoint accepts completions:
```bash
curl -s http://10.34.211.196:30090/v1/models
```

---

## 3. Running UERANSIM Multi-UE on the Laptop

Use the dedicated script `test/run-multi-ue.sh` to spawn and manage real multi-UE 5G connections on your laptop.

### Fixed IMSI & Static IP Reservation Scheme (50 UEs)
All 50 subscribers are provisioned directly in Open5GS with reserved static IPs:
- **IMSI Range**: `imsi-001015000000001` to `imsi-001015000000050`
- **Key / OPC / AMF**: `465B5CE8B199B49FAA5F0A2EE238A6BC` / `E8ED289DEBA952E4283B54E88E6183CA` / `8000`
- **IP Formula**: `IP = 100 + UE_INDEX`
  - When attached to **`gnb-2`** (`embb.gnb2.testbed`): Static IP `10.63.1.<100+i>` (`10.63.1.101`–`10.63.1.150`)
  - When attached to **`gnb-3`** (`embb.gnb3.testbed`): Static IP `10.64.1.<100+i>` (`10.64.1.101`–`10.64.1.150`)
  - When attached to **`core`** (`embb.testbed`): Static IP `172.16.45.<100+i>` (`172.16.45.101`–`172.16.45.150`)

To re-provision or verify the database at any time from `core-5g`:
```bash
python3 test/scripts/legacy_tests/provision_open5gs_ues.py
```

### Prerequisites on Laptop:
- Linux OS with root/sudo access (required for TUN device creation).
- UERANSIM compiled (`build/nr-ue`).
- Laptop IP has network connectivity to `10.34.211.196` and `10.34.210.3`.

### Commands:
For campaign runs, use the benchmark runner's `--auto-switch-ues` with a
root worker and `--auto-detect-tuns`; do not use the legacy commands below.
The runner refuses existing `nr-ue` processes or conflicting subscriber
addresses, serializes cooperating campaigns with a host lock, records its
processes and route intents under the attempt output, and removes only its
own rules and routes plus the exact UERANSIM source rule for each owned TUN.
It verifies that those source rules are gone; it never globally deletes TUNs
or flushes route tables.
The fixed subscriber pool must also be reserved against non-cooperating
launchers. An abrupt kill or host failure can interrupt cleanup; inspect the
retained lifecycle journal and verify cleanup before another attempt. A clean
shutdown is not evidence of network-instrumentation or campaign validity.


#### A. Start Multi-UE with a Specific Split:
```bash
# Launch 20 UEs with an 80:20 split (16 UEs on gnb-2, 4 UEs on gnb-3):
sudo ./run-multi-ue.sh start 20 --split 80:20

# Launch explicit counts per site (e.g. 16 on gnb-2 and 4 on gnb-3):
sudo ./run-multi-ue.sh start --gnb2 16 --gnb3 4
```

#### B. Configure Linux Policy Routing (Required for Data Plane & nr-binder):
To ensure that traffic from each UE's static IP (`10.63.1.x` and `10.64.1.x`) is directed into its corresponding `uesimtun*` interface instead of the laptop's default Wi-Fi interface (`wlp1s0`), policy routing must be active:
```bash
# Automatically sets up dedicated routing tables & ip rules for all active uesimtun devices:
sudo ./run-multi-ue.sh setup-routes
```
*(Note: `run-multi-ue.sh start` automatically executes `setup-routes` upon launching UEs).*

#### C. Verify 5G Data Plane & nr-binder Connectivity:
Use the dedicated connectivity verification tool to verify that all spawned UEs can reach the vLLM server:
```bash
./test_ue_connectivity.sh
```
*Sample Output:*
```text
Discovered 20 active uesimtun interface(s):
  INTERFACE   UE IP           SITE     POLICY ROUTE   PING GW      HTTP STATUS    
  ----------- --------------- -------- -------------- ------------ ---------------
  uesimtun0   10.63.1.101     gnb-2    YES            PASS         200 OK ✓       
  uesimtun1   10.63.1.102     gnb-2    YES            PASS         200 OK ✓       
  ...
  uesimtun16  10.64.1.117     gnb-3    YES            PASS         200 OK ✓       
  ...
  uesimtun19  10.64.1.120     gnb-3    YES            PASS         200 OK ✓       
```

#### D. Check Active UEs & TUN Interfaces:
```bash
sudo ./run-multi-ue.sh status
```
*Sample Output:*
```text
=================================================================
   UERANSIM MULTI-UE STATUS                                      
=================================================================
Tracked UE Instances:
  PID      IMSI               SITE     APN                  STATE    CONFIG                   
  12345    imsi-001015000000001 gnb-2    embb.gnb2.testbed    RUNNING  ue-1-001015000000001-gnb2.yaml
  12346    imsi-001015000000017 gnb-3    embb.gnb3.testbed    RUNNING  ue-17-001015000000017-gnb3.yaml

Active 'uesimtun*' Network Interfaces:
  - uesimtun0: 10.63.1.101/24  [gnb-2 (Edge Site 1 - Local vLLM)]
  - uesimtun1: 10.64.1.117/24  [gnb-3 (Edge Site 2 - Cross-Edge)]
=================================================================
```

#### C. Run the Automated 4-Phase Mobility Lifecycle:
```bash
# Automatically steps through t1 (80:20) -> t2 (50:50) -> t3 (20:80) -> t4 (10:90):
sudo ./run-multi-ue.sh mobility 20 60
```

#### D. Stop All UEs:
```bash
sudo ./run-multi-ue.sh stop
```

---

## 4. Running the Mobility Load Test (Using All 20 Spawned UEs)

### Understanding `nr-binder` vs. Multi-UE Concurrent Testing
- In UERANSIM, `nr-binder <UE_IP> <cmd>` uses `LD_PRELOAD=libdevbnd.so` to intercept `socket()` and `connect()` calls, binding the **entire process** to a single `<UE_IP>`. It is ideal for single-UE tools (such as `curl`, `iperf3`, or a single client).
- In multi-UE load testing (`mobility_load_test.py`), we have **20 simultaneous UEs** across `gnb-2` and `gnb-3`. Wrapping Python with `nr-binder <UE_IP>` would force all 20 workers to share that single UE IP!
- Instead, `mobility_load_test.py` implements **native per-worker socket binding**:
  - Each worker $i$ gets its own `aiohttp.ClientSession` and `TCPConnector`.
  - The connector binds each socket directly to that specific UE's static IP (`local_addr=(ue_ip, 0)`) and interface (`SO_BINDTODEVICE(uesimtunX)`).
  - Combined with the policy routes configured by `run-multi-ue.sh setup-routes`, **all 20 `uesimtun0`..`uesimtun19` interfaces and 5G PDU sessions are exercised simultaneously and independently**.

---

### Execution Options:

#### Approach 1: Fully Automated Phase Switching (Recommended)
Before each mobility split phase ($t_1 \to t_4$), this automatically calls `run-multi-ue.sh start 20 --split <ratio>` so the physical UERANSIM UEs re-attach to match each phase's exact ratio (80:20 $\to$ 50:50 $\to$ 20:80 $\to$ 10:90):
```bash
sudo ./run-hypothesis-test.sh static "20" 60 --auto-switch-ues
```

#### Approach 2: Pre-Spawned Max Pool (Zero Downtime Between Phases)
Spawn 20 UEs on `gnb-2` and 20 UEs on `gnb-3` upfront. The load generator will dynamically activate the required number of workers per site in each phase without needing any UERANSIM restarts:
```bash
# 1. Spawn 20 UEs on gnb-2 and 20 UEs on gnb-3:
sudo ./run-multi-ue.sh start --gnb2 20 --gnb3 20

# 2. Run the load test:
./run-hypothesis-test.sh static "20" 60
```

#### Approach 3: Immediate Run with Currently Active UEs
If you already spawned 20 UEs with `start 20 --split 80:20` (16 on gnb-2, 4 on gnb-3), you can run Phase $t_1$ directly:
```bash
# Verify policy routes first:
sudo ./run-multi-ue.sh setup-routes

# Run the test:
./run-hypothesis-test.sh static "20" 60
```

#### Direct Python Invocation:
```bash
python3 mobility_load_test.py \
  --mode static \
  --workloads 20 \
  --phase-duration 60 \
  --slo-threshold-ms 3000.0 \
  --auto-switch-ues
```

---

## 5. Advanced Configuration & Load Harness Capabilities

The load generator (`mobility_load_test.py`) includes advanced traffic shaping, health monitoring, path latency probing, and metric telemetry:

### 1. Breaking Lockstep & Realistic Traffic Shaping
- `--think-time-dist {none,exp,uniform}`: Think-time distribution between consecutive requests per worker. Default is `none` (maintaining 10 ms gap for backward compatibility). `exp` samples exponentially with the given mean; `uniform` samples in `[0, 2 * mean]`.
- `--think-time-mean-ms <float>`: Mean think time in milliseconds (default: `0.0`).
- `--start-jitter-ms <float>`: Maximum random start delay in milliseconds uniformly distributed across workers to prevent synthetic synchronized burst arrivals at $t=0$ (default: `0.0`).
- `--output-len-range MIN:MAX`: Dynamically sample completion token output lengths uniformly in `[MIN, MAX]` for each request (sets `max_tokens = min_tokens = sampled_tokens`). Prevents identical inference completion times across workers.

### 2. TTFT (Time-to-First-Token) SLO Evaluation
- `--ttft-slo-ms <float>`: Target Time-to-First-Token threshold in milliseconds. When specified, reports overall `ttft_slo_violation_pct` as well as per-origin violations (`gnb2_ttft_slo_violation_pct` and `gnb3_ttft_slo_violation_pct`).

### 3. Pre-Phase UE Health Checking, Auto-Recovery & Prewarm
- `--health-check` (default: ON) / `--no-health-check`: Issues `GET <base>/v1/models` across each candidate UE TUN before starting phase load generation.
- `--health-retries <int>`: Retries per TUN before declaring a UE unreachable (default: `5`, with 2.0 s backoff and 3.0 s timeout).
- `--restart-on-unreachable` (default: ON) / `--no-restart-on-unreachable`: If any dead TUN interface is detected during the health check, automatically triggers a clean restart of the UERANSIM UEs via `run-multi-ue.sh` to recover the stalled TUN interface before continuing.
- `--max-ue-restarts <int>`: Maximum automatic restart recovery attempts per phase (default: `2`).
- `--fail-on-unreachable`: If specified and all recovery retries fail, halts the benchmark. By default, any remaining unreachable TUNs are logged in a warning table, dropped from the active pool, and worker concurrency is balanced across remaining healthy interfaces.
- `--prewarm` (default: ON) / `--no-prewarm`: Issues one non-recorded 1-token completion request across every active worker TUN before the phase timer starts, ensuring TCP connections and vLLM KV-caches are primed.

### 4. Network-Path Latency Probes
- `--probe-count <int>`: Number of sequential lightweight `GET /v1/models` probe requests sent per TUN before phase load generation (default: `10`, `0` disables).
- Probe samples are logged to `probes_<mode>_<ts>.jsonl` in the output directory.
- Aggregated phase metrics include `gnb2_probe_p50_ms`, `gnb2_probe_p90_ms`, `gnb3_probe_p50_ms`, and `gnb3_probe_p90_ms`.

### 5. Server-Side vLLM Prometheus Telemetry
- `--vllm-metrics-url <url>`: Target Prometheus metrics endpoint (e.g., `http://10.34.211.196:30090/metrics`).
- Scrapes metrics immediately before and after each phase load window. Computes rate deltas to decompose:
  - `server_ttft_mean_ms` (`vllm:time_to_first_token_seconds`)
  - `server_queue_mean_ms` (`vllm:request_queue_time_seconds`)
  - `server_e2e_mean_ms` (`vllm:e2e_request_latency_seconds`)
  - `server_itl_mean_ms` (`vllm:inter_token_latency_seconds` with fallback to `vllm:time_per_output_token_seconds`)

### 6. Run Labelling & Result Isolation
- `--network-label <str>`: Label identifying network medium (e.g., `lan`, `wifi`, `5g-direct`; default: `unknown`).
- `--run-name <str>`: Experiment run identifier (e.g. `run_20_lan_01`). When set, all outputs (CSV, JSON, JSONL traces, probes, plots) are saved inside `<output-dir>/<run-name>/` with a fresh CSV generated for that specific run.

Example LAN Run Command:
```bash
./run-hypothesis-test.sh static "20" 60 \
  --auto-switch-ues \
  --network-label lan \
  --run-name run_20_3 \
  --think-time-dist exp \
  --think-time-mean-ms 500 \
  --output-len-range 64:128 \
  --ttft-slo-ms 500
```

---

## 6. Output Schemas & Artifacts

### A. Probes Trace Schema (`probes_<mode>_<ts>.jsonl`)
Each line represents an individual HTTP probe sent through a specific UE interface:

| Field | Type | Description |
|---|---|---|
| `phase` | string | Mobility phase (`t1`, `t2`, `t3`, `t4`) |
| `split_str` | string | Traffic ratio split (e.g., `80:20`, `50:50`, `20:80`, `10:90`) |
| `workload_ue` | integer | Total configured concurrent UE workload |
| `target_gnb` | string | Target cell origin (`gnb-2` or `gnb-3`) |
| `ue_ip` | string | Bound source IP address of the UE interface |
| `iface` | string | Local network interface name (e.g. `uesimtun0`) |
| `probe_idx` | integer | Sequential probe sequence index (0 to N-1) |
| `ok` | boolean | Probe outcome (`true` on HTTP 200, `false` otherwise) |
| `latency_ms` | float | Round-trip request latency in milliseconds |
| `error_msg` | string | Error description if `ok` is `false`, otherwise empty |
| `timestamp` | float | Unix epoch timestamp of probe completion |

### B. Raw Request Trace Schema (`requests_<mode>_<ts>.jsonl`)
Per-request SSE streaming records contain the following fields:
- `req_id`, `workload_ue`, `phase`, `split_str`, `mode`, `target_gnb`, `ue_ip`
- `start_time`, `end_time`, `http_status`, `ttft_ms`, `rtt_ms`, `envoy_upstream_ms`
- `tokens_produced`, `tokens_per_sec`, `backend_server`, `upf_site`, `is_warmup`, `slo_violated`, `error_msg`
- `think_time_ms`: Sleep duration in milliseconds applied before/after this request
- `max_tokens_req`: Max output tokens requested for this completion
- `origin_iface`: Local TUN interface name used to route the request

### C. Phase Summary CSV Schema (`hypothesis_summary.csv`)
The CSV summary retains all 19 standard columns for compatibility and appends new metrics:
1. Standard Columns: `mode`, `workload_ue`, `phase`, `split_str`, `total_count`, `success_count`, `failed_count`, `duration_s`, `rate_rps`, `rate_tok_per_sec`, `rtt_mean`, `rtt_p50`, `rtt_p90`, `rtt_p99`, `ttft_p90`, `slo_violations`, `slo_violation_pct`, `gnb2_requests`, `gnb3_requests`
2. Origin Breakdowns: `gnb2_success`, `gnb2_failed`, `gnb2_rtt_p50`, `gnb2_rtt_p90`, `gnb2_rtt_p99`, `gnb2_ttft_p50`, `gnb2_ttft_p90`, `gnb2_slo_violation_pct`, `gnb2_unique_ues`, `gnb3_success`, `gnb3_failed`, `gnb3_rtt_p50`, `gnb3_rtt_p90`, `gnb3_rtt_p99`, `gnb3_ttft_p50`, `gnb3_ttft_p90`, `gnb3_slo_violation_pct`, `gnb3_unique_ues`
3. TTFT SLO Violations: `ttft_slo_violation_pct`, `gnb2_ttft_slo_violation_pct`, `gnb3_ttft_slo_violation_pct`
4. Health Checking: `gnb2_unreachable_ues`, `gnb3_unreachable_ues`, `unreachable_ue_ips` (semicolon-separated)
5. Probes: `gnb2_probe_p50_ms`, `gnb2_probe_p90_ms`, `gnb3_probe_p50_ms`, `gnb3_probe_p90_ms`
6. Server Metrics: `server_ttft_mean_ms`, `server_queue_mean_ms`, `server_e2e_mean_ms`, `server_itl_mean_ms`
7. Metadata: `network_label`, `run_name`

---

## 7. Visualizing & Plotting the Hypothesis

`run-hypothesis-test.sh` automatically runs the plotter upon test completion. You can also re-plot at any time:

```bash
python3 test/scripts/legacy_plotters/plot_hypothesis.py \
  --results results/mobility_hypothesis/hypothesis_summary.csv \
  --output results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png
```

If `--run-name` was specified during the test, point directly to the run folder:
```bash
python3 test/scripts/legacy_plotters/plot_hypothesis.py \
  --results results/mobility_hypothesis/run_20_3/hypothesis_summary.csv \
  --output results/mobility_hypothesis/run_20_3/end_to_end_p90_slo_mobility_split.png
```

### Chart Layout:
- **Top Panel**: End-to-End P90 Response Time (ms) curve plotted against the red dashed **Target SLO threshold (3,000 ms)**.
- **Bottom Panel**: SLO Violation Rate (%) bar chart showing violation rates climbing from 0% at $t_1$ up to 25–40% at $t_4$ under high workload.
- The high-resolution (300 DPI) publication figure is saved to:
  `test/results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png` (or inside the run subfolder).

### Compute vs. Propagation Delay Breakdown (`plot_run3_run4_compute_vs_propagation.py`)

To analyze LAN runs (Run 3 and Run 4) and demonstrate how GPU computation overwhelms network propagation delay:

```bash
python3 test/scripts/legacy_plotters/plot_run3_run4_compute_vs_propagation.py
```

This generates 3 focused, publication-ready figures in `results/mobility_hypothesis/consultation_1/`:
1. `01_overall_response_time.png` (Overall RTT across `t1`–`t4` for Run 3 & Run 4)
2. `02_per_gnb_response_time.png` (Per-gNB RTT across `t1`–`t4` in a 2x2 grid)
3. `03_response_time_breakdown.png` (Latency budget: 99.45% GPU compute vs. 0.55% network transit)
