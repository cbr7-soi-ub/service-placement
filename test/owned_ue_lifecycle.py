"""Isolated, fail-closed UERANSIM lifecycle for benchmark workers.

Run the worker as root; this module never invokes sudo or the legacy global cleanup.
The fixed subscriber pool is exclusive: an existing nr-ue or matching address blocks
launch. State and logs are retained in the attempt directory for investigation.
"""
from __future__ import annotations

import fcntl
import math
import json
import os
from pathlib import Path
import re
import shutil
import select
import stat
import signal
import subprocess
import sys
import time

def _subscriber_lock():
    """Open the existing lock read-only, including under fs.protected_regular."""
    path = '/tmp/benchmark-owned-ue.lock'
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            fd = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise RuntimeError('subscriber lock is not a regular file')
    return os.fdopen(fd, 'r')



class OwnedUELifecycle:
    def __init__(self, state_dir: Path):
        if os.geteuid() != 0:
            raise RuntimeError("owned UE lifecycle requires a root worker")
        self.state_dir = state_dir
        state_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.lock = _subscriber_lock()
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError('another owned UE lifecycle holds the subscriber lock')
        self.processes = []
        self.routes = []
        self.tuns = ([], [])
        self.owned_ips = []
        self._record('created', launch_protocol='journal-before-exec-v1')

    def _record(self, event, **fields):
        with (self.state_dir / 'lifecycle.jsonl').open('a') as f:
            f.write(json.dumps({'event': event, 'timestamp': time.time(), **fields}) + '\n')
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def _ip(*args, timeout=10):
        return subprocess.check_output(['ip', '-j', *args], text=True, timeout=timeout)

    @staticmethod
    def _run(*args, timeout=10):
        try:
            subprocess.run(['ip', *args], check=True, capture_output=True, text=True, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or '').strip()
            raise RuntimeError(f"ip {' '.join(args)} failed (exit {exc.returncode}): {err}") from exc

    @staticmethod
    def _other_ues():
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if (entry / 'comm').read_text().strip() == 'nr-ue':
                    return True
            except (FileNotFoundError, ProcessLookupError):
                continue
        return False

    @staticmethod
    def _identity(pid):
        stat = Path(f'/proc/{pid}/stat').read_text()
        return (int(stat[stat.rfind(')') + 2:].split()[19]),
                Path('/proc/sys/kernel/random/boot_id').read_text().strip())

    def _binary(self):
        root = Path(__file__).resolve().parent
        candidates = [os.environ.get('UERANSIM_BIN'), str(root / 'build/nr-ue'),
                      '/home/member/5g-ai-edge/ueransim/build/nr-ue',
                      str(root / '../../5g-ai-edge/ueransim/build/nr-ue'),
                      str(root / '../Open5GS-Testbed/ueransim/build/nr-ue'),
                      '/home/member/Open5GS-Testbed/ueransim/build/nr-ue',
                      str(Path.home() / 'projects/lab/5g-ai-edge/ueransim/build/nr-ue'),
                      str(Path.home() / 'Open5GS-Testbed/ueransim/build/nr-ue'),
                      str(Path.home() / 'ueransim/build/nr-ue'), shutil.which('nr-ue')]
        for candidate in candidates:
            if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        raise RuntimeError('nr-ue binary not found; set UERANSIM_BIN')

    def switch(self, workload: int, split: str):
        parts = split.split(':')
        if len(parts) != 2 or any(not p.isdecimal() for p in parts):
            raise ValueError('invalid UE split')
        p2, p3 = map(int, parts)
        if p2 + p3 != 100:
            raise ValueError('invalid UE split')
        if p2 == 50 and workload % 2:
            raise ValueError('50:50 requires an even UE population')
        n2 = workload * p2 // 100
        return self.switch_counts(workload, n2, workload - n2)

    def switch_counts(self, workload: int, gnb2_ues: int, gnb3_ues: int):
        self.stop()
        if not 1 <= workload <= 50:
            raise ValueError('owned subscriber pool supports 1..50 UEs')
        if min(gnb2_ues, gnb3_ues) < 0 or gnb2_ues + gnb3_ues != workload:
            raise ValueError('exact UE allocations must be nonnegative and sum to workload')
        n2 = gnb2_ues
        if self._other_ues():
            raise RuntimeError('existing nr-ue process: subscriber ownership cannot be established')
        before = json.loads(self._ip('addr', 'show'))
        expected = {f'10.{63 if i <= n2 else 64}.1.{100+i}' for i in range(1, workload + 1)}
        occupied = {a.get('local') for link in before for a in link.get('addr_info', [])}
        if expected & occupied:
            raise RuntimeError('subscriber address already present on host')
        existing_names = {link['ifname'] for link in before}
        binary = self._binary()
        phase_dir = self.state_dir / f'phase-{time.time_ns()}'
        phase_dir.mkdir(mode=0o700)
        try:
            deadline = time.monotonic() + 35 + 2 * workload
            found = {}
            for i in range(1, workload + 1):
                site2 = i <= n2
                config = phase_dir / f'ue-{i}.yaml'
                config.write_text(_config(i, site2))
                config.chmod(0o600)
                # The child waits for an explicit byte before exec. If this worker
                # dies before its durable identity record, EOF prevents UE launch.
                with (phase_dir / f'ue-{i}.log').open('ab') as log:
                    proc = subprocess.Popen(
                        [sys.executable, str(Path(__file__).resolve()), '--exec-owned-ue',
                         binary, str(config)], stdin=subprocess.PIPE,
                        stdout=log, stderr=subprocess.STDOUT)
                self.processes.append(proc)
                start_ticks, boot_id = self._identity(proc.pid)
                ip = f'10.{63 if site2 else 64}.1.{100+i}'
                self._record('process_started', pid=proc.pid, start_ticks=start_ticks,
                             boot_id=boot_id, subscriber=i, config=str(config), ip=ip)
                self.owned_ips.append(ip)
                proc.stdin.write(b'1')
                proc.stdin.close()
                while True:
                    dead = [(idx + 1, p.pid, p.poll()) for idx, p in enumerate(self.processes) if p.poll() is not None]
                    if dead:
                        raise RuntimeError(f'owned nr-ue exited during registration: {dead}')
                    links = json.loads(self._ip('addr', 'show'))
                    observed = {}
                    for link in links:
                        for addr in link.get('addr_info', []):
                            owned_ip = addr.get('local')
                            if owned_ip in expected:
                                iface = link['ifname']
                                if (iface in existing_names or
                                        not iface.startswith('uesimtun') or
                                        owned_ip in observed):
                                    raise RuntimeError('ambiguous UE interface ownership')
                                observed[owned_ip] = iface
                    if len(set(observed.values())) != len(observed):
                        raise RuntimeError('ambiguous UE interface ownership')
                    if any(observed.get(owned_ip) != iface
                           for owned_ip, iface in found.items()):
                        raise RuntimeError('owned UE interface changed during registration')
                    if ip in observed:
                        found = observed
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('owned UE registration timed out')
                    time.sleep(.2)
                # UERANSIM TUN allocation is host-wide; serialize session setup.
                time.sleep(.3)
            if set(found) != expected:
                raise RuntimeError('owned UE registration incomplete')
            rules = json.loads(self._ip('rule', 'show'))
            routes = json.loads(self._ip('route', 'show', 'table', 'all'))
            used = {str(r.get('table')) for r in rules + routes if isinstance(r, dict) and r.get('table') is not None}
            available = (n for n in range(20000, 60000) if str(n) not in used)
            g2, g3 = [], []
            for i in range(1, workload + 1):
                ip = f'10.{63 if i <= n2 else 64}.1.{100+i}'
                iface = found[ip]
                table = next(available)
                # Journal intent before each mutation; no replace/flush and no global sysctls.
                self._record('route_intent', ip=ip, iface=iface, table=table)
                self._run('route', 'add', 'default', 'dev', iface, 'table', str(table))
                self.routes.append((ip, iface, table, False))
                self._run('rule', 'add', 'from', ip + '/32', 'table', str(table), 'priority', '1000')
                self.routes[-1] = (ip, iface, table, True)
                self._record('route_added', ip=ip, iface=iface, table=table)
                (g2 if i <= n2 else g3).append({'iface': iface, 'ip': ip})
            self.tuns = (g2, g3)
            self._record('ready', gnb2=g2, gnb3=g3)
            return self.tuns
        except BaseException:
            self.stop()
            raise

    def stop(self):
        errors = []
        routes = {table: (ip, iface) for ip, iface, table, _ in reversed(self.routes)}
        if routes:
            try:
                _recover_routes(routes)
            except Exception as exc:
                errors.append(str(exc))
        self.routes.clear()
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.processes.clear()
        if routes:
            try:
                owned_tables = {str(table) for table in routes}
                rules = json.loads(self._ip('-N', 'rule', 'show'))
                kernel_routes = json.loads(self._ip('-N', 'route', 'show', 'table', 'all'))
                if any(str(entry.get('table')) in owned_tables
                       for entry in rules + kernel_routes if isinstance(entry, dict)):
                    raise RuntimeError('owned UE table remains after cleanup')
            except Exception as exc:
                errors.append(str(exc))
        try:
            _remove_ueransim_rules_for_ips(self.owned_ips)
        except Exception as exc:
            errors.append(str(exc))
        self.owned_ips.clear()
        self.tuns = ([], [])
        self._record('stopped', errors=errors)
        if errors:
            raise RuntimeError('owned route cleanup failed: ' + '; '.join(errors))

    def close(self):
        try:
            self.stop()
        finally:
            self.lock.close()


def _recovery_records(journal):
    """Validate a complete journal before trusting any of its identities."""
    try:
        text = journal.read_text()
        if not text.endswith('\n'):
            raise ValueError('incomplete journal')
        records = [json.loads(line) for line in text.splitlines()]
        if (not records or not isinstance(records[0], dict) or
                records[0].get('event') != 'created' or
                records[0].get('launch_protocol') != 'journal-before-exec-v1'):
            raise ValueError('unsupported or missing launch protocol')
        processes, routes = [], {}
        for record in records[1:]:
            if not isinstance(record, dict):
                raise ValueError('invalid record')
            event = record.get('event')
            if event == 'stopped':
                if record.get('errors') != []:
                    raise ValueError('previous cleanup reported errors')
                processes, routes = [], {}
            elif event == 'process_started':
                pid, ticks, boot = record['pid'], record['start_ticks'], record['boot_id']
                ip = record['ip']
                if (type(pid) is not int or pid <= 0 or type(ticks) is not int or
                        ticks <= 0 or not isinstance(boot, str) or not boot or
                        not isinstance(ip, str) or
                        not re.fullmatch(r'10\.(63|64)\.1\.(10[1-9]|1[1-4][0-9]|150)', ip)):
                    raise ValueError('invalid process identity or address')
                processes.append((pid, ticks, boot, ip))
            elif event == 'route_intent':
                ip, iface, table = record['ip'], record['iface'], record['table']
                if (not isinstance(ip, str) or
                        not re.fullmatch(r'10\.(63|64)\.1\.(10[1-9]|1[1-4][0-9]|150)', ip) or
                        not isinstance(iface, str) or
                        not re.fullmatch(r'uesimtun[A-Za-z0-9_.-]{0,7}', iface) or
                        type(table) is not int or not 20000 <= table < 60000 or
                        table in routes):
                    raise ValueError('invalid or duplicate route intent')
                routes[table] = (ip, iface)
            elif event not in ('route_added', 'ready'):
                raise ValueError('unknown journal event')
        process_ips = [ip for _, _, _, ip in processes]
        if len(process_ips) != len(set(process_ips)) or any(
                ip not in process_ips for ip, _ in routes.values()):
            raise ValueError('route or process ownership is ambiguous')
        return processes, routes
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'cannot recover lifecycle journal {journal}: {exc}') from exc


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if not math.isfinite(remaining) or remaining <= 0:
        raise TimeoutError('owned UE recovery deadline expired')
    return remaining


def _stop_recovered_process(pid, ticks, boot, deadline):
    """Use a pidfd, not a reusable PID, for every recovery signal."""
    _remaining(deadline)
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('pidfd support is required for safe UE recovery')
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        try:
            identity = OwnedUELifecycle._identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            return
        if identity != (ticks, boot):
            return
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            return
        try:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        except ProcessLookupError:
            return
        if not poll.poll(int(min(5.0, _remaining(deadline)) * 1000)):
            _remaining(deadline)
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                return
            if not poll.poll(int(min(5.0, _remaining(deadline)) * 1000)):
                raise RuntimeError(f'owned UE process {pid} did not exit')
    finally:
        os.close(fd)


def _recover_routes(routes, deadline=None):
    """Delete only exact recorded entries; any foreign table occupant blocks recovery."""
    def timeout():
        return 10 if deadline is None else min(10, _remaining(deadline))

    rules = json.loads(OwnedUELifecycle._ip('-N', 'rule', 'show', timeout=timeout()))
    kernel_routes = json.loads(OwnedUELifecycle._ip('-N', 'route', 'show', 'table', 'all', timeout=timeout()))
    actions = []
    for table, (ip, iface) in routes.items():
        table_rules = [r for r in rules if str(r.get('table')) == str(table)]
        table_routes = [r for r in kernel_routes if str(r.get('table')) == str(table)]
        for rule in table_rules:
            if (set(rule) - {'priority', 'src', 'table', 'protocol', 'action'} or
                    rule.get('src') not in (ip, ip + '/32') or
                    rule.get('priority') != 1000 or
                    rule.get('action', 'to_tbl') != 'to_tbl'):
                raise RuntimeError(f'ambiguous rule in owned table {table}')
        for route in table_routes:
            if (set(route) - {'dst', 'dev', 'table', 'protocol', 'scope', 'flags'} or
                    route.get('dst') != 'default' or route.get('dev') != iface or
                    set(route.get('flags', [])) - {'linkdown', 'dead', 'onlink'} != set()):
                raise RuntimeError(f'ambiguous route in owned table {table}')
        if len(table_rules) > 1 or len(table_routes) > 1:
            raise RuntimeError(f'duplicate entries in owned table {table}')
        if table_rules:
            actions.append(('rule', 'del', 'from', ip + '/32', 'table', str(table), 'priority', '1000'))
        if table_routes:
            actions.append(('route', 'del', 'default', 'dev', iface, 'table', str(table)))
    errors = []
    for action in actions:
        try:
            OwnedUELifecycle._run(*action, timeout=timeout())
        except Exception as exc:
            detail = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                detail += ': ' + exc.stderr.strip()
            errors.append(detail)
    if errors:
        raise RuntimeError('; '.join(errors))

def _remove_ueransim_rules(ues, deadline=None):
    """Remove only exact UERANSIM source rules for owned TUNs."""
    if not ues:
        return

    def timeout():
        return 10 if deadline is None else min(10, _remaining(deadline))

    rules = json.loads(OwnedUELifecycle._ip('rule', 'show', timeout=timeout()))
    actions = []
    for ip, iface, route_table in ues:
        tun_table = f'rt_{iface}'
        source_rules = [rule for rule in rules if rule.get('src') in (ip, ip + '/32')]
        table_rules = [rule for rule in rules if str(rule.get('table')) == tun_table]
        matching = [rule for rule in source_rules if str(rule.get('table')) == tun_table]
        custom = [rule for rule in source_rules if str(rule.get('table')) == str(route_table)]
        if (len(matching) > 1 or len(table_rules) != len(matching) or
                any(rule not in matching and rule not in custom for rule in source_rules)):
            raise RuntimeError(f'ambiguous UERANSIM rule for {ip}/{iface}')
        if custom:
            raise RuntimeError(f'owned route rule remains for {ip}/{iface}')
        if matching:
            rule = matching[0]
            if (set(rule) - {'priority', 'src', 'table', 'protocol', 'action'} or
                    rule.get('priority') is None or
                    type(rule.get('priority')) is not int or
                    rule.get('action', 'to_tbl') != 'to_tbl'):
                raise RuntimeError(f'ambiguous UERANSIM rule for {ip}/{iface}')
            actions.append(('rule', 'del', 'from', ip + '/32', 'table',
                            tun_table, 'priority', str(rule['priority'])))
    for action in actions:
        OwnedUELifecycle._run(*action, timeout=timeout())
    remaining = json.loads(OwnedUELifecycle._ip('rule', 'show', timeout=timeout()))
    for ip, iface, route_table in ues:
        tun_table = f'rt_{iface}'
        if any(rule.get('src') in (ip, ip + '/32') or
               str(rule.get('table')) == tun_table for rule in remaining):
            raise RuntimeError(f'owned UERANSIM rule remains for {ip}/{iface}')

def _remove_ueransim_rules_for_ips(ips, deadline=None):
    """Remove only UERANSIM rules whose exact source IP is journal-owned."""
    if not ips:
        return

    def timeout():
        return 10 if deadline is None else min(10, _remaining(deadline))

    rules = json.loads(OwnedUELifecycle._ip('rule', 'show', timeout=timeout()))
    owned = []
    for ip in set(ips):
        source_rules = [rule for rule in rules if rule.get('src') in (ip, ip + '/32')
                        and str(rule.get('table', '')).startswith('rt_uesimtun')]
        if not source_rules:
            continue
        if len(source_rules) != 1:
            raise RuntimeError(f'ambiguous owned UE source rule for {ip}')
        table = str(source_rules[0].get('table'))
        suffix = table.removeprefix('rt_uesimtun')
        if not suffix.isdigit():
            raise RuntimeError(f'ambiguous owned UE source rule for {ip}')
        owned.append((ip, 'uesimtun' + suffix, None))
    _remove_ueransim_rules(owned, deadline)

    remaining = json.loads(OwnedUELifecycle._ip('rule', 'show', timeout=timeout()))
    if any(rule.get('src') in (ip, ip + '/32') for ip in ips for rule in remaining):
        raise RuntimeError('owned UE source rule remains after cleanup')




def recover_owned_ues(out: Path, deadline=None):
    """Recover journaled resources within one shared monotonic deadline."""
    if deadline is None:
        deadline = time.monotonic() + 60
    _remaining(deadline)
    if os.geteuid() != 0:
        raise RuntimeError('owned UE recovery requires root')
    with _subscriber_lock() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another owned UE lifecycle holds the subscriber lock') from exc
        journals = sorted(out.glob('owned_ues_*/lifecycle.jsonl'))
        if not journals:
            raise RuntimeError('owned UE lifecycle journal is missing')
        states = [(journal, *_recovery_records(journal)) for journal in journals]
        tables, addresses, identities = set(), set(), set()
        for _, processes, routes in states:
            new_addresses = {ip for _, _, _, ip in processes}
            new_identities = {(pid, ticks, boot) for pid, ticks, boot, _ in processes}
            if (tables.intersection(routes) or addresses.intersection(new_addresses) or
                    identities.intersection(new_identities) or len(new_identities) != len(processes)):
                raise RuntimeError('overlapping incomplete lifecycle journals')
            tables.update(routes)
            addresses.update(new_addresses)
            identities.update(new_identities)
            _remaining(deadline)
        for journal, processes, routes in states:
            for pid, ticks, boot, _ in processes:
                _stop_recovered_process(pid, ticks, boot, deadline)
            _recover_routes(routes, deadline)
            _remove_ueransim_rules_for_ips(
                {ip for _, _, _, ip in processes}, deadline)
            remaining_rules = json.loads(OwnedUELifecycle._ip('-N', 'rule', 'show', timeout=min(10, _remaining(deadline))))
            remaining_routes = json.loads(OwnedUELifecycle._ip('-N', 'route', 'show', 'table', 'all', timeout=min(10, _remaining(deadline))))
            owned_tables = {str(table) for table in routes}
            if any(str(entry.get('table')) in owned_tables for entry in remaining_rules + remaining_routes):
                raise RuntimeError(f'owned UE table remains after recovery: {journal}')
            # TUNs are owned by the processes; never delete an interface by name.
            links = json.loads(OwnedUELifecycle._ip('addr', 'show', timeout=min(10, _remaining(deadline))))
            addresses = {a.get('local') for link in links for a in link.get('addr_info', [])}
            owned_ips = {ip for _, _, _, ip in processes} | {ip for ip, _ in routes.values()}
            if addresses.intersection(owned_ips):
                raise RuntimeError(f'owned UE address remains after recovery: {journal}')
            _remaining(deadline)
            with journal.open('a') as stream:
                stream.write(json.dumps({'event': 'stopped', 'timestamp': time.time(),
                                         'errors': [], 'recovered': True}) + '\n')
                stream.flush()
                os.fsync(stream.fileno())


def _config(i: int, site2: bool) -> str:
    gnb = '10.34.211.196' if site2 else '10.34.210.3'
    apn = 'embb.gnb2.testbed' if site2 else 'embb.gnb3.testbed'
    return f"""supi: 'imsi-0010150000000{i:02d}'
mcc: '001'
mnc: '01'
protectionScheme: 0
homeNetworkPublicKey: '5a8d38864820197c3394b92613b20b91633cbd897119273bf8e4a6f4eec0a650'
homeNetworkPublicKeyId: 1
routingIndicator: '0000'
key: '465B5CE8B199B49FAA5F0A2EE238A6BC'
op: 'E8ED289DEBA952E4283B54E88E6183CA'
opType: 'OPC'
amf: '8000'
imei: '356938035643803'
imeiSv: '4370816125816151'
tunNetmask: '255.255.255.0'
gnbSearchList: [{gnb}]
uacAic: {{mps: false, mcs: false}}
uacAcc: {{normalClass: 0, class11: false, class12: false, class13: false, class14: false, class15: false}}
sessions:
  - type: 'IPv4'
    apn: '{apn}'
    slice: {{sst: 1}}
configured-nssai: [{{sst: 1}}]
default-nssai: [{{sst: 1}}]
integrity: {{IA1: true, IA2: true, IA3: true}}
ciphering: {{EA1: true, EA2: true, EA3: true}}
integrityMaxRate: {{uplink: 'full', downlink: 'full'}}
"""


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--exec-owned-ue':
        raise SystemExit('this module only supports journal-gated UE launch')
    if sys.stdin.buffer.read(1) != b'1':
        raise SystemExit('UE launch was not committed')
    os.execv(sys.argv[2], [sys.argv[2], '-c', sys.argv[3]])
