import json
import shlex
import sys
import time
from unittest.mock import MagicMock, patch

from scripts import overnight_observe
from scripts.overnight_observe import sample


def test_pod_inventory_runs_kubectl_on_core_over_ssh():
    pod = {
        'metadata': {'name': 'vllm-1', 'uid': 'uid-1', 'namespace': 'services'},
        'spec': {'nodeName': 'gnb-2', 'containers': [], 'volumes': []},
        'status': {'phase': 'Running', 'containerStatuses': [{'ready': True}]},
    }
    expected = ['kubectl', '-n', 'services', 'get', 'pods',
                '-l', 'app=vllm-edge-inference', '-o', 'json']
    with patch('scripts.overnight_observe.subprocess.run') as run:
        run.return_value.stdout = json.dumps({'items': [pod]})
        record, _ = sample('http://prometheus', time.time() + 30,
                           query_keys=[], kubectl_host='member@core')

    run.assert_called_once_with(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
         'member@core', shlex.join(expected)],
        capture_output=True, text=True, timeout=8, check=True)
    assert record['pod_inventory_source'] == 'ssh member@core -> core kubectl'
    assert record['pods'][0]['node'] == 'gnb-2'
    assert record['pods'][0]['uid'] == 'uid-1'
    assert 'pods' not in record['errors']


def test_root_sampler_uses_requesting_user_ssh_identity():
    with patch('scripts.overnight_observe.subprocess.run') as run, \
            patch('scripts.overnight_observe.os.geteuid', return_value=0), \
            patch.dict('scripts.overnight_observe.os.environ', {'SUDO_USER': 'yogarn'}):
        run.return_value.stdout = json.dumps({'items': []})
        record, _ = sample('http://prometheus', time.time() + 30,
                           query_keys=[], kubectl_host='member@core')

    assert run.call_args.args[0][:5] == [
        'sudo', '-n', '-u', 'yogarn', '--']
    assert record['pods'] == []
def test_prometheus_transport_error_retries_without_fabricating_metrics():
    from urllib.error import URLError

    import urllib.request

    response = MagicMock()
    result = {'status': 'success', 'data': {'result': [
        {'metric': {'node': 'core-5g'}, 'value': [1, '0.7']}]}}
    with patch('scripts.overnight_observe.urllib.request.urlopen',
               side_effect=[URLError(OSError(113, 'No route to host')), response]) as open_url, \
            patch('scripts.overnight_observe.json.load', return_value=result), \
            patch('scripts.overnight_observe.subprocess.run') as run:
        run.return_value.stdout = json.dumps({'items': []})
        record, _ = sample(
            'http://prometheus', time.time() + 30, query_keys=['cpu_cores_used'])

    assert open_url.call_count == 2
    assert record['metrics']['cpu_cores_used'] == result['data']['result']
    assert record['query_retries'] == {'cpu_cores_used': 1}
    assert 'cpu_cores_used' not in record['errors']


def test_persistent_prometheus_transport_error_remains_missing():
    from urllib.error import URLError

    with patch('scripts.overnight_observe.urllib.request.urlopen',
               side_effect=URLError(OSError(113, 'No route to host'))) as open_url, \
            patch('scripts.overnight_observe.subprocess.run') as run:
        run.return_value.stdout = json.dumps({'items': []})
        record, _ = sample(
            'http://prometheus', time.time() + 30, query_keys=['cpu_cores_used'])

    assert open_url.call_count == 2
    assert record['query_retries'] == {'cpu_cores_used': 1}
    assert 'cpu_cores_used' not in record['metrics']


def test_cli_writes_periodic_observer_record(tmp_path, monkeypatch):
    clock = {'now': 1.0}
    monkeypatch.setattr(sys, 'argv', [
        'overnight_observe.py', '--run', str(tmp_path),
        '--deadline', '2', '--interval', '1'])
    monkeypatch.setattr(overnight_observe.time, 'time', lambda: clock['now'])
    monkeypatch.setattr(overnight_observe.time, 'sleep',
                        lambda _: clock.update(now=2.0))
    monkeypatch.setattr(
        overnight_observe, 'sample',
        lambda *args, **kwargs: (
            {'timestamp': 1.0, 'errors': {},
             'pods': [{'ready': True, 'deleting': False}]}, {}))

    overnight_observe.main()

    records = [json.loads(line) for line in (tmp_path / 'observer.jsonl').read_text().splitlines()]
    assert records == [{
        'timestamp': 1.0, 'errors': {},
        'pods': [{'ready': True, 'deleting': False}],
    }]


def test_workstation_inventory_requires_fresh_matching_identity(tmp_path):
    identity = 'a' * 32
    path = tmp_path / 'inventory.json'
    snapshot = {
        'schema': 'workstation-pod-inventory-v1', 'id': identity,
        'core': 'member@core', 'captured_at': time.time(),
        'inventory': {'items': [{
            'metadata': {'name': 'vllm-1', 'uid': 'uid-1', 'namespace': 'services'},
            'spec': {'nodeName': 'gnb-2'},
            'status': {'phase': 'Running', 'containerStatuses': [{'ready': True}]},
        }]},
    }

    def collect():
        path.write_text(json.dumps(snapshot))
        return sample('unused', time.time() + 30, query_keys=[],
                      inventory_file=str(path), inventory_id=identity)[0]

    record = collect()
    assert record['pods'][0]['uid'] == 'uid-1'
    assert 'pods' not in record['errors']
    snapshot['id'] = 'b' * 32
    assert 'identity' in collect()['errors']['pods']
    snapshot['id'] = identity
    snapshot['captured_at'] = time.time() - 31
    assert 'stale' in collect()['errors']['pods']
    snapshot['captured_at'] = time.time() + 10
    assert 'future' in collect()['errors']['pods']


def test_workstation_inventory_never_falls_back_to_kubectl(tmp_path):
    with patch('scripts.overnight_observe.subprocess.run') as run:
        record, _ = sample('unused', time.time() + 30, query_keys=[],
                           inventory_file=str(tmp_path / 'missing'),
                           inventory_id='a' * 32)
    assert 'pods' in record['errors']
    run.assert_not_called()


def test_workstation_inventory_rejects_conflicting_sources(tmp_path):
    with patch('scripts.overnight_observe.subprocess.run') as run:
        record, _ = sample('unused', time.time() + 30, query_keys=[],
                           kubectl_host='member@core',
                           inventory_file=str(tmp_path / 'inventory.json'),
                           inventory_id='a' * 32)
    assert 'mutually exclusive' in record['errors']['pods']
    run.assert_not_called()
