from copy import deepcopy

from resource_coverage import HOST_METRICS, NODE_METRICS, ResourceCollector, sample_issues


def vector(**labels):
    return [{'metric': labels, 'value': [1, '12']}]


def complete():
    host = {'timestamp': 1, 'metrics': {key: {'x': 1} for key in HOST_METRICS}, 'errors': {}}
    pod = {'name': 'p', 'namespace': 'services', 'node': 'n', 'uid': 'u',
           'persistent_volume_claims': ['claim'], 'containers': [{'name': 'server'}]}
    metrics = {key: vector(node='n') for key in NODE_METRICS}
    # Detailed container and PVC metrics are not prerequisites.
    return host, {'metrics': metrics, 'pods': [pod], 'errors': {}, 'counter_decreases': []}


def test_complete_and_per_identity_coverage():
    host, observer = complete()
    assert sample_issues(host, observer) == []
    observer['pods'].append({**observer['pods'][0], 'name': 'new', 'node': 'other', 'uid': 'v'})
    issues = sample_issues(host, observer)
    assert any('node other missing cuda_cores_used' in i for i in issues)

def test_each_required_resource_metric_and_generator_source_fails_closed():
    for key in NODE_METRICS:
        host, observer = complete()
        observer['metrics'][key] = []
        assert f'node n missing {key}' in sample_issues(host, observer)
    for key in HOST_METRICS:
        host, observer = complete()
        del host['metrics'][key]
        assert f'generator missing {key}' in sample_issues(host, observer)


def test_missing_inventory_is_not_coverage():
    host, observer = complete()
    observer['pods'] = []
    assert 'serving pod inventory unavailable or empty' in sample_issues(host, observer)


def test_errors_and_resets_fail_closed():
    host, observer = complete()
    host['errors']['filesystem:/'] = 'permission denied'
    observer['counter_decreases'] = ['reset']
    issues = sample_issues(host, observer)
    assert any('permission denied' in i for i in issues)
    assert any('reset' in i for i in issues)


def test_incomplete_boundaries_and_gaps_fail(tmp_path):
    collector = ResourceCollector(tmp_path / 'resources.jsonl', 'unused', {}, interval=5)
    host, observer = complete()
    collector.records = [{'host': host, 'observer': observer, 'issues': [], 'boundary': 'phase_start'}]
    assert not collector.gate()['ready']
    later = deepcopy(collector.records[0])
    later['host']['timestamp'] = 30
    later['boundary'] = 'phase_drained'
    end = deepcopy(collector.records[0])
    end['boundary'] = 'generation_end'
    end['host']['timestamp'] = 5
    collector.records.append(end)
    collector.records.append(later)
    assert 'resource sampling gap exceeds three intervals' in collector.gate()['issues']
    later['host']['timestamp'] = 10
    assert collector.gate()['ready']


def test_nonfinite_and_wrong_namespace_not_coverage():
    host, observer = complete()
    observer['metrics']['cuda_cores_used'][0]['value'][1] = 'NaN'
    observer['metrics']['cpu_cores_used'] = vector(node='other')
    issues = sample_issues(host, observer)
    assert 'node n missing cuda_cores_used' in issues
    assert 'node n missing cpu_cores_used' in issues


def test_samples_persist_and_detect_generator_resets(tmp_path, monkeypatch):
    import resource_coverage
    host, observer = complete()
    samples = iter([{'cpu/x': 10}, {'cpu/x': 2}])
    monkeypatch.setattr(resource_coverage.load_host_resources, 'sample', lambda: deepcopy(host))
    monkeypatch.setattr(resource_coverage.load_host_resources, 'counters', lambda _: next(samples))
    monkeypatch.setattr(resource_coverage.overnight_observe, 'sample',
                        lambda *args, **kwargs: (deepcopy(observer), {}))
    collector = ResourceCollector(tmp_path / 'resources.jsonl', 'unused', {'phase': 't1'})
    assert collector.sample('phase_start') == []
    assert any('generator counter decrease' in issue for issue in collector.sample('phase_drained'))
    assert len((tmp_path / 'resources.jsonl').read_text().splitlines()) == 2
