import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import keda_restore as restore


def pinned(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def scaler(uid='original', rv='1'):
    return {'apiVersion': 'keda.sh/v1alpha1', 'kind': 'ScaledObject',
            'metadata': {'name': 'scale', 'namespace': 'services', 'uid': uid,
                         'resourceVersion': rv, 'labels': {'team': 'lab'},
                         'annotations': {'note': 'preserve'}},
            'spec': {'scaleTargetRef': {'name': 'app'}, 'triggers': [{'type': 'cpu'}]},
            'status': {'conditions': [{'type': 'Ready', 'status': 'True'}]}}


def hpa():
    return {'metadata': {'name': 'keda-hpa-scale', 'uid': 'hpa-uid', 'resourceVersion': '3',
                         'ownerReferences': [{'uid': 'new', 'name': 'scale', 'kind': 'ScaledObject',
                                              'apiVersion': 'keda.sh/v1alpha1', 'controller': True}]},
            'spec': {'scaleTargetRef': {'name': 'app', 'kind': 'Deployment', 'apiVersion': 'apps/v1'}},
            'status': {'conditions': [{'type': 'AbleToScale', 'status': 'True'},
                                      {'type': 'ScalingActive', 'status': 'True'}]}}


def state(after=False):
    return {'issues': [], 'scaled_object': {'uid': 'new', 'resourceVersion': '2'} if after else None,
            'hpas': [{'name': 'keda-hpa-scale', 'uid': 'hpa-uid', 'owned_by_campaign': True,
                      'targets_deployment': True}] if after else [],
            'generated_hpa_names': ['keda-hpa-scale'], 'python_safe': not after}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    manifest = restore._manifest(scaler(), 'services', 'scale')
    capture = {'version': 1, 'context': 'ctx', 'namespace': 'services', 'deployment': 'app',
               'original_uid': 'original', 'original_resource_version': '1',
               'hpa_names': ['keda-hpa-scale'], 'original_hpa_name': 'keda-hpa-scale', 'manifest': manifest}
    spec = {'replicas': 2}
    snapshot = {'kind': 'Deployment', 'metadata': {'name': 'app', 'namespace': 'services', 'uid': 'dep'}, 'spec': spec}
    snapshot_path = tmp_path / 'snapshot.json'
    snapshot_hash = pinned(snapshot_path, snapshot)
    dep = {'context': 'ctx', 'uid': 'dep', 'snapshot_path': str(snapshot_path),
           'snapshot_sha256': snapshot_hash, 'pre_run_spec': spec}
    evidence = {'state': 'completed', 'drain_verified': True, 'condition': 'A', 'deadline': 5,
                'drain_snapshots': {role: {'monitor': {'state': 'completed', 'drain': {'state': 'verified'},
                                                       'role': role, 'condition': 'A', 'deadline': 5},
                                           'worker': {'role': role, 'condition': 'A', 'deadline': 5},
                                           'monitor_alive': False, 'worker_alive': False, 'child_alive': False}
                                    for role in ('client', 'controller')}}
    cp, dp, ep, journal = (tmp_path / n for n in ('capture', 'dep', 'evidence', 'journal'))
    args = [cp, pinned(cp, capture), dp, pinned(dp, dep), ep, pinned(ep, evidence), journal]
    pinned(journal, {'version': 1, 'state': 'committed', 'namespace': 'services', 'name': 'app',
                     'uid': 'dep', 'initial_spec': spec})
    Path(str(journal) + '.lock').touch()
    calls = []
    def kubectl(context, end, argv, body=None):
        calls.append((argv, body))
        if 'create' in argv:
            return scaler('new', '2')
        return snapshot
    monkeypatch.setattr(restore.ownership, '_kubectl', kubectl)
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: state(bool(calls and any('create' in c[0] for c in calls))))
    monkeypatch.setattr(restore.ownership, '_objects', lambda c, n, resource, end: [scaler('new', '2')] if resource.startswith('scaledobjects') else [hpa()])
    return args, calls, monkeypatch


def test_success_create_only_and_preserves_spec_and_metadata(setup):
    args, calls, monkeypatch = setup
    result = restore.restore(*args)
    assert result['state'] == 'verified' and result['scaled_object_uid'] == 'new'
    created = [item for item in calls if 'create' in item[0]]
    assert len(created) == 1
    assert json.loads(created[0][1]) == restore._manifest(scaler(), 'services', 'scale')
    assert args[0].with_name('capture.restore-once').is_file()
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: state())
    with pytest.raises(FileExistsError):
        restore.restore(*args)
    assert len([item for item in calls if 'create' in item[0]]) == 1

def test_restore_preserves_last_applied_annotation(setup):
    args, calls, monkeypatch = setup
    annotation = 'kubectl.kubernetes.io/last-applied-configuration'
    original = '{"apiVersion":"keda.sh/v1alpha1","kind":"ScaledObject"}'
    capture = json.loads(args[0].read_text())
    capture['manifest']['metadata']['annotations'][annotation] = original
    args[1] = pinned(args[0], capture)
    restored = scaler('new', '2')
    restored['metadata']['annotations'][annotation] = original
    previous = restore.ownership._kubectl

    def kubectl(context, end, argv, body=None):
        if 'create' not in argv:
            return previous(context, end, argv, body=body)
        calls.append((argv, body))
        result = json.loads(json.dumps(restored))
        # Ordinary kubectl create rewrites this annotation before the API sees it.
        if '--raw' not in argv:
            result['metadata']['annotations'][annotation] = '{"rewritten":true}'
        return result

    monkeypatch.setattr(restore.ownership, '_kubectl', kubectl)
    monkeypatch.setattr(restore.ownership, '_objects',
                        lambda c, n, resource, end: [restored] if resource.startswith('scaledobjects') else [hpa()])
    assert restore.restore(*args)['state'] == 'verified'



@pytest.mark.parametrize('message', ['conflict', 'timeout with unknown outcome'])
def test_create_failure_is_one_shot(setup, message):
    args, calls, monkeypatch = setup
    base = restore.ownership._kubectl
    def failed(*a, **kw):
        if 'create' in a[2]:
            calls.append((a[2], kw.get('body')))
            raise RuntimeError(message)
        return base(*a, **kw)
    monkeypatch.setattr(restore.ownership, '_kubectl', failed)
    with pytest.raises(restore.RestoreError, match='never retry'):
        restore.restore(*args)
    # The preflight may find a writer after an ambiguous outcome; if absent the
    # reservation still prevents any subsequent CREATE.
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: state())
    with pytest.raises(FileExistsError):
        restore.restore(*args)
    assert len([item for item in calls if 'create' in item[0]]) == 1


def test_foreign_writer_blocks_before_create(setup):
    args, calls, monkeypatch = setup
    blocked = state()
    blocked.update(python_safe=False, issues=['foreign HPA'])
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: blocked)
    with pytest.raises(restore.RestoreError, match='writer remains'):
        restore.restore(*args)
    assert not any('create' in c[0] for c in calls)


def test_mismatched_hpa_owner_fails_closed(setup):
    args, _, monkeypatch = setup
    foreign = hpa()
    foreign['metadata']['ownerReferences'][0]['uid'] = 'foreign'
    monkeypatch.setattr(restore.ownership, '_objects', lambda c, n, resource, end: [scaler('new', '2')] if resource.startswith('scaledobjects') else [foreign])
    with pytest.raises(restore.RestoreError, match='HPA identity'):
        restore.restore(*args)


def test_defaulted_spec_fails_after_create(setup):
    args, _, monkeypatch = setup
    original = restore.ownership._kubectl
    def defaulted(*a, **kw):
        value = original(*a, **kw)
        if 'create' in a[2]:
            value['spec']['pollingInterval'] = 30
        return value
    monkeypatch.setattr(restore.ownership, '_kubectl', defaulted)
    with pytest.raises(restore.RestoreError, match='preserved fields differ'):
        restore.restore(*args)
    assert args[0].with_name('capture.restore-once').exists()


def test_capture_rejects_unrecreatable_metadata():
    obj = scaler()
    obj['metadata']['ownerReferences'] = [{'uid': 'owner'}]
    with pytest.raises(restore.RestoreError, match='metadata'):
        restore._manifest(obj, 'services', 'scale')
def test_keda_generated_finalizer_is_not_copied_but_foreign_finalizers_fail():
    obj = scaler()
    obj['metadata']['finalizers'] = ['finalizer.keda.sh']
    manifest = restore._manifest(obj, 'services', 'scale')
    assert 'finalizers' not in manifest['metadata']
    obj['metadata']['finalizers'].append('foreign.example/finalizer')
    with pytest.raises(restore.RestoreError, match='finalizers'):
        restore._manifest(obj, 'services', 'scale')




def test_changed_pinned_capture_fails_before_create(setup):
    args, calls, _ = setup
    args[0].write_text('{}')
    with pytest.raises(RuntimeError, match='pinned input changed'):
        restore.restore(*args)
    assert not calls


def test_capture_records_observed_identity_and_is_exclusive(tmp_path, monkeypatch):
    obj = scaler()
    before = state(True)
    before['scaled_object'] = {'uid': 'original', 'resourceVersion': '1'}
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: before)
    monkeypatch.setattr(restore.ownership, '_objects', lambda *a, **k: [obj])
    path = tmp_path / 'capture'
    result = restore.capture('ctx', 'services', 'app', 'scale', path)
    assert result['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    saved = json.loads(path.read_bytes())
    assert saved['original_uid'] == 'original'
    assert saved['manifest'] == restore._manifest(obj, 'services', 'scale')
    with pytest.raises(FileExistsError):
        restore.capture('ctx', 'services', 'app', 'scale', path)


def test_capture_rejects_changed_uid(tmp_path, monkeypatch):
    before = state(True)
    before['scaled_object'] = {'uid': 'other', 'resourceVersion': '1'}
    monkeypatch.setattr(restore.ownership, '_snapshot', lambda *a, **k: before)
    monkeypatch.setattr(restore.ownership, '_objects', lambda *a, **k: [scaler()])
    with pytest.raises(restore.RestoreError, match='changed during capture'):
        restore.capture('ctx', 'services', 'app', 'scale', tmp_path / 'capture')


def test_unrestored_deployment_blocks_create(setup):
    args, calls, monkeypatch = setup
    def changed(context, end, argv, body=None):
        calls.append((argv, body))
        return {'metadata': {'uid': 'dep'}, 'spec': {'replicas': 99}}
    monkeypatch.setattr(restore.ownership, '_kubectl', changed)
    with pytest.raises(restore.RestoreError, match='not restored'):
        restore.restore(*args)
    assert not any('create' in c[0] for c in calls)
