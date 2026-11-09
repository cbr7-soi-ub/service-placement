"""Durable, fail-closed ownership evidence for the campaign Deployment."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import stat
import tempfile
import time
from typing import Any



class DeploymentJournalError(RuntimeError):
    """Ownership could not be established or the mutation outcome is unknown."""


def _deployment(value: Any, namespace: str, name: str) -> tuple[str, str, dict]:

    # Kubernetes model deserialization can discard fields unknown to this client
    # version. Use the raw wire JSON for ownership and rollback evidence.
    try:
        obj = json.loads(value.data)
    except (AttributeError, TypeError, ValueError) as exc:
        raise DeploymentJournalError('Deployment response is not raw JSON') from exc
    if not isinstance(obj, dict) or not isinstance(obj.get('metadata'), dict):
        raise DeploymentJournalError('Deployment response is missing metadata')
    metadata = obj['metadata']
    uid, version, spec = metadata.get('uid'), metadata.get('resourceVersion'), obj.get('spec')
    if (not isinstance(uid, str) or not uid or not isinstance(version, str) or not version
            or not isinstance(spec, dict) or not spec
            or metadata.get('name') != name or metadata.get('namespace') != namespace):
        raise DeploymentJournalError('Deployment response lacks an exact identity, version or spec')
    return uid, version, spec


def _write(path: Path, record: dict) -> None:
    """Replace the record and sync both file contents and the directory entry."""
    data = json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _locked_journal(path: str, *, initialize: bool):
    journal = Path(path)
    if not journal.is_absolute() or not journal.parent.is_dir():
        raise DeploymentJournalError('journal must be an absolute path in an existing directory')
    lock_path = Path(str(journal) + '.lock')
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    if initialize:
        flags |= os.O_CREAT | os.O_EXCL
    try:
        lock_fd = os.open(lock_path, flags, 0o600)
    except FileExistsError as exc:
        raise DeploymentJournalError('journal ownership was already reserved') from exc
    except FileNotFoundError as exc:
        raise DeploymentJournalError('journal has not been initialized') from exc
    with os.fdopen(lock_fd, 'r+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        locked = os.fstat(lock.fileno())
        named = os.stat(lock_path, follow_symlinks=False)
        if (not stat.S_ISREG(locked.st_mode) or locked.st_nlink != 1
                or (locked.st_dev, locked.st_ino) != (named.st_dev, named.st_ino)):
            raise DeploymentJournalError('journal lock is not the original regular file')
        if initialize:
            directory = os.open(journal.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            if os.path.lexists(journal):
                raise DeploymentJournalError('journal exists without its original lock')
        elif not os.path.lexists(journal):
            raise DeploymentJournalError('journal is missing after ownership was reserved')
        yield journal


def _read_record(journal: Path, namespace: str, name: str) -> dict:
    try:
        fd = os.open(journal, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'r', encoding='utf-8') as stream:
            journal_stat = os.fstat(stream.fileno())
            if not stat.S_ISREG(journal_stat.st_mode) or journal_stat.st_nlink != 1:
                raise DeploymentJournalError('journal is not a single-link regular file')
            record = json.load(stream)
    except (OSError, ValueError) as exc:
        raise DeploymentJournalError('unreadable Deployment journal') from exc
    if (not isinstance(record, dict) or record.get('version') != 1
            or record.get('state') != 'committed'
            or record.get('namespace') != namespace or record.get('name') != name
            or not isinstance(record.get('uid'), str) or not record['uid']
            or not isinstance(record.get('resource_version'), str) or not record['resource_version']
            or not isinstance(record.get('spec'), dict) or not record['spec']
            or not isinstance(record.get('initial_spec'), dict) or not record['initial_spec']
            or not isinstance(record.get('initial_resource_version'), str)
            or not record['initial_resource_version']):
        raise DeploymentJournalError('Deployment journal is pending, invalid or for another object')
    return record


def initialize_deployment(apps: Any, path: str, namespace: str, name: str) -> dict:
    """Reserve ownership and record the live baseline without mutating Kubernetes.

    Callers must compare the returned UID and initial spec against their
    independently authorized capture before starting any writers. A failed
    initialization retains the reservation and cannot be retried blindly.
    """
    with _locked_journal(path, initialize=True) as journal:
        current = apps.read_namespaced_deployment(name=name, namespace=namespace, _preload_content=False)
        uid, resource_version, spec = _deployment(current, namespace, name)
        record = {'version': 1, 'state': 'committed', 'namespace': namespace, 'name': name,
                  'uid': uid, 'initial_spec': spec, 'initial_resource_version': resource_version,
                  'spec': spec, 'resource_version': resource_version, 'committed_at': time.time()}
        _write(journal, record)
        return record


def patch_deployment(apps: Any, path: str, namespace: str, name: str, body: dict) -> Any:
    """Serialize writers, precondition the patch and record its actual API response.

    An interrupted or uncertain operation deliberately remains pending; neither a
    fresh GET nor an automatically retried patch can prove which writer won.
    """
    with _locked_journal(path, initialize=False) as journal:
        record = _read_record(journal, namespace, name)
        current = apps.read_namespaced_deployment(name=name, namespace=namespace, _preload_content=False)
        uid, resource_version, spec = _deployment(current, namespace, name)
        if uid != record['uid'] or spec != record['spec']:
            raise DeploymentJournalError('Deployment no longer matches the last owned spec or UID')
        record = {**record, 'state': 'pending', 'request': copy.deepcopy(body),
                  'precondition_resource_version': resource_version, 'pending_at': time.time()}
        _write(journal, record)
        # A strategic merge patch preserves the controller's existing patch semantics;
        # Kubernetes' resourceVersion optimistic concurrency and immutable UID bind
        # it to the exact object read while holding the journal lock.
        patch = copy.deepcopy(body)
        patch['metadata'] = {**patch.get('metadata', {}), 'uid': uid,
                             'resourceVersion': resource_version}
        response = apps.patch_namespaced_deployment(
            name=name, namespace=namespace, body=patch, _preload_content=False
        )
        result_uid, result_version, result_spec = _deployment(response, namespace, name)
        if result_uid != uid:
            raise DeploymentJournalError('patch response UID changed; outcome is ambiguous')
        record.update(state='committed', spec=result_spec, resource_version=result_version,
                      committed_at=time.time())
        _write(journal, record)
        return response


def adopt_replica_count(apps: Any, path: str, namespace: str, name: str) -> dict:
    """Record replica-count drift after the prior autoscaler is verified stopped.

    Callers must establish exclusive writer ownership before adoption. Any other
    Deployment-spec change is rejected.
    """
    with _locked_journal(path, initialize=False) as journal:
        record = _read_record(journal, namespace, name)
        current = apps.read_namespaced_deployment(
            name=name, namespace=namespace, _preload_content=False)
        uid, resource_version, spec = _deployment(current, namespace, name)
        prior = record['spec']
        if uid != record['uid']:
            raise DeploymentJournalError('Deployment UID changed before replica adoption')
        if (not isinstance(spec.get('replicas'), int) or isinstance(spec.get('replicas'), bool)
                or not isinstance(prior.get('replicas'), int)
                or {k: v for k, v in spec.items() if k != 'replicas'}
                != {k: v for k, v in prior.items() if k != 'replicas'}):
            raise DeploymentJournalError('non-replica Deployment drift blocks adoption')
        record.update(spec=spec, resource_version=resource_version,
                      adopted_at=time.time())
        _write(journal, record)
        return record


def restore_deployment(apps: Any, path: str, namespace: str, name: str) -> Any:
    """Restore the initial spec only while UID and last owned spec still match."""
    with _locked_journal(path, initialize=False) as journal:
        record = _read_record(journal, namespace, name)
        current = apps.read_namespaced_deployment(
            name=name, namespace=namespace, _preload_content=False)
        uid, resource_version, spec = _deployment(current, namespace, name)
        if uid != record['uid'] or spec != record['spec']:
            raise DeploymentJournalError('Deployment no longer matches owned spec or UID')
        patch = [
            {'op': 'test', 'path': '/metadata/uid', 'value': uid},
            {'op': 'test', 'path': '/metadata/resourceVersion', 'value': resource_version},
            {'op': 'test', 'path': '/spec', 'value': copy.deepcopy(spec)},
            {'op': 'replace', 'path': '/spec', 'value': copy.deepcopy(record['initial_spec'])},
        ]
        record = {**record, 'state': 'pending', 'request': copy.deepcopy(patch),
                  'precondition_resource_version': resource_version,
                  'restore_pending_at': time.time()}
        _write(journal, record)
        response = apps.patch_namespaced_deployment(
            name=name, namespace=namespace, body=patch,
            _preload_content=False)
        result_uid, result_version, result_spec = _deployment(response, namespace, name)
        if result_uid != uid or result_spec != record['initial_spec']:
            raise DeploymentJournalError('restore response did not match captured identity and spec')
        record.update(state='committed', spec=result_spec,
                      resource_version=result_version, restored_at=time.time())
        _write(journal, record)
        return response
