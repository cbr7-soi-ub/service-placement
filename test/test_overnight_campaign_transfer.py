import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.overnight_campaign import Campaign, CORE, NUC


def make_campaign(tmp_path, role='client'):
    (tmp_path / 'campaign.json').write_text(json.dumps({'deadline_epoch': 4_000_000_000}))
    (tmp_path / 'campaign-index.json').write_text(json.dumps([
        {'condition': 'ramp-1', 'role': role},
    ]))
    return Campaign(tmp_path, '', 'python3', 'smoke', '')


def test_result_sync_waits_for_terminal_and_verified_ue_cleanup(tmp_path):
    campaign = make_campaign(tmp_path)
    campaign.fetch_json = lambda host, path: {
        'state': 'completed', 'ue_cleanup': {'state': 'verified'},
    }
    with patch.object(campaign, 'remote') as remote, \
            patch('scripts.overnight_campaign.subprocess.run', return_value=SimpleNamespace(
                returncode=0, stdout='', stderr='')) as run:
        campaign.sync_nuc_results_to_core()
    remote.assert_called_once_with(
        NUC, 'sudo -S -p "" chown -R -- yogarn ' + campaign.nuc_run, campaign.password)

    pull, pull_verify, push, push_verify = (call.args[0] for call in run.call_args_list)
    assert len(run.call_args_list) == 4
    remote_source = NUC + ':' + campaign.nuc_run + '/'
    remote_destination = CORE + ':' + campaign.core_run + '/nuc-results/'
    assert pull[-2] == pull_verify[-2] == remote_source
    assert pull[-1].endswith('/nuc-results/')
    assert push[-2] == push_verify[-2] == pull[-1]
    assert push[-1] == push_verify[-1] == remote_destination
    assert '--remove-source-files' not in pull + push
    assert '-azn' in pull_verify and '--checksum' in pull_verify
    assert '-azn' in push_verify and '--checksum' in push_verify


def test_result_sync_refuses_live_or_unverified_workers(tmp_path):
    campaign = make_campaign(tmp_path)
    campaign.fetch_json = lambda host, path: {'state': 'running'}
    with patch('scripts.overnight_campaign.subprocess.run') as run:
        with pytest.raises(RuntimeError, match='while ramp-1 is running'):
            campaign.sync_nuc_results_to_core()
    run.assert_not_called()

    campaign.fetch_json = lambda host, path: {'state': 'completed', 'ue_cleanup': {'state': 'unverified'}}
    with patch('scripts.overnight_campaign.subprocess.run') as run:
        with pytest.raises(RuntimeError, match='UE cleanup verifies'):
            campaign.sync_nuc_results_to_core()
    run.assert_not_called()
