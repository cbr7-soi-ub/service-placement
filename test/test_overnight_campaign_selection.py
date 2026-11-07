import json
from pathlib import Path
import subprocess
import shlex
import sys
from unittest.mock import patch

import pytest

from scripts.overnight_campaign import Campaign, load_frozen_selection


def frozen_selection():
    return {
        'ramp': [2, 8, 16, 32, 50, 32, 16, 8, 2],
        'ramp_tokens': 256,
        'gpu_hpa_target': 75,
        'max_num_seqs': 16,
        'concurrency_n_safe': 4.5,
        'deployment_uid': 'deployment-uid',
        'vllm_image': 'registry/vllm:test',
        'model': 'Qwen/Qwen3-4B-AWQ',
        'calibration_node': 'gnb-2',
    }

def make_campaign(tmp_path):
    (tmp_path / 'campaign.json').write_text(json.dumps({'deadline_epoch': 4_000_000_000}))
    return Campaign(tmp_path, '', 'python3', 'smoke', '')

def test_frozen_ramp_selection_requires_bounded_up_and_down_sequence(tmp_path):
    path = tmp_path / 'frozen-selection.json'
    selection = frozen_selection()
    path.write_text(json.dumps(selection))

    assert load_frozen_selection(path) == selection

    selection['ramp'] = [2, 8, 51, 8, 2]
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match='UE points in \\[2, 50\\]'):
        load_frozen_selection(path)


def test_frozen_ramp_selection_rejects_non_ramp_order(tmp_path):
    path = tmp_path / 'frozen-selection.json'
    selection = frozen_selection()
    selection['ramp'] = [2, 16, 8, 12, 2]
    path.write_text(json.dumps(selection))

    with pytest.raises(ValueError, match='rise to one peak'):
        load_frozen_selection(path)


def test_campaign_requires_selection_before_any_remote_action(tmp_path):
    (tmp_path / 'campaign.json').write_text(json.dumps({'deadline_epoch': 4_000_000_000}))
    campaign = Campaign(tmp_path, '', 'python3', 'smoke', '')

    with patch.object(campaign, 'wait_worker') as wait_worker, \
            patch.object(campaign, 'remote') as remote:
        with pytest.raises(FileNotFoundError):
            campaign.execute()

    wait_worker.assert_not_called()
    remote.assert_not_called()

def test_live_selection_requires_matching_image_model_sequence_and_node(tmp_path):
    campaign = make_campaign(tmp_path)
    selection = frozen_selection()
    deployment = {
        'metadata': {'uid': 'deployment-uid'},
        'spec': {
            'replicas': 1,
            'template': {'spec': {'containers': [{
                'name': 'vllm-serve',
                'image': 'registry/vllm:test',
                'args': ['vllm serve Qwen/Qwen3-4B-AWQ --max-num-seqs 16'],
            }]}},
        },
    }
    pods = {'items': [{
        'spec': {'nodeName': 'gnb-2'},
        'status': {'containerStatuses': [{'ready': True}]},
    }]}
    remote_calls = []

    def remote(host, command):
        remote_calls.append(command)
        return json.dumps(deployment if 'get deployment' in command else pods)

    campaign.remote = remote
    campaign.verify_live_selection(selection)

    deployment['spec']['template']['spec']['containers'][0]['args'] = [
        'vllm serve Qwen/Qwen3-4B-AWQ']
    with pytest.raises(RuntimeError, match='max-num-seqs'):
        campaign.verify_live_selection(selection)
    assert len(remote_calls) == 3


def test_cli_rejects_missing_selection_before_password_or_remote_work(tmp_path):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent / 'scripts' / 'overnight_campaign.py'),
         '--results-dir', str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 2
    assert 'campaign requires a valid frozen-selection.json' in result.stderr
    assert 'NUC sudo credential' not in result.stdout + result.stderr


def test_campaign_forwards_calibrated_safe_concurrency_to_controller(tmp_path):
    campaign = make_campaign(tmp_path)
    with patch.object(campaign, 'remote', return_value=json.dumps({'pid': 123})) as remote:
        campaign.launch('ramp_concurrency_controller', role='controller',
                        policy='concurrency', concurrency_n_safe=4.5)

    argv = shlex.split(remote.call_args.args[1])
    assert argv[argv.index('--policy') + 1] == 'concurrency'
    assert argv[argv.index('--concurrency-n-safe') + 1] == '4.5'
def test_campaign_runs_only_the_frozen_ramp_without_recalibration_or_reset(tmp_path):
    (tmp_path / 'campaign.json').write_text(json.dumps({'deadline_epoch': 4_000_000_000}))
    smoke_dir = tmp_path / 'smoke'
    smoke_dir.mkdir()
    (smoke_dir / 'unified_benchmark_summary.json').write_text(json.dumps({
        'phases': [{
            'gnb2_success': 1,
            'gnb3_success': 1,
            'usage_missing_requests': 0,
            'availability_pct': 100,
        }],
    }))
    selection = frozen_selection()
    (tmp_path / 'frozen-selection.json').write_text(json.dumps(selection))
    campaign = Campaign(tmp_path, '', 'python3', 'smoke', '')

    with patch.object(campaign, 'verify_live_selection'), \
            patch.object(campaign, 'wait_worker', return_value={'state': 'completed'}), \
            patch.object(campaign, 'launch') as launch, \
            patch.object(campaign, 'run_client', return_value={'phases': []}) as run_client, \
            patch.object(campaign, 'stop_controller') as stop_controller, \
            patch.object(campaign, 'remote') as remote, \
            patch('scripts.overnight_campaign.time.sleep'):
        campaign.execute()

    assert [call.args[0] for call in launch.call_args_list] == [
        'ramp_gpu_hpa_controller', 'ramp_concurrency_controller',
    ]
    assert all(call.kwargs['gpu_target'] == 75 for call in launch.call_args_list)
    assert launch.call_args_list[0].kwargs['concurrency_n_safe'] is None
    assert launch.call_args_list[1].kwargs['concurrency_n_safe'] == 4.5
    assert [call.args[0] for call in run_client.call_args_list] == ['ramp_gpu_hpa', 'ramp_concurrency']
    for call in run_client.call_args_list:
        assert call.kwargs['workloads'] == '2,8,16,32,50,32,16,8,2'
        assert call.kwargs['tokens'] == 256
        assert call.kwargs['gpu_target'] == 75
    assert [call.args[0] for call in stop_controller.call_args_list] == [
        'ramp_gpu_hpa_controller', 'ramp_concurrency_controller',
    ]
    remote.assert_not_called()
