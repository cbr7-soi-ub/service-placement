import importlib.util
from pathlib import Path
import tempfile
import unittest


def load(name):
    path = Path(__file__).parent / 'scripts' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


host = load('load_host_resources')
observer = load('overnight_observe')


class ResourceSamplingTests(unittest.TestCase):
    def test_host_units_interfaces_and_missing_mount(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / 'net').mkdir()
            (proc / 'stat').write_text('cpu 10 20 30 40\ncpu0 1 2 3 4\n')
            (proc / 'meminfo').write_text('MemTotal: 100 kB\nMemAvailable: 30 kB\n')
            (proc / 'diskstats').write_text('8 0 sda 1 2 3 4 5 6 7 8 9 10 11\n')
            (proc / 'net' / 'dev').write_text('header\nheader\neth0: 1 2 3 4 0 0 0 0 5 6 7 8 0 0 0 0\n')
            record = host.sample(proc, [directory, directory + '/missing'])
            self.assertEqual(record['metrics']['disk_sectors']['sda'], {'read': 3, 'written': 7})
            self.assertEqual(record['metrics']['network_counters']['eth0']['tx_drops'], 8)
            self.assertEqual(record['metrics']['memory_kib']['MemAvailable'], 30)
            self.assertIn('filesystem:' + directory + '/missing', record['errors'])
            self.assertIn('filesystem_bytes', record['metrics'])

    def test_missing_proc_is_error_not_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            record = host.sample(Path(directory), [])
            self.assertIn('cpu_ticks', record['errors'])
            self.assertNotIn('cpu_ticks', record['metrics'])

    def test_counter_resets_and_gaps(self):
        def series(value):
            return {'metric': {'node': 'n1', 'cpu': '0'}, 'value': [10, str(value)]}
        first, changes = observer.counter_discontinuities({'node_cpu_seconds': [series(5)]}, {})
        self.assertFalse(changes)
        second, changes = observer.counter_discontinuities({'node_cpu_seconds': [series(2)]}, first)
        self.assertEqual(changes[0]['previous'], 5)
        self.assertEqual(changes[0]['current'], 2)
        empty, _ = observer.counter_discontinuities({}, second)
        _, changes = observer.counter_discontinuities({'node_cpu_seconds': [series(1)]}, empty)
        self.assertFalse(changes)

    def test_required_series_are_raw_and_present(self):
        for key in ('node_cpu_seconds', 'memory_total_bytes', 'memory_available_bytes',
                    'node_disk_read_bytes', 'node_filesystem_size_bytes',
                    'node_network_receive_packets', 'gpu_util', 'gpu_memory_used_mib',
                    'pod_cpu_seconds', 'pod_memory_working_set_bytes',
                    'pod_disk_read_bytes', 'pod_disk_capacity_bytes',
                    'pod_network_receive_packets', 'pod_network_receive_drop'):
            self.assertIn(key, observer.QUERIES)


if __name__ == '__main__':
    unittest.main()
