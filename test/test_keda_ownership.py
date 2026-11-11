"""Verify KEDA handoff sends Kubernetes deletion preconditions."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import keda_ownership
from kubernetes import config


class DeletePreconditionsTest(unittest.TestCase):
    def test_delete_sends_uid_and_resource_version_and_does_not_retry_conflict(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_DELETE(self):
                body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
                requests.append((self.path, json.loads(body)))
                self.send_response(409)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"kind":"Status","status":"Failure","reason":"Conflict"}')

            def log_message(self, *_args):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            kubeconfig = Path(directory) / 'config'
            kubeconfig.write_text(
                'apiVersion: v1\nkind: Config\nclusters:\n- name: test\n  cluster:\n'
                f'    server: http://127.0.0.1:{server.server_port}\n'
                'contexts:\n- name: test\n  context:\n    cluster: test\n    user: test\n'
                'current-context: test\nusers:\n- name: test\n  user: {}\n'
            )
            load = config.load_kube_config
            with patch.object(config, 'load_kube_config',
                              side_effect=lambda context=None, **kw: load(config_file=str(kubeconfig), context=context or kw.get('context'))):
                with self.assertRaises(keda_ownership.OwnershipError):
                    keda_ownership._delete_scaled_object(
                        'test', 'smoke', 'example', 'uid-123', 'rv-456', time.monotonic() + 10)
        self.assertEqual(requests, [(
            '/apis/keda.sh/v1alpha1/namespaces/smoke/scaledobjects/example',
            {'preconditions': {'uid': 'uid-123', 'resourceVersion': 'rv-456'}},
        )])


if __name__ == '__main__':
    unittest.main()
