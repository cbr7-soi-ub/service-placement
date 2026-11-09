"""Exercise durable coordinator restart and ownership-checked restore."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import coordinator_restart


class CoordinatorRestartTest(unittest.TestCase):
    def test_restart_restore_and_foreign_change_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / 'state.json'
            original = {'replicas': 1, 'template': {'metadata': {}, 'spec': {'containers': []}}}
            state = {'metadata': {'name': 'lmcache-coordinator', 'namespace': 'services',
                                  'uid': 'uid-1', 'resourceVersion': '1', 'generation': 1},
                     'spec': original, 'status': {'observedGeneration': 1, 'updatedReplicas': 1,
                         'replicas': 1, 'readyReplicas': 1, 'availableReplicas': 1}}
            state_path.write_text(json.dumps(state))
            binary = root / 'kubectl'
            binary.write_text('''#!/usr/bin/env python3
import json,sys
from pathlib import Path
p=Path(%r); s=json.loads(p.read_text()); a=sys.argv
if 'get' in a: print(json.dumps(s))
elif 'patch' in a:
 patch=json.loads(a[a.index('-p')+1]); m=s['metadata']; spec=s['spec']
 assert patch[0]['value']==m['uid'] and patch[1]['value']==m['resourceVersion'] and patch[2]['value']==spec
 op=patch[3]; meta=spec['template']['metadata']
 if op['path'].endswith('/annotations'):
  if op['op']=='add': meta['annotations']=op['value']
  else: meta.pop('annotations')
 else:
  key='kubectl.kubernetes.io/restartedAt'
  if op['op']=='remove': meta['annotations'].pop(key)
  else: meta['annotations'][key]=op['value']
 m['resourceVersion']=str(int(m['resourceVersion'])+1);m['generation']+=1
 s['status']['observedGeneration']=m['generation'];p.write_text(json.dumps(s));print(json.dumps(s))
else: raise SystemExit(2)
''' % str(state_path))
            binary.chmod(0o700)
            journal = str(root / 'journal.jsonl')
            with patch.dict(os.environ, {'PATH': str(root) + os.pathsep + os.environ['PATH']}):
                self.assertEqual(coordinator_restart.run('capture', 'test', journal, 10)['state'], 'captured')
                self.assertEqual(coordinator_restart.run('restart', 'test', journal, 10)['state'], 'restarted')
                owned = json.loads(state_path.read_text())
                self.assertIn('kubectl.kubernetes.io/restartedAt', owned['spec']['template']['metadata']['annotations'])
                foreign = json.loads(state_path.read_text())
                foreign['spec']['replicas'] = 2
                state_path.write_text(json.dumps(foreign))
                with self.assertRaisesRegex(coordinator_restart.RestartError, 'differs from journal'):
                    coordinator_restart.run('restore', 'test', journal, 10)
                self.assertEqual(json.loads(state_path.read_text())['spec']['replicas'], 2)
                state_path.write_text(json.dumps(owned))
                self.assertEqual(coordinator_restart.run('restore', 'test', journal, 10)['state'], 'restored')
                self.assertEqual(json.loads(state_path.read_text())['spec'], original)


if __name__ == '__main__':
    unittest.main()
