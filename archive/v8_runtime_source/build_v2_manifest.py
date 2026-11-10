"""Append recovery TRAIN episodes without changing held-out episodes."""
import json, hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
original = json.loads((root/'data_v1/manifest.json').read_text())
splits = {k:[dict(r, file='../data_v1/'+r['file']) for r in v]
          for k,v in original['splits'].items()}
parents = {r['seed'] for r in splits['train']}
recovery = []
for p in sorted((root/'data_recovery_v1').glob('episode_*.json')):
    r = json.loads(p.read_text())
    assert r['recovery_source']['parent_seed'] in parents
    assert hashlib.sha256((p.parent/r['file']).read_bytes()).hexdigest() == r['sha256']
    recovery.append(dict(r, file='../data_recovery_v1/'+r['file']))
failures = [r for p in (root/'data_recovery_v1').glob('worker_*_complete.json')
            for r in json.loads(p.read_text())['failures']]
assert len(recovery)+len(failures) == 256
splits['train'] += recovery
result = dict(seed=919, split_unit='whole episode; recovery parents exclusively original training split',
    scene=original['scene'], splits=splits, recovery_attempted=256,
    recovery_saved=len(recovery), recovery_successful=sum(r['success'] for r in recovery),
    recovery_failures=failures, recovery_method='safe stopped-state perturbation, not on-policy DAgger',
    source_manifest_sha256=hashlib.sha256((root/'data_v1/manifest.json').read_bytes()).hexdigest())
out = root/'data_v2';out.mkdir(exist_ok=True)
path = out/'manifest.json'
if path.exists(): assert json.loads(path.read_text()) == result
else: path.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(recovery_saved=len(recovery), recovery_successful=result['recovery_successful'],
    failures=len(failures), splits={k:dict(episodes=len(v),steps=sum(r['steps'] for r in v)) for k,v in splits.items()})))
