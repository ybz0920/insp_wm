"""Append current-policy TRAIN recoveries; keep held-out episodes identical."""
import json,hashlib
from scene_runtime import ROOT

base=json.loads((ROOT/'data_whole_v3/manifest.json').read_text())
original=json.loads((ROOT/'data_whole_v1/manifest.json').read_text())
parents={r['seed'] for r in original['splits']['train']}
heldout={r['seed'] for s in ['validation','test'] for r in original['splits'][s]}
splits={k:list(v) for k,v in base['splits'].items()}
folder=ROOT/'data_whole_interventions_v5';entries=[]
for path in sorted(folder.glob('episode_*.json')):
    r=json.loads(path.read_text());assert r['parent_seed'] in parents and r['parent_seed'] not in heldout
    assert r['policy_run']=='whole_mainline_v5'
    assert hashlib.sha256((folder/r['file']).read_bytes()).hexdigest()==r['sha256']
    entries.append(dict(r,file='../data_whole_interventions_v5/'+r['file']))
receipts=list(folder.glob('worker_*.json'));assert len(receipts)==8 and len(entries)>0
failures=[r for path in receipts for r in json.loads(path.read_text())['failures']]
assert not failures,failures
splits['train']+=entries
assert len({r['seed'] for r in splits['train']})==len(splits['train'])
for split in ['validation','test']:assert splits[split]==base['splits'][split]
result=dict(base,splits=splits,new_policy_recovery_episodes=len(entries),new_policy_recovery_failures=failures,
    new_recovery_method='v5 policy up to250ticks/stage or5 consecutive safety rejections; bounded braking then expert recovery;16 TRAIN parent seeds only',
    previous_manifest_sha256=hashlib.sha256((ROOT/'data_whole_v3/manifest.json').read_bytes()).hexdigest())
out=ROOT/'data_whole_v4';out.mkdir(exist_ok=True);path=out/'manifest.json'
if path.exists():assert json.loads(path.read_text())==result
else:path.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(new_recoveries=len(entries),failed_parent_runs=len(failures),splits={k:dict(episodes=len(v),steps=sum(r['steps'] for r in v)) for k,v in splits.items()})))
