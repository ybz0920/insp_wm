import json,hashlib
from scene_runtime import ROOT
base=json.loads((ROOT/'data_whole_v1/manifest.json').read_text());parents={r['seed'] for r in base['splits']['train']}
splits={k:[dict(r,file='../data_whole_v1/'+r['file']) for r in v] for k,v in base['splits'].items()}
folder=ROOT/'data_whole_interventions';entries=[]
for path in sorted(folder.glob('episode_*.json')):
    r=json.loads(path.read_text());assert r['parent_seed'] in parents
    assert hashlib.sha256((folder/r['file']).read_bytes()).hexdigest()==r['sha256']
    entries.append(dict(r,file='../data_whole_interventions/'+r['file']))
receipts=list(folder.glob('worker_*.json'));assert len(receipts)==8 and len(entries)>100
failures=[r for path in receipts for r in json.loads(path.read_text())['failures']]
splits['train']+=entries;result=dict(base,splits=splits,intervention_episodes=len(entries),intervention_failures=failures,
    intervention_method='learned policy executes 80 ticks, bounded braking, expert recovery from actual stopped state; train seeds only',
    base_manifest_sha256=hashlib.sha256((ROOT/'data_whole_v1/manifest.json').read_bytes()).hexdigest())
out=ROOT/'data_whole_v2';out.mkdir(exist_ok=True);path=out/'manifest.json'
if path.exists():assert json.loads(path.read_text())==result
else:path.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(interventions=len(entries),failed_parent_runs=len(failures),splits={k:dict(episodes=len(v),steps=sum(r['steps'] for r in v)) for k,v in splits.items()})))
