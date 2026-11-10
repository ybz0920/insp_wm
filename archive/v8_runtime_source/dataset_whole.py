import json,hashlib
from pathlib import Path
import numpy as np
import torch
from dataset import PairedDataset,ROOT
from model import HORIZON
from whole_aircraft_tasks import TASK_VERSION

class WholeDataset(PairedDataset):
    def __init__(self,folder='data_whole_v1',split='train',stride=2,hold_task_boundary=False):
        super().__init__(folder,split,stride)
        self.hold_task_boundary=hold_task_boundary
    def __getitem__(self,idx):
        x,y=super().__getitem__(idx);eid,i=self.index[idx];d=self.episodes[eid]
        x['goals']=torch.from_numpy(d['goals'][i].copy());x['active']=torch.from_numpy(d['active'][i].copy())
        future=np.arange(i+1,i+HORIZON+1)
        if self.hold_task_boundary:
            changed=np.flatnonzero(np.any(np.abs(d['goals'][future]-d['goals'][i])>1e-4,axis=(1,2)))
            if len(changed):future=np.minimum(future,i+int(changed[0]))
            # Conditional future: continue the current task then hold its final
            # stopped state; never supervise motion toward an unprovided next goal.
            y=dict(trajectory=torch.from_numpy(d['state'][future,:,:3].copy()),velocity=torch.from_numpy(d['state'][future,:,3:6].copy()),
                yaw=torch.from_numpy(np.arctan2(d['state'][future,0,7],d['state'][future,0,6]).copy()),
                look=torch.from_numpy(d['look'][future].copy()),qualified=torch.from_numpy(d['qualified'][future].copy()),
                stable=torch.from_numpy(d['stable'][future].copy()),done=torch.from_numpy(d['done'][future].copy()),los=torch.from_numpy(d['los'][future].copy()))
        indices=np.r_[i,future];yaw=np.arctan2(d['state'][indices,0,7],d['state'][indices,0,6])
        delta=(np.diff(yaw)+np.pi)%(2*np.pi)-np.pi;y['turn_rate']=torch.from_numpy((delta/.2).astype(np.float32))
        return x,y

def freeze():
    out=ROOT/'data_whole_v1';rows=[]
    for path in sorted(out.glob('episode_*.json')):
        r=json.loads(path.read_text());assert r['success']
        assert hashlib.sha256((out/r['file']).read_bytes()).hexdigest()==r['sha256'];rows.append(r)
    failures=[r for p in out.glob('worker_*.json') for r in json.loads(p.read_text())['failures']]
    assert len(rows)+len(failures)==128,(len(rows),len(failures))
    assert {r['seed'] for r in rows}.isdisjoint({r['seed'] for r in failures})
    splits=dict(train=[r for r in rows if r['seed']<40048 or r['seed']>=40064],
        validation=[r for r in rows if 40048<=r['seed']<40056],test=[r for r in rows if 40056<=r['seed']<40064])
    assert len(splits['validation'])==8 and len(splits['test'])==8
    result=dict(task_version=TASK_VERSION,safety_contract=dict(ground_margin=2.,air_margin=2.),attempted_episodes=128,excluded_collection_failures=failures,
        split_unit='whole episode and seed; all held-out episodes start from beginning',splits=splits,
        variation='fixed nine surface targets; randomized safe observation stations, starts/yaw, air packet delay 1-3 ticks and 5 percent drop',
        recovery='64 independently seeded stopped-state stage starts in TRAIN only; not on-policy DAgger',
        scene='one approximate C919; no different-aircraft generalization')
    path=out/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:dict(episodes=len(v),steps=sum(r['steps'] for r in v)) for k,v in splits.items()}))

if __name__=='__main__':freeze()
