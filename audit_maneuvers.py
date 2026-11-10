"""Count actual control regimes in the frozen training data, not task scores."""
import json
import numpy as np
from dataset import ROOT

folder=ROOT/'data_whole_v3';m=json.loads((folder/'manifest.json').read_text())
groups={}
for row in m['splits']['train']:
    group='current_policy_recovery' if row['seed']>=600000 else 'older_data'
    counts=groups.setdefault(group,dict(windows=0,turning=0,stopped_away=0,braking=0))
    with np.load(folder/row['file']) as d:
        s=d['state'];idx=np.arange(0,len(s)-24,2)
        yaw=np.arctan2(s[:,0,7],s[:,0,6]);omega=(np.diff(yaw)+np.pi)%(2*np.pi)-np.pi
        speed=np.linalg.norm(s[:,0,3:6],axis=-1);distance=np.linalg.norm(d['goals'][:,0]-s[:,0,:3],axis=-1)
        counts['windows']+=len(idx);counts['turning']+=int((np.abs(omega[idx])>.04).sum())
        counts['stopped_away']+=int(((speed[idx]<.08)&(distance[idx]>1)).sum())
        counts['braking']+=int(((speed[idx+1]-speed[idx])<-.01).sum())
result=dict(training_regimes=groups,meaning='diagnostic counts only; overlapping categories; no held-out data')
(ROOT/'maneuver_data_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
