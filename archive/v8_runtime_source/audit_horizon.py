import json
import numpy as np
from scene_runtime import ROOT
folder=ROOT/'data_whole_v1';m=json.loads((folder/'manifest.json').read_text());totals={str(i):[0,0] for i in range(10)}
for row in m['splits']['train']:
    d=np.load(folder/row['file']);n=len(d['state'])
    for i in range(0,n-24,2):
        stage=int(round(float(d['state'][i,0,13])*9));changed=np.any(np.abs(d['goals'][i+1:i+25]-d['goals'][i])>1e-4)
        totals[str(stage)][0]+=1;totals[str(stage)][1]+=int(changed)
result={k:dict(windows=v[0],crossing_task_change=v[1],fraction=v[1]/max(v[0],1)) for k,v in totals.items()}
(ROOT/'horizon_boundary_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
