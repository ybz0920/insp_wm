import json
import numpy as np
from dataset_whole import WholeDataset,ROOT
d=WholeDataset(hold_task_boundary=True);checked=0
for index,(eid,i) in enumerate(d.index):
    data=d.episodes[eid];future=np.arange(i+1,i+25)
    changes=np.flatnonzero(np.any(np.abs(data['goals'][future]-data['goals'][i])>1e-4,axis=(1,2)))
    if not len(changes):continue
    x,y=d[index];last=i+int(changes[0]);start=int(changes[0])
    assert np.allclose(y['trajectory'][start:],data['state'][last,:,:3])
    assert np.allclose(y['velocity'][start:],0,atol=1e-6)
    assert np.allclose(x['goals'],data['goals'][i])
    checked+=1
    if checked>=100:break
assert checked==100
result=dict(status='passed',crossing_windows_checked=checked,stationary_hold_verified=True,future_goal_not_input=True)
(ROOT/'task_boundary_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
