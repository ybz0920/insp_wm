import json,sys,numpy as np
from scene_runtime import ROOT
name=sys.argv[1] if len(sys.argv)>1 else 'whole_neural_validation_v1'
t=json.loads((ROOT/'evaluation'/name/'trace.json').read_text())
for r in [t[i] for i in [0,100,500,-1]]:
    result={k:r[k] for k in ['tick','stage','ground','air','goals']}
    result.update({k:r[k] for k in ['goal_distance','ground_yaw'] if k in r})
    if 'ground_yaw' in r:
        d=np.array(r['goals'][0])-r['ground'];desired=-np.arctan2(d[2],d[0]);result['ground_goal_heading_error']=float((desired-r['ground_yaw']+np.pi)%(2*np.pi)-np.pi)
    print(json.dumps(result))
p=json.loads((ROOT/'evaluation'/name/'network_trajectories.json').read_text())
print(json.dumps(p[-1]))
