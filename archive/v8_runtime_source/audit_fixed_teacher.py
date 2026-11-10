"""Read the existing same-seed rule demonstration; do not run a new experiment."""
import json,hashlib
import numpy as np
from scene_runtime import ROOT,CollisionWorld
from whole_aircraft_tasks import HOME
from audit_neural_safety import segment_box_distance

folder=ROOT/'data_whole_v1';manifest=json.loads((folder/'manifest.json').read_text())
row=next(r for r in manifest['splits']['validation'] if r['seed']==40048);path=folder/row['file']
assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
with np.load(path) as d:
    state=d['state'];done=d['done'];goals=d['goals'];ground=state[:,0,:3];air=state[:,1,:3]
    start_state=state[0].copy();start_goals=goals[0].copy()
    completed=bool(done[-1].all());stages=set(np.rint(state[:,0,13]*9).astype(int).tolist())
boxes=np.array([m.bounds for n,m in CollisionWorld().parts.items() if n!='apron'])
horizontal=segment_box_distance(ground[:-1,[0,2]],ground[1:,[0,2]],boxes[:,0][:,[0,2]],boxes[:,1][:,[0,2]])
vertical=np.maximum(np.maximum(boxes[:,0,1]-1.4,-boxes[:,1,1]),0)
ground_gap=float(np.sqrt(np.maximum(horizontal-.55,0)**2+vertical[None]**2).min())
air_gap=float(segment_box_distance(air[:-1],air[1:],boxes[:,0],boxes[:,1]).min()-.35)
angle=np.unwrap(np.arctan2(ground[:,2],ground[:,0]));winding=float((angle[-1]-angle[0])/(2*np.pi))
returns=[float(np.linalg.norm(ground[-1]-HOME)),float(np.linalg.norm(air[-1]-(HOME+[0,8.5,0])))]
assert completed and stages==set(range(10)) and min(ground_gap,air_gap)>=2.-1e-5
assert abs(winding)>.99 and max(returns)<.35
result=dict(status='passed',seed=40048,source='existing frozen validation expert rollout; no new simulation',source_sha256=row['sha256'],
    steps=len(state),duration_s=(len(state)-1)*.2,targets_completed=int(done[-1].sum()),ground_winding_turns=winding,
    return_errors_m=returns,ground_continuous_body_clearance_lower_m=ground_gap,air_continuous_body_clearance_lower_m=air_gap,
    initial_positions=start_state[:,:3].tolist(),initial_goals=start_goals.tolist(),
    path_lengths_m=[float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()) for q in [ground,air]],
    scope='known CAD A* teacher; same fixed initial seed as neural development runs, not generalization evidence')
(ROOT/'fixed_teacher_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
