"""Read-only diagnostics: blocked geometry and closest TRAIN demonstrations."""
import argparse,json
import numpy as np
from scene_runtime import ROOT,CollisionWorld
from rule_planner import AStar

p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
out=ROOT/'evaluation'/a.name
trace=json.loads((out/'trace.json').read_text());last=trace[-1]
pred=json.loads((out/'network_trajectories.json').read_text())[-1]
world=CollisionWorld();planners=[AStar(world,s) for s in ['ground','air']]
result=dict(stage=last['stage'],tick=last['tick'],platforms={})
for j,key in enumerate(['ground','air']):
    pos=np.array(last[key]);path=np.array(pred['trajectory'])[:,j]
    boxes=planners[j].boxes
    signed=np.maximum(boxes[:,0]-pos,pos-boxes[:,1]).max(-1)
    closest=int(signed.argmin())
    v=np.array([r[key+'_velocity'] for r in trace]);xy=np.array([r[key] for r in trace])
    result['platforms'][key]=dict(position=pos.tolist(),goal=last['goals'][j],
        distance_to_goal=last['goal_distance'][j],nearest_inflated_box=boxes[closest].tolist(),
        signed_box_gap=float(signed.min()),
        predicted_segment_safe=[planners[j].segment(u,v) for u,v in zip(np.vstack([pos,path])[:-1],path)],
        max_vector_acceleration=float(np.linalg.norm(np.diff(v,axis=0),axis=1).max()/.2),
        path_length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
folder=ROOT/'data_whole_v2';manifest=json.loads((folder/'manifest.json').read_text());near=[];near_air=[]
for row in manifest['splits']['train']:
    with np.load(folder/row['file']) as d:
        state=d['state'];stage=np.rint(state[:,0,13]*9).astype(int)
        ids=np.flatnonzero((stage==last['stage'])&(np.arange(len(state))<len(state)-24))
        if not len(ids):continue
        dist=np.linalg.norm(state[ids,0,:3]-last['ground'],axis=-1)
        k=int(ids[dist.argmin()]);yaw=np.arctan2(state[k,0,7],state[k,0,6])
        near.append(dict(seed=row['seed'],index=k,distance=float(dist.min()),position=state[k,0,:3].tolist(),
            velocity=state[k,0,3:6].tolist(),yaw=float(yaw),goal=d['goals'][k,0].tolist(),
            future_ground=state[k+1:k+25,0,:3].tolist(),future_yaw=np.arctan2(state[k+1:k+5,0,7],state[k+1:k+5,0,6]).tolist()))
        air_dist=np.linalg.norm(state[ids,1,:3]-last['air'],axis=-1)
        k=int(ids[air_dist.argmin()])
        near_air.append(dict(seed=row['seed'],index=k,distance=float(air_dist.min()),position=state[k,1,:3].tolist(),
            velocity=state[k,1,3:6].tolist(),goal=d['goals'][k,1].tolist(),
            future_air=state[k+1:k+25,1,:3].tolist(),future_velocity=state[k+1:k+5,1,3:6].tolist()))
result['nearest_air_training_states']=sorted(near_air,key=lambda r:r['distance'])[:3]
result['nearest_training_states']=sorted(near,key=lambda r:r['distance'])[:3]
(out/'stop_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
