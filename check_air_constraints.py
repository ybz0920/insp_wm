"""Check proposed air trajectories, not closed-loop mission success."""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from dataset_whole import WholeDataset,ROOT
from model_whole import WholePlanner
from train import move
from scene_runtime import CollisionWorld
from rule_planner import AStar

torch.set_num_threads(2)
ck=torch.load(ROOT/'training/whole_mainline_v6/best.pt',map_location='cpu',weights_only=False)
model=WholePlanner(feedback_version=6).cuda().eval();model.load_state_dict(ck['model'],strict=True)
dataset=WholeDataset('data_whole_v4',hold_task_boundary=True)
recovery=[k for k,(eid,i) in enumerate(dataset.index) if i==0 and int(dataset.episodes[eid]['seed'])>=700000]
indices=sorted(set(recovery+np.linspace(0,len(dataset)-1,128,dtype=int).tolist()))
planner=AStar(CollisionWorld(),'air');rows=[];max_speed=0.;max_acceleration=0.
for x,_ in DataLoader(Subset(dataset,indices),batch_size=64):
    x=move(x,'cuda')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
    pos=p['trajectory'][:,:,1].float().cpu().numpy();vel=p['velocity'][:,:,1].float().cpu().numpy()
    initial=x['state'][:,1].cpu().numpy();flags=p['air_constraint_infeasible'].cpu().numpy()
    max_speed=max(max_speed,float(np.linalg.norm(vel,axis=-1).max()))
    dv=np.diff(np.concatenate([initial[:,None,3:6],vel],1),axis=1)/.2
    max_acceleration=max(max_acceleration,float(np.linalg.norm(dv,axis=-1).max()))
    for j in range(len(pos)):
        path=np.vstack([initial[j,:3],pos[j]])
        safe=all(planner.segment(a,b) for a,b in zip(path[:-1],path[1:]))
        rows.append(dict(all24_segments_safe=safe,infeasible_projection_steps=int(flags[j].sum())))
assert max_speed<=.80001 and max_acceleration<=.80001,(max_speed,max_acceleration)
assert all(r['all24_segments_safe'] for r in rows if not r['infeasible_projection_steps'])
result=dict(status='passed',training_states=len(rows),max_speed_mps=max_speed,max_acceleration_mps2=max_acceleration,
    fully_safe_proposed_horizons=sum(r['all24_segments_safe'] for r in rows),
    infeasible_start_or_future_horizons=sum(r['infeasible_projection_steps']>0 for r in rows),
    scope='component validation on TRAIN states; unchanged execution gate remains necessary; not mission completion')
(ROOT/'air_constraint_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
