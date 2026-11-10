"""Training-state fit diagnostic, explicitly NOT a closed-loop score."""
import argparse,json
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from dataset_whole import WholeDataset,ROOT
from model_whole import WholePlanner
from train import move
from scene_runtime import CollisionWorld
from rule_planner import AStar

p=argparse.ArgumentParser();p.add_argument('--run',required=True)
p.add_argument('--data-folder',default='data_whole_v3');p.add_argument('--seed-min',type=int,default=600000)
p.add_argument('--stage',type=int,default=2);p.add_argument('--platform',choices=['ground','air'],default='ground')
a=p.parse_args();torch.set_num_threads(2);platform=0 if a.platform=='ground' else 1
ck=torch.load(ROOT/'training'/a.run/'best.pt',map_location='cpu',weights_only=False)
m=WholePlanner(**ck['config']).cuda().eval();m.load_state_dict(ck['model'],strict=True)
d=WholeDataset(a.data_folder,hold_task_boundary=True)
indices=[k for k,(eid,i) in enumerate(d.index) if i==0 and int(d.episodes[eid]['seed'])>=a.seed_min and round(float(d.episodes[eid]['state'][0,0,13])*9)==a.stage]
assert indices
x,y=next(iter(DataLoader(Subset(d,indices),batch_size=len(indices))));x,y=move(x,'cuda'),move(y,'cuda')
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):pred=m(x)
plan=pred['trajectory'].float().cpu().numpy();state=x['state'].cpu().numpy();teacher=y['trajectory'].cpu().numpy()
planner=AStar(CollisionWorld(),a.platform);rows=[]
for i in range(len(indices)):
    path=np.vstack([state[i,platform,:3],plan[i,:3,platform]])
    rows.append(dict(seed=int(d.episodes[d.index[indices[i]][0]]['seed']),
        three_steps_safe=all(planner.segment(s,t) for s,t in zip(path[:-1],path[1:])),
        predicted_turn=float(pred['turn_rate'][i,0]),teacher_turn=float(y['turn_rate'][i,0]),
        predicted_speed=float(pred['velocity'][i,0,platform].norm()),teacher_speed=float(y['velocity'][i,0,platform].norm()),
        predicted_velocity=pred['velocity'][i,:4,platform].float().cpu().tolist(),teacher_velocity=y['velocity'][i,:4,platform].cpu().tolist(),
        first_pose_error=float(np.linalg.norm(plan[i,0,platform]-teacher[i,0,platform]))))
result=dict(scope='TRAIN recovery initial states only; not independent evaluation',run=a.run,platform=a.platform,stage=a.stage,checkpoint_step=ck['step'],rows=rows)
(ROOT/'training'/a.run/f'recovery_fit_{a.platform}_stage{a.stage}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
