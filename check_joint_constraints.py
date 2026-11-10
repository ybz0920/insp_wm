"""Validate both constrained decoders before training the next mainline."""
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
ck=torch.load(ROOT/'training/whole_mainline_v7/best.pt',map_location='cpu',weights_only=False)
model=WholePlanner(feedback_version=7).cuda().eval();model.load_state_dict(ck['model'],strict=True)
dataset=WholeDataset('data_whole_v4',hold_task_boundary=True)
recovery=[k for k,(eid,i) in enumerate(dataset.index) if i==0 and int(dataset.episodes[eid]['seed'])>=700000]
indices=sorted(set(recovery+np.linspace(0,len(dataset)-1,128,dtype=int).tolist()))
world=CollisionWorld();planners=[AStar(world,s) for s in ['ground','air']]
stats={s:dict(max_speed=0.,max_vector_acceleration=0.,safe_horizons=0,infeasible_horizons=0) for s in ['ground','air']}
max_turn=0.;count=0;backward_checked=False
for x,_ in DataLoader(Subset(dataset,indices),batch_size=64):
    x=move(x,'cuda')
    if not backward_checked:
        model.train()
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
        (p['trajectory'].square().mean()+p['velocity'].square().mean()+p['yaw'].square().mean()).backward()
        assert all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)
        model.zero_grad(set_to_none=True);model.eval();backward_checked=True
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
    max_turn=max(max_turn,float(p['turn_rate'].detach().abs().max()))
    for j,key in enumerate(['ground','air']):
        pos=p['trajectory'][:,:,j].detach().float().cpu().numpy();vel=p['velocity'][:,:,j].detach().float().cpu().numpy()
        initial=x['state'][:,j].cpu().numpy();flags=p[key+'_constraint_infeasible'].detach().cpu().numpy();s=stats[key]
        s['max_speed']=max(s['max_speed'],float(np.linalg.norm(vel,axis=-1).max()))
        dv=np.diff(np.concatenate([initial[:,None,3:6],vel],1),axis=1)/.2
        s['max_vector_acceleration']=max(s['max_vector_acceleration'],float(np.linalg.norm(dv,axis=-1).max()))
        for k in range(len(pos)):
            path=np.vstack([initial[k,:3],pos[k]])
            safe=all(planners[j].segment(a,b) for a,b in zip(path[:-1],path[1:]))
            s['safe_horizons']+=int(safe);s['infeasible_horizons']+=int(flags[k].any())
            assert safe or flags[k].any(),(key,count+k)
    count+=len(x['state'])
assert stats['ground']['max_speed']<=.60001 and stats['ground']['max_vector_acceleration']<=.50001
assert stats['air']['max_speed']<=.80001 and stats['air']['max_vector_acceleration']<=.80001
assert max_turn<=np.pi/2+1e-5
result=dict(status='passed',training_states=count,platforms=stats,max_ground_yaw_rate=max_turn,finite_bf16_backward=True,
    scope='TRAIN component check; unchanged execution safety gate required; not closed-loop task success')
(ROOT/'joint_constraint_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
