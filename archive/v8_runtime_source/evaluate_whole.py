"""Closed-loop learned trajectory evaluation. A* search is forbidden in this entrypoint."""
import argparse,json,time,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from scene_runtime import ROOT,AircraftRenderer
from whole_env import WholeEnv
from model_whole import WholePlanner
from whole_aircraft_demo import WholeVisualizer
from whole_aircraft_tasks import TASK_VERSION

def model_input(env,row):
    ids=np.maximum(0,len(env.history)-1-np.array([6,4,2,0]))
    x={k:np.stack([env.history[i][k] for i in ids]) for k in ['depth','image_pose']}
    x['packet']=np.stack([env.history[i]['state'][:,[12,11]] for i in ids])
    x.update(state=row['state'],task=row['task'],goals=row['goals'],active=row['active'],boxes=env.boxes)
    return {k:torch.from_numpy(np.asarray(v).astype(np.float32)[None]).cuda() for k,v in x.items()}

def trace_row(env):
    return dict(tick=env.tick,time_s=env.tick*.2,stage=env.stage,ground=env.g.position.tolist(),air=env.a.position.tolist(),
        ground_velocity=env.g.velocity.tolist(),air_velocity=env.a.velocity.tolist(),done=env.done.tolist(),
        ground_yaw=float(env.g.yaw),goals=env.goals[env.stage].tolist(),
        goal_distance=[float(np.linalg.norm(actor.position-goal)) for actor,goal in zip(env.actors,env.goals[env.stage])],
        rejections=env.rejections.copy())

def evaluate(args):
    torch.set_num_threads(2);torch.cuda.set_device(0);out=ROOT/'evaluation'/args.name;out.mkdir(parents=True,exist_ok=False)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    source=out/'source';source.mkdir()
    for file in ROOT.glob('*.py'):shutil.copy2(file,source/file.name)
    if (ROOT/'robot_asset_audit.json').exists():shutil.copy2(ROOT/'robot_asset_audit.json',out/'robot_asset_audit.json')
    assert ck['task_version']==TASK_VERSION and ck['safety_contract']==dict(ground_margin=2.,air_margin=2.)
    model=WholePlanner(feedback_version=ck['config'].get('feedback_version',1)).cuda().eval();model.load_state_dict(ck['model'],strict=True)
    manifest=json.loads((ROOT/'data_whole_v1/manifest.json').read_text())
    assert args.seed in [r['seed'] for r in manifest['splits'][args.split]]
    renderer=AircraftRenderer((360,640) if args.video else (128,128));env=WholeEnv(renderer);env.reset(args.seed,expert=False)
    viz=WholeVisualizer(renderer,env.world,env.targets,out) if args.video else None
    trace=[];planned=[];events=[];latencies=[];previous_done=0;start=time.time()
    constraint_infeasible=dict(first_step=0,horizons=0,total_horizon_steps=0)
    ground_constraint_infeasible=dict(first_step=0,horizons=0,total_horizon_steps=0)
    try:
        for tick in range(args.max_steps):
            row=env.observe()
            if env.done.sum()>previous_done:
                previous_done=int(env.done.sum());event=dict(tick=tick,time_s=tick*.2,message=f'neural observed {previous_done}/9')
                events.append(event);print(json.dumps(event),flush=True)
            if viz and tick%10==0:viz.frame(tick,env.g,env.a,env.go,env.ao,env.done,events)
            trace.append(trace_row(env))
            env.advance_stage()
            if env.success:break
            x=model_input(env,row);torch.cuda.synchronize();begin=time.perf_counter()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
            torch.cuda.synchronize();latencies.append((time.perf_counter()-begin)*1000)
            pred={k:p[k][0].float().cpu().numpy() for k in ['trajectory','velocity','yaw']}
            if 'air_constraint_infeasible' in p:
                flags=p['air_constraint_infeasible'][0].cpu().numpy()
                constraint_infeasible['first_step']+=int(flags[0]);constraint_infeasible['horizons']+=int(flags.any())
                constraint_infeasible['total_horizon_steps']+=int(flags.sum())
            if 'ground_constraint_infeasible' in p:
                flags=p['ground_constraint_infeasible'][0].cpu().numpy()
                ground_constraint_infeasible['first_step']+=int(flags[0]);ground_constraint_infeasible['horizons']+=int(flags.any())
                ground_constraint_infeasible['total_horizon_steps']+=int(flags.sum())
            if tick%10==0:planned.append(dict(tick=tick,trajectory=pred['trajectory'].tolist()))
            env.step(pred)
            if tick%500==0:print(json.dumps(dict(tick=tick,stage=env.stage,done=int(env.done.sum()),rejections=env.rejections)),flush=True)
        if trace[-1]['tick']<env.tick:trace.append(trace_row(env))
        assert not any(p.calls for p in env.planners),'Unexpected A* path search during neural inference'
        report=dict(status='complete' if env.success else 'incomplete',seed=args.seed,split=args.split,task_version=TASK_VERSION,
            evaluation_role='fixed development case reused during iterative engineering; not independent generalization evidence',
            checkpoint=str(args.checkpoint),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            targets_completed=int(env.done.sum()),stage=env.stage,duration_s=env.tick*.2,cap_s=args.max_steps*.2,
            safety_rejections=env.rejections,min_peer_centres_m=env.min_peer,AStar_search_calls=0,AStar_fallback_steps=0,
            inference_ms_median=float(np.median(latencies)),inference_ms_p95=float(np.percentile(latencies,95)),
            direct_joint_trajectory_shape=[24,2,3],horizon_s=4.8,execute_first_s=.2,
            feedback_version=model.feedback_version,air_decoder_geometric_projection=model.feedback_version>=6,
            air_constraint_infeasible=constraint_infeasible,
            ground_decoder_geometric_projection=model.feedback_version>=7,ground_constraint_infeasible=ground_constraint_infeasible,
            ground_braking_heading='held during nonzero braking translation; pivot permitted at rest',
            shared_rules=['task stage/order and safe observation goals','target-tracking camera controller','geometric safety rejection/braking','terminal braking within 0.25m'],
            scope='learned goal-conditioned trajectories, not fully learned mission scheduling or flight dynamics',wall_s=time.time()-start)
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:
        (out/'trace.json').write_text(json.dumps(trace));(out/'network_trajectories.json').write_text(json.dumps(planned))
        (out/'events.json').write_text(json.dumps(events,indent=2))
        if viz and viz.frames:viz.close()
        env.close();renderer.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,default=40048);p.add_argument('--split',choices=['train','validation','test'],default='validation')
    p.add_argument('--max-steps',type=int,default=4500);p.add_argument('--video',action='store_true');evaluate(p.parse_args())
