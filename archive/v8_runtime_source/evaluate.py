"""Closed-loop inference: no trajectory library, only network output + geometric safety.

The shared gimbal controller aims at the assigned inspection surface. An optional
explicitly counted A* recovery makes a deployable hybrid; it is not neural success.
"""
import argparse,json,time
from pathlib import Path
from collections import deque
import numpy as np
import torch
from model import InspectionPlanner
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,look_rotation
from rule_planner import AStar
from run_rule_demo import Platform,observed_targets,Visualizer
from demo_robots import Robots
from onboard import turn
from collect import small_depth
from safety import FOLLOW_OFFSET,PEER_MIN_CENTRE_DISTANCE

def evaluate(args):
    out=ROOT/'evaluation'/args.name
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(2);torch.cuda.set_device(0)
    model=InspectionPlanner().cuda().eval();ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True)
    manifest=json.loads((ROOT/'data_v1/manifest.json').read_text());rows=manifest['splits'][args.split]
    row=next(r for r in rows if r['seed']==args.seed) if args.seed is not None else rows[0]
    seed=row['seed'];d=dict(np.load(ROOT/'data_v1'/row['file']));rng=np.random.default_rng(seed+919)
    targets=[dict(id=f'target_{i}',group=['nacelle','fuselage','upper_wing'][i//3],center=d['task'][0,i,:3].tolist(),normal=d['task'][0,i,3:6].tolist()) for i in range(9)]
    world=CollisionWorld();planners=[AStar(world,'ground'),AStar(world,'air')]
    g=Platform('ground',d['state'][0,0,:3]);a=Platform('air',d['state'][0,1,:3]);actors=[g,a]
    order=['nacelle','fuselage'] if d['state'][0,0,13]>.5 else ['fuselage','nacelle'];phase=0
    for j,actor in enumerate(actors):
        actor.velocity=d['state'][0,j,3:6].copy();actor.yaw=float(np.arctan2(d['state'][0,j,7],d['state'][0,j,6]))
        actor.rotation=look_rotation(actor.camera,actor.camera+d['state'][0,j,8:11]);actor.mode='inspect'
    g.group=order[0];a.group='upper_wing';side=int(d['side']);offset=np.array(FOLLOW_OFFSET);offset[2]*=side
    groups={name:[i for i,t in enumerate(targets) if t['group']==name] for name in ['nacelle','fuselage','upper_wing']}
    physical=np.array([m.bounds.reshape(6) for n,m in world.parts.items() if n!='apron'],np.float32)
    renderer=AircraftRenderer((360,640) if args.video else (128,128));robots=Robots(renderer)
    viz=Visualizer(renderer,world,targets,out) if args.video else None
    done=np.zeros(9,bool);dwell=np.zeros((2,9),int);history=[];packets=deque();latest=None;used=-1
    trace=[];events=[];latencies=[];safety_rejections=[0,0];fallback_steps=[0,0];fallback_calls=[0,0];stagnant=[0,0]
    previous_done=0;success=False;min_peer=np.inf;planned=[]
    def event(tick,message):
        value=dict(tick=tick,time_s=tick*.2,message=message);events.append(value);print(json.dumps(value),flush=True)
    try:
        for tick in range(args.max_steps):
            for actor in actors:
                if actor.mode=='follow':actor.look=g.camera
                elif actor.mode=='completed':actor.look=np.mean([targets[i]['center'] for i in groups[actor.group]],axis=0)
                else:actor.look=np.mean([targets[i]['center'] for i in groups[actor.group]],axis=0)
                actor.rotation,_=turn(actor.rotation,look_rotation(actor.camera,actor.look),np.deg2rad(60)*.2)
            robots.update(g.position,a.position,g.yaw)
            go=robots.camera('ground',g.camera,g.rotation);ao=robots.camera('air',a.camera,a.rotation)
            qg=observed_targets(g,go,targets,world);qa=observed_targets(a,ao,targets,world)
            if rng.random()>.05:packets.append((tick+int(rng.integers(1,4)),dict(tick=tick,depth=small_depth(ao['depth_network']),pose=np.r_[a.camera,-a.rotation[:,2]],qualified=qa)))
            wait=deque()
            while packets:
                arrival,pkt=packets.popleft()
                if arrival<=tick:
                    if latest is None or pkt['tick']>latest['tick']:latest=pkt
                else:wait.append((arrival,pkt))
            packets=wait;valid=latest is not None;age=(tick-latest['tick'])*.2 if valid else 10.
            dwell[0]=np.where(qg,dwell[0]+1,0)
            if valid and latest['tick']>used:
                dwell[1]=np.where(latest['qualified'],dwell[1]+1 if latest['tick']==used+1 else 1,0);used=latest['tick']
            new=(dwell>=3).any(0)&~done;done|=new
            for i in np.flatnonzero(new):event(tick,'qualified '+targets[i]['group']+' '+str(i))
            for j,actor in enumerate(actors):
                if new.any():stagnant[j]=0
                else:stagnant[j]+=1
            if done[groups[order[phase]]].all():
                if phase==0:phase=1;g.group=order[phase];event(tick,'ground -> '+g.group)
                else:g.mode='completed'
            if done[groups['upper_wing']].all():a.mode='follow'
            state=[]
            for j,actor in enumerate(actors):
                mode=np.zeros(3)
                if actor.mode not in ['completed','follow']:mode[['nacelle','fuselage','upper_wing'].index(actor.group)]=1
                state.append(np.r_[actor.position,actor.velocity,np.cos(actor.yaw),np.sin(actor.yaw),-actor.rotation[:,2],0 if j==0 else age,1 if j==0 else float(valid),mode])
            state=np.array(state,np.float32)
            task=np.c_[np.array([t['center'] for t in targets]),np.array([t['normal'] for t in targets]),done,dwell[0]/3,dwell[1]/3,np.r_[np.zeros(6),np.ones(3)]].astype(np.float32)
            item=dict(depth=np.stack([small_depth(go['depth_network']),latest['depth'] if valid else np.zeros((32,64),np.uint16)]),
                image_pose=np.stack([np.r_[g.camera,-g.rotation[:,2]],latest['pose'] if valid else np.zeros(6)]),packet=state[:,[12,11]])
            history.append(item);idx=np.maximum(0,tick-np.array([6,4,2,0]));x={k:np.stack([history[i][k] for i in idx]) for k in item}
            x.update(state=state,task=task,boxes=physical);x={k:torch.from_numpy(np.asarray(v).astype(np.float32)[None]).cuda() for k,v in x.items()}
            torch.cuda.synchronize();begin=time.perf_counter()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
            torch.cuda.synchronize();latencies.append((time.perf_counter()-begin)*1000)
            trajectory=p['trajectory'][0].float().cpu().numpy();velocity=p['velocity'][0].float().cpu().numpy();yaw=p['yaw'][0].float().cpu().numpy()
            if tick%5==0:planned.append(dict(tick=tick,trajectory=trajectory.tolist(),completion=p['completion'][0,-1].float().cpu().tolist()))
            if viz and (tick%5==0 or new.any()):viz.frame(tick,g,a,go,ao,done,events)
            prior=[actor.position.copy() for actor in actors]
            for j,(actor,planner) in enumerate(zip(actors,planners)):
                if args.recovery and stagnant[j]>75 and not actor.queue:
                    # Recovery starts from rest; never hide a velocity reset.
                    if np.linalg.norm(actor.velocity)<.01:
                        actor.velocity[:]=0
                        if actor.mode=='follow':path=planner.search(actor.position,g.position+offset)
                        elif actor.mode=='completed':path=None
                        else:_,_,path=planner.inspection_station(actor.position,[targets[i] for i in groups[actor.group]])
                        if path is not None and actor.command(path):fallback_calls[j]+=1;event(tick,actor.name+' A* recovery')
                        stagnant[j]=0
                if actor.queue:
                    actor.advance(planner);fallback_steps[j]+=1;continue
                pts=np.vstack([actor.position,trajectory[:3,j]])
                accepted=all(planner.segment(aa,bb) for aa,bb in zip(pts[:-1],pts[1:]))
                # Joint relative swept separation for the immediate emitted step.
                peer_end=trajectory[0,1-j];center=trajectory[0,j]+([0,.7,0] if j==0 else [0,0,0])
                peer_center=peer_end+([0,.7,0] if j==1 else [0,0,0])
                accepted=accepted and np.linalg.norm(center-peer_center)>PEER_MIN_CENTRE_DISTANCE
                stopping=actor.mode=='completed' or (args.recovery and stagnant[j]>75)
                if accepted and not stopping:
                    nextpos=trajectory[0,j];nextvel=velocity[0,j]
                    if j==0:actor.yaw=float(yaw[0])
                else:
                    if not accepted:safety_rejections[j]+=1
                    speed=np.linalg.norm(actor.velocity);nextvel=actor.velocity*max(0,1-(.5 if j==0 else .8)*.2/max(speed,1e-9))
                    nextpos=actor.position+nextvel*.2
                    if not planner.segment(actor.position,nextpos):nextpos=actor.position.copy();nextvel=np.zeros(3)
                    # A rejected translation must not freeze steering forever.
                    # The ground safety envelope is rotationally symmetric, so an
                    # in-place turn is safe once braking has reached rest.
                    if j==0 and np.linalg.norm(nextvel)<.01:actor.yaw=float(yaw[0])
                actor.distance+=float(np.linalg.norm(nextpos-actor.position));actor.position=nextpos;actor.velocity=nextvel
                actor.path=pts.tolist()
            rel0=prior[1]-prior[0]-[0,.7,0];rel1=a.position-g.position-[0,.7,0];dr=rel1-rel0
            t=np.clip(-rel0@dr/max(dr@dr,1e-9),0,1);sep=np.linalg.norm(rel0+t*dr);min_peer=min(min_peer,sep)
            assert sep>PEER_MIN_CENTRE_DISTANCE
            for j,planner in enumerate(planners):assert planner.segment(prior[j],actors[j].position)
            trace.append(dict(tick=tick,time_s=tick*.2,ground=g.position.tolist(),air=a.position.tolist(),done=done.tolist(),
                ground_velocity=g.velocity.tolist(),air_velocity=a.velocity.tolist(),state=state.tolist(),qualified=np.stack([qg,qa]).tolist(),
                task=task.tolist(),safety_rejections=safety_rejections.copy(),fallback_steps=fallback_steps.copy()))
            if done.all() and np.linalg.norm(a.position-g.position-offset)<.75:
                success=True;event(tick,'mission complete');break
            if tick%100==0:print(json.dumps(dict(tick=tick,completed=int(done.sum()),rejections=safety_rejections,recoveries=fallback_calls)),flush=True)
        report=dict(status='complete' if success else 'incomplete',seed=seed,split=args.split,checkpoint=str(args.checkpoint),
            checkpoint_step=ck.get('step'),targets_completed=int(done.sum()),duration_s=tick*.2,neural_inference_steps=len(latencies),
            safety_rejections=safety_rejections,recovery_enabled=args.recovery,AStar_recovery_calls=fallback_calls,AStar_recovery_steps=fallback_steps,
            inference_ms_median=float(np.median(latencies)),inference_ms_p95=float(np.percentile(latencies,95)),min_peer_centres_m=float(min_peer),
            no_trajectory_library=True,all_compute_on_ugv=True,
            camera_control='shared target-tracking controller, predicted look is auxiliary',
            interpretation='any A* recovery must be reported separately; task completion is not wholly neural if recovery was used')
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:
        (out/'trace.json').write_text(json.dumps(trace));(out/'events.json').write_text(json.dumps(events,indent=2));(out/'network_trajectories.json').write_text(json.dumps(planned))
        if viz and viz.frames:viz.close()
        renderer.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--split',default='validation',choices=['validation','test']);p.add_argument('--seed',type=int)
    p.add_argument('--max-steps',type=int,default=600);p.add_argument('--video',action='store_true');p.add_argument('--recovery',action='store_true')
    evaluate(p.parse_args())
