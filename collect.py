"""Real Habitat paired trajectories for the safe C919 rule teacher.

No future observation is exposed as input. Labels are shifted only in Dataset.
The left/right sectors and start/target/latency seeds are split by whole episode.
"""
import argparse,json,time,hashlib,zlib
from pathlib import Path
from collections import deque
import numpy as np
import trimesh
from PIL import Image
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,look_rotation
from rule_planner import AStar
from run_rule_demo import Platform,observed_targets,angle_between
from inspection_fixture import make_targets
from onboard import turn
from safety import FOLLOW_OFFSET,PEER_MIN_CENTRE_DISTANCE

def small_depth(d):
    # A fixed nearest-centre sample, preserving metric axial depth and zero invalid.
    p=np.asarray(Image.fromarray(d.astype(np.float32)).resize((64,32),Image.Resampling.NEAREST))
    return np.clip(np.rint(p*1000),0,65535).astype(np.uint16)

def run_episode(seed,out,renderer,world,planners,recovery=None):
    rng=np.random.default_rng(seed);side=-1 if seed%2 else 1;targets=make_targets(world)
    shifts={group:rng.uniform(-.5,.5) for group in ['nacelle','fuselage','upper_wing']}
    # Keep three patches inside the upper-wing panel, away from its leading edge.
    shifts['upper_wing']=rng.uniform(-1.1,-.7)
    for t in targets:
        p=np.asarray(t['center']);p[0]+=shifts[t['group']];p[2]*=side
        # Project the jittered upper-wing query from above; otherwise thin-wing
        # nearest-surface queries can accidentally switch to the underside.
        if t['group']=='upper_wing':p[1]+=2.
        component=t['component'].replace('left_','right_') if side==-1 else t['component']
        m=world.parts[component];p,_,i=trimesh.proximity.closest_point(m,p[None])
        t['center']=p[0].tolist();t['normal']=m.face_normals[i[0]].tolist();t['component']=component
    g=Platform('ground',[rng.uniform(15,21),0,side*rng.uniform(-17,-13)])
    a=Platform('air',[rng.uniform(13,20),rng.uniform(6.5,10),side*rng.uniform(-17,-12)])
    gp,ap=planners;done=np.zeros(9,bool);dwell=np.zeros((2,9),int)
    groups={n:[t for t in targets if t['group']==n] for n in ['nacelle','fuselage','upper_wing']}
    order=['nacelle','fuselage'] if seed%4<2 else ['fuselage','nacelle'];phase=0
    recovery_source=None
    if recovery is not None:
        source,source_seed=recovery;side=int(source['side'])
        unfinished=np.flatnonzero(~source['done'].all(1));at=int(rng.choice(unfinished))
        recovery_source=dict(parent_seed=source_seed,snapshot_step=at,kind='safe stopped-state perturbation; not on-policy DAgger')
        targets=[dict(id=f'{["nacelle","fuselage","upper_wing"][i//3]}_{i%3}',group=['nacelle','fuselage','upper_wing'][i//3],
            center=source['task'][at,i,:3].tolist(),normal=source['task'][at,i,3:6].tolist()) for i in range(9)]
        groups={n:[t for t in targets if t['group']==n] for n in ['nacelle','fuselage','upper_wing']}
        done=source['done'][at].astype(bool).copy();dwell=np.zeros((2,9),int)
        for j,(actor,planner) in enumerate(zip([g,a],planners)):
            base=source['state'][at,j,:3].copy()
            for _ in range(50):
                candidate=base+rng.uniform(-1.2,1.2,3)
                if j==0:candidate[1]=0
                if planner.segment(candidate,candidate):actor.position=candidate;break
            else:actor.position=base
            actor.velocity=np.zeros(3);actor.yaw=float(np.arctan2(source['state'][at,j,7],source['state'][at,j,6])+rng.uniform(-.5,.5))
        # The original group order is part of the task instruction, not a route label.
        order=['nacelle','fuselage'] if source['state'][0,0,13]>.5 else ['fuselage','nacelle']
        first_ids=[i for i,t in enumerate(targets) if t['group']==order[0]]
        if done[first_ids].all():phase=1
    def assign(actor,planner,group):
        _,look,path=planner.inspection_station(actor.position,groups[group]);actor.look=look;actor.group=group
        actor.mode='inspect '+group;actor.command(path)
    if done[:6].all():g.mode='completed';g.group=order[phase];g.look=np.mean([t['center'] for t in groups[g.group]],axis=0)
    else:assign(g,gp,order[phase])
    if done[6:].all():a.mode='follow';a.group='upper_wing';a.look=g.camera
    else:assign(a,ap,'upper_wing')
    g.rotation=look_rotation(g.camera,g.look);a.rotation=look_rotation(a.camera,a.look)
    from demo_robots import Robots
    robots=Robots(renderer);queue=deque();latest=None;rows={k:[] for k in ['depth','image_pose','state','task','qualified','stable','done','los','look']}
    last_capture_used=-1;bytes_air=0;minpeer=np.inf;success=False;prev_g=g.position.copy();prev_a=a.position.copy()
    try:
        for tick in range(650):
            g.advance(gp);a.advance(ap)
            r0=prev_a-(prev_g+[0,.7,0]);r1=a.position-(g.position+[0,.7,0]);dr=r1-r0
            along=np.clip(-r0@dr/max(dr@dr,1e-12),0,1);peer=np.linalg.norm(r0+along*dr);minpeer=min(minpeer,peer)
            if peer<=PEER_MIN_CENTRE_DISTANCE:raise RuntimeError('unsafe peer separation')
            prev_g=g.position.copy();prev_a=a.position.copy()
            if a.mode=='follow':a.look=g.camera
            for p in [g,a]:p.rotation,_=turn(p.rotation,look_rotation(p.camera,p.look),np.deg2rad(60)*.2)
            robots.update(g.position,a.position,g.yaw)
            go=robots.camera('ground',g.camera,g.rotation);ao=robots.camera('air',a.camera,a.rotation)
            qg=observed_targets(g,go,targets,world);qa=observed_targets(a,ao,targets,world)
            ad=small_depth(ao['depth_network']);gd=small_depth(go['depth_network'])
            packet=dict(tick=tick,depth=ad,pose=np.r_[a.camera,-a.rotation[:,2]],qualified=qa.copy())
            if rng.random()>.05:
                queue.append((tick+int(rng.integers(1,4)),packet));bytes_air+=len(zlib.compress(ad.tobytes(),1))+64
            # Packet arrival times may be out of order; accept only the freshest available capture.
            waiting=deque()
            while queue:
                arrival,pkt=queue.popleft()
                if arrival<=tick:
                    if latest is None or pkt['tick']>latest['tick']:latest=pkt
                else:waiting.append((arrival,pkt))
            queue=waiting
            valid=latest is not None;age=(tick-latest['tick'])*.2 if valid else 10.
            dwell[0]=np.where(qg,dwell[0]+1,0)
            if valid and latest['tick']>last_capture_used:
                dwell[1]=np.where(latest['qualified'],dwell[1]+1 if latest['tick']==last_capture_used+1 else 1,0)
                last_capture_used=latest['tick']
            done|=(dwell>=3).any(0)
            state=[]
            for idx,p in enumerate([g,a]):
                one=np.zeros(3)
                if p.mode.startswith('inspect'):one[['nacelle','fuselage','upper_wing'].index(p.group)]=1
                state.append(np.r_[p.position,p.velocity,np.cos(p.yaw),np.sin(p.yaw),-p.rotation[:,2],0. if idx==0 else age,1. if idx==0 else float(valid),one])
            task=np.c_[np.array([t['center'] for t in targets]),np.array([t['normal'] for t in targets]),done,dwell[0]/3,dwell[1]/3,np.r_[np.zeros(6),np.ones(3)]]
            rows['depth'].append(np.stack([gd,latest['depth'] if valid else np.zeros_like(ad)]))
            rows['image_pose'].append(np.stack([np.r_[g.camera,-g.rotation[:,2]],latest['pose'] if valid else np.zeros(6)]))
            rows['state'].append(state);rows['task'].append(task);rows['qualified'].append(np.stack([qg,qa]))
            rows['stable'].append([np.linalg.norm(p.velocity)<.08 and angle_between(p.rotation,look_rotation(p.camera,p.look))<np.deg2rad(3) for p in [g,a]])
            rows['done'].append(done.copy());rows['los'].append(world.visible(a.camera,[g.camera])[0]);rows['look'].append(np.stack([-g.rotation[:,2],-a.rotation[:,2]]))
            def complete(group):return all(done[i] for i,t in enumerate(targets) if t['group']==group)
            if not g.queue and np.linalg.norm(g.velocity)<1e-7:
                if complete(order[phase]):
                    if phase==0:phase=1;assign(g,gp,order[phase])
                    else:g.mode='completed'
            if not a.queue and np.linalg.norm(a.velocity)<1e-7 and complete('upper_wing'):
                a.mode='follow';offset=np.array(FOLLOW_OFFSET);offset[2]*=side;goal=g.position+g.velocity*2+offset
                if np.linalg.norm(a.position-goal)>.45:
                    delta=goal-a.position;short=a.position+delta*min(1.,2.5/np.linalg.norm(delta))
                    path=ap.search(a.position,short)
                    if path is None:path=ap.search(a.position,goal)
                    if path is not None:a.command(path)
            offset=np.array(FOLLOW_OFFSET);offset[2]*=side
            if done.all() and g.mode=='completed' and np.linalg.norm(a.position-g.position-offset)<.5 and not a.queue:
                # Hold endpoint for a full prediction horizon; valid labels never fabricate padding motion.
                success=True
                if sum(bool(np.all(v)) for v in rows['done'][-35:])==35:break
        arrays={k:np.asarray(v,dtype=np.uint16 if k=='depth' else np.float32) for k,v in rows.items()}
        arrays['boxes']=np.array([m.bounds.reshape(6) for n,m in world.parts.items() if n!='apron'],np.float32)
        arrays['seed']=np.array(seed);arrays['side']=np.array(side)
        path=out/f'episode_{seed:05d}.npz';np.savez_compressed(path,**arrays)
        result=dict(seed=seed,steps=len(rows['depth']),success=bool(success),completed=int(done.sum()),
            min_peer_centres_m=float(minpeer),air_bytes=bytes_air,air_kbps=bytes_air*8/max(1,tick*.2)/1000,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),file=path.name,side=side,recovery_source=recovery_source)
        (out/f'episode_{seed:05d}.json').write_text(json.dumps(result,indent=2));return result
    finally:
        manager=renderer.sim.get_rigid_object_manager()
        for obj in robots.objects.values():manager.remove_object_by_id(obj.object_id)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--episodes',type=int,default=128);p.add_argument('--out',default='data_v1');p.add_argument('--start',type=int,default=20000)
    p.add_argument('--recovery',action='store_true');a=p.parse_args()
    out=ROOT/a.out;out.mkdir(exist_ok=True);renderer=AircraftRenderer((128,128));world=CollisionWorld();planners=(AStar(world,'ground'),AStar(world,'air'))
    failures=[]
    parents=json.loads((ROOT/'data_v1/manifest.json').read_text())['splits']['train'] if a.recovery else []
    try:
        for i in range(a.worker,a.episodes,a.workers):
            seed=a.start+i
            if (out/f'episode_{seed:05d}.json').exists():continue
            t=time.time()
            try:
                parent=parents[i%len(parents)] if a.recovery else None
                recovery=(dict(np.load(ROOT/'data_v1'/parent['file'])),parent['seed']) if parent else None
                result=run_episode(seed,out,renderer,world,planners,recovery=recovery);print(json.dumps(dict(**result,wall_s=time.time()-t)),flush=True)
            except Exception as exc:
                import traceback
                failures.append(dict(seed=seed,error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            # Only bounded route/node caches persist between episodes.
            for planner in planners:planner.calls.clear()
        (out/f'worker_{a.worker}_complete.json').write_text(json.dumps(dict(failures=failures),indent=2))
    finally:renderer.close()
    if failures:raise RuntimeError(f'{len(failures)} failed collection episodes')

if __name__=='__main__':main()
