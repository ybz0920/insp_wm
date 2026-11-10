"""Shared train/deploy whole-perimeter task; A* is an explicitly requested teacher only."""
import json
from collections import deque
import numpy as np
from scene_runtime import ROOT,CollisionWorld,look_rotation,qualified_geometry
from rule_planner import AStar
from run_rule_demo import Platform,observed_targets,angle_between
from demo_robots import Robots
from onboard import turn
from collect import small_depth
from whole_aircraft_tasks import HOME,TASK_VERSION

class WholeEnv:
    def __init__(self,renderer):
        self.renderer=renderer;self.world=CollisionWorld();self.planners=[AStar(self.world,'ground'),AStar(self.world,'air')]
        raw=json.loads((ROOT/'assets/whole_aircraft_tasks.json').read_text())
        # Strip the rule-demo paths immediately: deployment retains task terminal
        # goals only. The optional training teacher computes fresh label routes.
        self.base=dict(targets=raw['targets'],stages=[{k:s[k] for k in ['target_index','owner','ground_station','air_station']} for s in raw['stages']])
        self.targets=self.base['targets']
        self.boxes=np.array([m.bounds.reshape(6) for n,m in self.world.parts.items() if n!='apron'],np.float32)
        self.robots=Robots(renderer)
    def reset(self,seed,expert=False,recovery=False):
        self.seed=seed;self.rng=np.random.default_rng(seed);self.expert=expert;self.stage=0
        self.done=np.zeros(9,bool);self.dwell=np.zeros((2,9),int);self.queue=deque();self.latest=None;self.used=-1
        self.tick=0;self.history=[];self.success=False;self.rejections=[0,0];self.min_peer=np.inf
        self.goals=[]
        for stage in self.base['stages']:
            pair=[]
            for j,key in enumerate(['ground','air']):
                origin=np.array(stage[key+'_station']);goal=origin.copy();idx=stage['target_index']
                for _ in range(20):
                    candidate=origin+self.rng.uniform(-.35,.35,3)
                    if j==0:candidate[1]=0
                    if not self.planners[j].segment(candidate,candidate):continue
                    camera=candidate+([0,1.4,0] if j==0 else [0,0,0])
                    if idx is not None and self.targets[idx]['owner']==key:
                        target=self.targets[idx]
                        if not qualified_geometry(camera,target['center'],target['normal'],self.world,look_at=target['center']):continue
                    goal=candidate;break
                pair.append(goal)
            self.goals.append(np.array(pair))
        self.goals[-1]=np.array([HOME,HOME+[0,8.5,0]])
        if recovery:self.stage=int(self.rng.integers(0,10));self.done[:self.stage]=True
        previous=self.goals[self.stage-1] if self.stage else np.array([HOME,HOME+[0,8.5,0]])
        actors=[]
        for j,name in enumerate(['ground','air']):
            origin=previous[j];pos=origin.copy()
            for _ in range(40):
                q=origin+self.rng.uniform(-1.2,1.2,3)
                if j==0:q[1]=0
                if self.planners[j].segment(q,q) and (self.world.ground_segment(q,q) if j==0 else self.world.air_segment(q,q)):
                    pos=q;break
            actor=Platform(name,pos);actor.yaw=float(self.rng.uniform(-np.pi,np.pi));actors.append(actor)
        self.g,self.a=actors;self.actors=actors;self.assign()
        for actor in actors:actor.rotation=look_rotation(actor.camera,actor.look)
    def assign(self):
        target=np.array(self.targets[self.stage]['center']) if self.stage<9 else np.array([19.,3.,0.])
        for j,actor in enumerate(self.actors):
            actor.look=target.copy();actor.mode=f'T{self.stage+1}' if self.stage<9 else 'return'
            actor.path=[];actor.queue.clear()
            if self.expert:
                path=self.planners[j].search(actor.position,self.goals[self.stage][j])
                if path is None:raise RuntimeError(f'Unreachable teacher goal {self.seed} {self.stage} {j}')
                actor.command(path)
    def observe(self):
        for actor in self.actors:actor.rotation,_=turn(actor.rotation,look_rotation(actor.camera,actor.look),np.deg2rad(60)*.2)
        self.robots.update(self.g.position,self.a.position,self.g.yaw)
        self.go=self.robots.camera('ground',self.g.camera,self.g.rotation);self.ao=self.robots.camera('air',self.a.camera,self.a.rotation)
        qg=observed_targets(self.g,self.go,self.targets,self.world);qa=observed_targets(self.a,self.ao,self.targets,self.world)
        if self.rng.random()>.05:
            self.queue.append((self.tick+int(self.rng.integers(1,4)),dict(tick=self.tick,depth=small_depth(self.ao['depth_network']),
                pose=np.r_[self.a.camera,-self.a.rotation[:,2]],qualified=qa)))
        waiting=deque()
        while self.queue:
            arrival,pkt=self.queue.popleft()
            if arrival<=self.tick:
                if self.latest is None or pkt['tick']>self.latest['tick']:self.latest=pkt
            else:waiting.append((arrival,pkt))
        self.queue=waiting;valid=self.latest is not None;age=(self.tick-self.latest['tick'])*.2 if valid else 10.
        self.dwell[0]=np.where(qg,self.dwell[0]+1,0)
        if valid and self.latest['tick']>self.used:
            self.dwell[1]=np.where(self.latest['qualified'],self.dwell[1]+1 if self.latest['tick']==self.used+1 else 1,0)
            self.used=self.latest['tick']
        if self.stage<9:
            owner=0 if self.targets[self.stage]['owner']=='ground' else 1
            if self.dwell[owner,self.stage]>=3:self.done[self.stage]=True
        state=[]
        for j,actor in enumerate(self.actors):
            owner=self.stage<9 and self.targets[self.stage]['owner']==actor.name
            mode=[self.stage/9,float(owner),float(self.stage==9)]
            state.append(np.r_[actor.position,actor.velocity,np.cos(actor.yaw),np.sin(actor.yaw),-actor.rotation[:,2],0 if j==0 else age,1 if j==0 else float(valid),mode])
        task=np.c_[np.array([t['center'] for t in self.targets]),np.array([t['normal'] for t in self.targets]),self.done,
            self.dwell[0]/3,self.dwell[1]/3,[t['owner']=='air' for t in self.targets]]
        active=np.zeros(9,np.float32)
        if self.stage<9:active[self.stage]=1
        row=dict(depth=np.stack([small_depth(self.go['depth_network']),self.latest['depth'] if valid else np.zeros((32,64),np.uint16)]),
            image_pose=np.stack([np.r_[self.g.camera,-self.g.rotation[:,2]],self.latest['pose'] if valid else np.zeros(6)]),
            state=np.array(state,np.float32),task=task.astype(np.float32),goals=self.goals[self.stage].astype(np.float32),active=active,
            qualified=np.stack([qg,qa]),done=self.done.copy(),los=self.world.visible(self.a.camera,[self.g.camera])[0],
            stable=np.array([np.linalg.norm(p.velocity)<.08 and angle_between(p.rotation,look_rotation(p.camera,p.look))<np.deg2rad(3) for p in self.actors]),
            look=np.stack([-p.rotation[:,2] for p in self.actors]))
        self.history.append(row);return row
    def advance_stage(self):
        arrived=all(np.linalg.norm(p.position-goal)<.35 and np.linalg.norm(p.velocity)<.08 for p,goal in zip(self.actors,self.goals[self.stage]))
        if arrived and (self.stage==9 or self.done[self.stage]):
            if self.stage==9:self.success=True
            else:
                # Shared bounded terminal braking reaches rest before changing goals.
                if all(np.linalg.norm(p.velocity)<1e-7 for p in self.actors):self.stage+=1;self.assign()
    def step(self,prediction=None):
        before=[p.position.copy() for p in self.actors]
        joint_safe=True
        if prediction is not None:
            r0=before[1]-before[0]-[0,.7,0]
            r1=prediction['trajectory'][0,1]-prediction['trajectory'][0,0]-[0,.7,0];dr=r1-r0
            t=np.clip(-r0@dr/max(dr@dr,1e-12),0,1);joint_safe=np.linalg.norm(r0+t*dr)>2.
        for j,(actor,planner) in enumerate(zip(self.actors,self.planners)):
            if prediction is None:actor.advance(planner);continue
            tr=prediction['trajectory'][:,j];vel=prediction['velocity'][:,j]
            accepted=joint_safe and all(planner.segment(a,b) for a,b in zip(np.vstack([actor.position,tr[:3]])[:-1],tr[:3]))
            terminal=np.linalg.norm(actor.position-self.goals[self.stage][j])<.25
            if accepted and not terminal:
                nextpos=tr[0];nextvel=vel[0]
            else:
                if not accepted:self.rejections[j]+=1
                speed=np.linalg.norm(actor.velocity);nextvel=actor.velocity*max(0,1-(.5 if j==0 else .8)*.2/max(speed,1e-9))
                nextpos=actor.position+nextvel*.2
                if not planner.segment(actor.position,nextpos):nextpos=actor.position.copy();nextvel=np.zeros(3)
            if j==0 and ((accepted and not terminal) or np.linalg.norm(nextvel)<1e-7):
                actor.yaw=float(prediction['yaw'][0])
            # During an overridden braking step, velocity still follows the
            # previous heading. Rotating the body simultaneously would create
            # an unmodelled lateral motion. Pivoting resumes once at rest.
            actor.position=nextpos.copy();actor.velocity=nextvel.copy();actor.path=np.vstack([before[j],tr]).tolist()
        rel0=before[1]-before[0]-[0,.7,0];rel1=self.a.position-self.g.position-[0,.7,0];dr=rel1-rel0
        t=np.clip(-rel0@dr/max(dr@dr,1e-12),0,1);sep=float(np.linalg.norm(rel0+t*dr));self.min_peer=min(self.min_peer,sep)
        assert sep>2.,('peer safety',sep)
        for prev,p,planner in zip(before,self.actors,self.planners):assert planner.segment(prev,p.position)
        self.tick+=1
    def close(self):
        manager=self.renderer.sim.get_rigid_object_manager()
        for obj in self.robots.objects.values():manager.remove_object_by_id(obj.object_id)
