"""Execute the whole-aircraft nine-site mission with real Habitat observations."""
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy.spatial import ConvexHull
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,look_rotation
from rule_planner import AStar
from run_rule_demo import Platform,Visualizer,observed_targets,DT
from onboard import turn
from demo_robots import Robots
from whole_aircraft_tasks import prepare_mission,HOME,TASK_VERSION
from safety import PEER_MIN_CENTRE_DISTANCE

class WholeVisualizer(Visualizer):
    def __init__(self,renderer,world,targets,out):
        super().__init__(renderer,world,targets,out)
        self.background=Image.new('RGB',(480,450),'#101e2e')
        mask=Image.new('L',(480,450),0);md=ImageDraw.Draw(mask)
        for b in AStar(world,'ground').boxes:
            a,c=self.xy(b[0]),self.xy(b[1]);md.rectangle((min(a[0],c[0]),min(a[1],c[1]),max(a[0],c[0]),max(a[1],c[1])),fill=255)
        self.background.paste('#362d29',mask=mask)
        self.background.paste('#b3884c',mask=mask.filter(ImageFilter.FIND_EDGES))
        draw=ImageDraw.Draw(self.background)
        for name,m in world.parts.items():
            if name=='apron':continue
            pts=np.unique(m.vertices[:,[0,2]],axis=0)
            if len(pts)>2:
                hull=ConvexHull(pts)
                draw.polygon([self.xy([p[0],0,p[1]]) for p in pts[hull.vertices]],fill='#718298' if name!='service_cart' else '#a68538')
    @staticmethod
    def xy(p):return (int(240+p[2]*8.5),int(222+p[0]*7.6))
    def frame(self,tick,g,a,go,ao,done,events):
        obs=self.renderer.observe([38,34,-44],[0,3,0]);im=Image.new('RGB',(1280,840),'#101e2e')
        im.paste(Image.fromarray(obs['rgb'][...,:3]).resize((800,450)),(0,0))
        im.paste(Image.fromarray(go['rgb'][...,:3]).resize((640,360)),(0,480))
        im.paste(Image.fromarray(ao['rgb'][...,:3]).resize((640,360)),(640,480))
        panel=self.background.copy();draw=ImageDraw.Draw(panel)
        for actor,color,trail in [(g,'#ffad43',self.gtrail),(a,'#2dd9f0',self.atrail)]:
            p=self.xy(actor.position);trail.append(p)
            if len(trail)>1:draw.line(trail,fill=color,width=2)
            if actor.path:
                x,y=self.xy(actor.path[-1]);draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=1)
                draw.line([self.xy(actor.path[-1]),self.xy(actor.look)],fill='#95a3b0')
            x,y=p;draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
        for i,t in enumerate(self.targets):
            x,y=self.xy(t['center']);draw.ellipse((x-4,y-4,x+4,y+4),fill='#4ade80' if done[i] else '#fb7baf')
            draw.text((x+6,y-9),t['id'],font=self.small,fill='white')
        draw.text((12,7),'WHOLE AIRCRAFT | nose down | 2m clearance',font=self.small,fill='white')
        draw.text((12,27),'UGV orange / UAV cyan; dots are surface targets',font=self.small,fill='#cedbe9')
        draw.text((12,406),'Left / -Z                 Right / +Z',font=self.small,fill='#cedbe9')
        draw.text((12,426),events[-1]['message'][:49] if events else '',font=self.small,fill='white')
        im.paste(panel,(800,0));draw=ImageDraw.Draw(im)
        draw.text((14,12),f'C919 | whole-perimeter 9 sites | {tick*DT:.1f}s | {int(done.sum())}/9',font=self.font,fill='white',stroke_width=1,stroke_fill='black')
        draw.text((14,458),'UGV camera | '+g.mode,font=self.font,fill='#ffad43')
        draw.text((654,458),'UAV camera | '+a.mode,font=self.font,fill='#2dd9f0')
        if self.pipe:self.pipe.stdin.write(np.asarray(im).tobytes())
        self.frames.append(im.resize((800,525)));self.frame_ticks.append(tick);self.last=im
        if len(self.frames)==1:im.save(self.out/'preview_start.jpg',quality=94)
        if done.any() and not (self.out/'preview_progress.jpg').exists():im.save(self.out/'preview_progress.jpg',quality=94)

def audit(world,trace,mission,out):
    bounds=[];positions=[np.array([r[k] for r in trace]) for k in ['ground','air']]
    for j,pos in enumerate(positions):
        heights=np.arange(.05,1.4,.1) if j==0 else np.array([0.])
        points=pos[:,None]+np.array([0,1,0])[None,None]*heights[None,:,None]
        ds=[]
        for chunk in np.array_split(points.reshape(-1,3),100):ds.extend(world.distance(chunk,ground=True))
        ds=np.asarray(ds).reshape(len(pos),-1);gap=np.linalg.norm(np.diff(pos,axis=0),axis=1)[:,None]
        lower=np.minimum(np.minimum(ds[:-1],ds[1:]),(ds[:-1]+ds[1:]-gap)/2)
        bound=float(lower.min()-(np.sqrt(.55**2+.05**2) if j==0 else .35))
        assert bound>=2.,(j,bound);bounds.append(bound)
    loop=np.unwrap(np.arctan2(positions[0][:,2],positions[0][:,0]));winding=float((loop[-1]-loop[0])/(2*np.pi))
    assert abs(winding)>0.99 and np.linalg.norm(positions[0][-1]-HOME)<.01
    report=dict(status='passed',ground_continuous_body_clearance_lower_m=bounds[0],
        air_continuous_body_clearance_lower_m=bounds[1],required_clearance_m=2.,
        ground_winding_turns=winding,ground_return_error_m=float(np.linalg.norm(positions[0][-1]-HOME)),
        target_z_distribution=dict(left=4,centre=1,right=4),all_nine_in_same_episode=True,
        method='CAD distance 1-Lipschitz bound over every executed straight segment; cylinder sphere cover for UGV',
        limit='Nine representative targets; no full-surface area coverage or physical deployment claim')
    (out/'clearance_audit.json').write_text(json.dumps(report,indent=2));return report

def main(name='whole_aircraft_v1'):
    out=ROOT/'runs'/name
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);start=time.time();world=CollisionWorld();mission=prepare_mission(world)
    targets=mission['targets'];(out/'mission.json').write_text(json.dumps(mission,ensure_ascii=False,indent=2))
    (out/'targets.json').write_text(json.dumps(targets,ensure_ascii=False,indent=2))
    source=out/'source';source.mkdir()
    for f in ROOT.glob('*.py'):shutil.copy2(f,source/f.name)
    gp,ap=AStar(world,'ground'),AStar(world,'air');g=Platform('ground',HOME);a=Platform('air',HOME+[0,8.5,0])
    done=np.zeros(9,bool);dwell=np.zeros(9,int);stage=0;events=[];trace=[];completion=[];latched=None
    def event(tick,message):
        row=dict(tick=tick,time_s=tick*DT,message=message);events.append(row);print(json.dumps(row),flush=True)
    def assign(index,tick):
        s=mission['stages'][index];i=s['target_index']
        for actor,key in [(g,'ground'),(a,'air')]:
            actor.command(np.asarray(s[key+'_path']))
            actor.mode='return home' if i is None else f'{targets[i]["id"]} '+('inspect' if s['owner']==key else 'escort / wait')
            actor.look=np.array([19.,3.,0.]) if i is None else np.array(targets[i]['center'])
        event(tick,'return to start' if i is None else 'approach '+targets[i]['id']+' '+targets[i]['group'])
    assign(0,0)
    for actor in [g,a]:actor.rotation=look_rotation(actor.camera,actor.look)
    renderer=AircraftRenderer((360,640));robots=Robots(renderer);viz=WholeVisualizer(renderer,world,targets,out)
    success=False;min_peer=np.inf;depth_g=[];depth_a=[];data_ticks=[]
    try:
        for tick in range(4501):
            prior=[g.position.copy(),a.position.copy()];g.advance(gp);a.advance(ap)
            r0=prior[1]-prior[0]-[0,.7,0];r1=a.position-g.position-[0,.7,0];dr=r1-r0
            fraction=np.clip(-r0@dr/max(dr@dr,1e-12),0,1);sep=float(np.linalg.norm(r0+fraction*dr))
            min_peer=min(min_peer,sep);assert sep>PEER_MIN_CENTRE_DISTANCE
            for actor in [g,a]:actor.rotation,_=turn(actor.rotation,look_rotation(actor.camera,actor.look),np.deg2rad(60)*DT)
            robots.update(g.position,a.position,g.yaw)
            go=robots.camera('ground',g.camera,g.rotation);ao=robots.camera('air',a.camera,a.rotation)
            qg=observed_targets(g,go,targets,world);qa=observed_targets(a,ao,targets,world)
            received=np.zeros(9,bool) if latched is None else latched.copy();latched=qa.copy()
            i=mission['stages'][stage]['target_index'];new=False
            stopped=not g.queue and not a.queue and np.linalg.norm(g.velocity)+np.linalg.norm(a.velocity)<1e-7
            if i is not None and not done[i]:
                ok=(qg[i] if targets[i]['owner']=='ground' else received[i]) and stopped
                dwell[i]=dwell[i]+1 if ok else 0
                if dwell[i]>=3:
                    done[i]=True;new=True;completion.append(dict(id=targets[i]['id'],owner=targets[i]['owner'],tick=tick,
                        ground=g.position.tolist(),air=a.position.tolist(),target=targets[i]['center']))
                    event(tick,'observed '+targets[i]['id']+' '+targets[i]['group'])
            trace.append(dict(tick=tick,time_s=tick*DT,stage=stage,ground=g.position.tolist(),air=a.position.tolist(),
                ground_velocity=g.velocity.tolist(),air_velocity=a.velocity.tolist(),done=done.tolist(),
                ground_qualified=qg.tolist(),air_received_qualified=received.tolist(),peer_distance_m=sep))
            if tick%10==0 or new:
                viz.frame(tick,g,a,go,ao,done,events);depth_g.append(go['depth_network']);depth_a.append(ao['depth_network']);data_ticks.append(tick)
            if stopped and (i is None or done[i]):
                if stage==len(mission['stages'])-1:
                    success=bool(done.all());event(tick,'9/9 observed; full loop closed');viz.frame(tick,g,a,go,ao,done,events);break
                stage+=1;assign(stage,tick)
            if tick%500==0:print(json.dumps(dict(tick=tick,stage=stage,done=int(done.sum()))),flush=True)
        report=dict(status='passed' if success else 'incomplete',task_version=TASK_VERSION,targets_completed=int(done.sum()),
            targets_total=9,duration_s=tick*DT,ground_distance_m=g.distance,air_distance_m=a.distance,min_peer_centres_m=min_peer,
            required_body_clearance_m=2.,aerial_delay_s=DT,qualified_consecutive_steps=3,cap_s=900.,
            all_compute_on_ugv=True,controller='existing A* and rule assignment; not learned policy',
            scope='one full-perimeter episode, nine representative surface targets, not full-surface inspection',
            wall_s=time.time()-start)
        if success:report['audit']=audit(world,trace,mission,out)
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:
        (out/'trace.json').write_text(json.dumps(trace));(out/'events.json').write_text(json.dumps(events,indent=2))
        (out/'completion_evidence.json').write_text(json.dumps(completion,indent=2))
        np.savez_compressed(out/'observations.npz',ticks=data_ticks,ground_depth=depth_g,air_depth=depth_a)
        if viz.frames:viz.close()
        renderer.close()
    assert success,'Preserved incomplete run at '+str(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='whole_aircraft_v1');args=parser.parse_args();main(args.name)
