"""Run the C919 UGV/UAV rule system and render a real-simulator demo.

Known CAD + rule allocation + A* + bounded waypoint execution + measured dwell.
No network is claimed here; static map and ideal localization are explicit.
"""
import argparse,json,sys,time,math,subprocess,shutil
from pathlib import Path
from collections import deque
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,look_rotation,qualified_geometry
from rule_planner import AStar
from inspection_fixture import make_targets,timed_route
from demo_robots import Robots
from safety import FOLLOW_OFFSET,PEER_MIN_CENTRE_DISTANCE

sys.path.insert(0,str(ROOT.parent/'air_ground_predictive_20261109'))
sys.path.insert(0,str(ROOT.parent/'air_ground_predictive'))
from onboard import turn

DT=.2

def angle_between(a,b):return float(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1)))

class Platform:
    def __init__(self,name,position):
        self.name=name;self.position=np.array(position,float);self.velocity=np.zeros(3)
        self.rotation=np.eye(3);self.queue=deque();self.yaw=0.;self.distance=0.;self.path=[]
        self.mode='idle';self.look=np.array([5.,3.,-6.]);self.group=None;self.replans=0
    def command(self,path):
        if path is None:return False
        if np.linalg.norm(np.diff(path,axis=0),axis=1).sum()<.02:return False
        # Replanning occurs only while stationary; no instantaneous velocity reset.
        assert np.linalg.norm(self.velocity)<1e-7
        p,v,_=timed_route(path,.6 if self.name=='ground' else .8,.5 if self.name=='ground' else .8,dwell=0)
        self.queue=deque(zip(p[1:],v[1:]));self.path=path.tolist();self.replans+=1
        return True
    def advance(self,planner):
        if not self.queue:self.velocity=np.zeros(3);return
        p,v=self.queue[0];delta=p-self.position
        if self.name=='ground' and np.linalg.norm(delta[[0,2]])>1e-8:
            desired=-math.atan2(delta[2],delta[0]);diff=(desired-self.yaw+np.pi)%(2*np.pi)-np.pi
            if abs(diff)>1e-5 and np.linalg.norm(self.velocity)<1e-7:
                self.yaw+=np.clip(diff,-np.pi/2*DT,np.pi/2*DT)
                if abs(diff)>np.pi/2*DT:return
        assert planner.segment(self.position,p),('unsafe execution',self.name)
        self.distance+=float(np.linalg.norm(delta));self.position=p;self.velocity=v;self.queue.popleft()
    @property
    def camera(self):return self.position+([0,1.4,0] if self.name=='ground' else [0,0,0])

def observed_targets(platform,obs,targets,world):
    stable=np.linalg.norm(platform.velocity)<.08 and angle_between(platform.rotation,look_rotation(platform.camera,platform.look))<np.deg2rad(3)
    out=np.zeros(len(targets),bool)
    if not stable:return out
    depth=obs['depth_network'];h,w=depth.shape;f=w/2
    for i,t in enumerate(targets):
        if not qualified_geometry(platform.camera,t['center'],t['normal'],world,look_at=platform.look):continue
        q=(np.asarray(t['center'])-platform.camera)@platform.rotation
        if q[2]>=0:continue
        u=int(np.floor(w/2+f*q[0]/(-q[2])));v=int(np.floor(h/2-f*q[1]/(-q[2])))
        if not (1<=u<w-1 and 1<=v<h-1):continue
        measured=float(np.median(depth[v-1:v+2,u-1:u+2]))
        out[i]=measured>0 and abs(measured+q[2])<.15
    return out

class Visualizer:
    def __init__(self,renderer,world,targets,out):
        self.renderer=renderer;self.world=world;self.targets=targets;self.out=out;self.frames=[];self.frame_ticks=[];self.pipe=None
        self.font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
        self.small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
        exe=shutil.which('ffmpeg')
        if not exe:
            import imageio_ffmpeg
            exe=imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            self.pipe=subprocess.Popen([exe,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s','1280x840','-r','8','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p',
                '-crf','22','-movflags','+faststart',str(out/'demo.mp4')],stdin=subprocess.PIPE)
        self.gtrail=[];self.atrail=[]
    def frame(self,tick,g,a,go,ao,done,events):
        spectator=g.position+[11,10,-14];focus=(g.position+a.position)/2+[0,.5,0]
        obs=self.renderer.observe(spectator,focus);im=Image.new('RGB',(1280,840),'#101e2e');draw=ImageDraw.Draw(im)
        im.paste(Image.fromarray(obs['rgb'][...,:3]).resize((800,450)),(0,0))
        im.paste(Image.fromarray(go['rgb'][...,:3]),(0,480));im.paste(Image.fromarray(ao['rgb'][...,:3]),(640,480))
        draw.text((14,12),f'C919 | 9 LOCAL surface patches | t={tick*DT:.1f}s | {int(done.sum())}/9',font=self.font,fill='white',stroke_width=1,stroke_fill='black')
        draw.text((14,458),'UGV camera - engine / fuselage inspection',font=self.font,fill='#ff962c')
        draw.text((654,458),'UAV camera - upper wing / follow',font=self.font,fill='#22d3ee')
        def xy(p):return (int(820+(p[0]+22)/48*440),int(440-(p[2]+22)/44*380))
        # Boundary is a UGV-centre exclusion region, including body radius and
        # the 2 m surface clearance; it is NOT a line of inspection targets.
        for box in AStar(self.world,'ground').boxes:
            corners=[xy([box[i,0],0,box[j,2]]) for i,j in [(0,0),(1,0),(1,1),(0,1),(0,0)]]
            draw.line(corners,fill='#c48e43',width=1)
        for name,m in self.world.parts.items():
            if name=='apron':continue
            from scipy.spatial import ConvexHull
            pts=np.unique(m.vertices[:,[0,2]],axis=0)
            if len(pts)>2:
                hull=ConvexHull(pts);coords=[xy([p[0],0,p[1]]) for p in pts[hull.vertices]]
                draw.polygon(coords,fill='#75869b' if name!='service_cart' else '#b28639')
        for actor,color,trail in [(g,'#ff962c',self.gtrail),(a,'#22d3ee',self.atrail)]:
            trail.append(xy(actor.position))
            if len(actor.path)>1:draw.line([xy(p) for p in actor.path],fill=color,width=1)
            if len(actor.path)>1:
                station=np.asarray(actor.path[-1]);sx,sy=xy(station)
                draw.ellipse((sx-7,sy-7,sx+7,sy+7),outline=color,width=2)
                draw.line([xy(station),xy(actor.look)],fill='#b2bac6',width=1)
            if len(trail)>1:draw.line(trail,fill=color,width=3)
            x,y=xy(actor.position);draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
            draw.text((x+7,y),actor.name,font=self.small,fill=color)
            # Label the actual rendered robot in the spectator image.
            q=(actor.position+[0,.7 if actor.name=='ground' else 0,0]-spectator)@look_rotation(spectator,focus)
            if q[2]<0:
                sx=400+400*q[0]/(-q[2]);sy=225-400*q[1]/(-q[2])
                draw.ellipse((sx-7,sy-7,sx+7,sy+7),outline=color,width=2)
                draw.text((sx+9,sy-10),'UGV' if actor.name=='ground' else 'UAV',font=self.font,fill=color,stroke_width=1,stroke_fill='black')
        for i,target in enumerate(self.targets):
            x,y=xy(target['center']);draw.ellipse((x-3,y-3,x+3,y+3),fill='#4ade80' if done[i] else '#f472b6')
        draw.text((816,12),'UGV orange / UAV cyan | X right, Z up',font=self.small,fill='white')
        draw.text((816,58),'Amber: UGV centre exclusion | body + 2m',font=self.small,fill='#eec080')
        draw.text((816,78),'Dots: surface targets | rings: route goals',font=self.small,fill='white')
        draw.text((816,36),f'UGV: {g.mode} | UAV: {a.mode}',font=self.small,fill='white')
        if events:draw.text((816,416),events[-1]['message'][:52],font=self.small,fill='#d5e0ef')
        if self.pipe:self.pipe.stdin.write(np.asarray(im).tobytes())
        small=im.resize((800,525));self.frames.append(small);self.frame_ticks.append(tick)
        if len(self.frames)==1:im.save(self.out/'preview_start.jpg',quality=93)
        if int(done.sum())>0 and not (self.out/'preview_progress.jpg').exists():im.save(self.out/'preview_progress.jpg',quality=93)
        self.last=im
    def close(self):
        if self.pipe:
            self.pipe.stdin.close();assert self.pipe.wait()==0
        self.last.save(self.out/'preview_complete.jpg',quality=94)
        self.frames[0].save(self.out/'demo.gif',save_all=True,append_images=self.frames[1:],duration=125,loop=0)
        (self.out/'video_timeline.json').write_text(json.dumps(dict(fps=8,frame_ticks=self.frame_ticks,dt=DT)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name');ap.add_argument('--local-fixture',action='store_true');args=ap.parse_args()
    # The active task is now the whole-aircraft mission. The old one-side
    # fixture remains available only through an explicit historical option.
    if not args.local_fixture:
        from whole_aircraft_demo import main as whole_main
        return whole_main(args.name or 'whole_aircraft_v1')
    args.name=args.name or 'local_fixture_legacy'
    out=ROOT/'runs'/args.name
    if out.exists():raise FileExistsError(f'Preserve prior run; choose a new --name: {out}')
    out.mkdir(parents=True);started=time.time();world=CollisionWorld();targets=make_targets(world)
    ground=AStar(world,'ground');air=AStar(world,'air');g=Platform('ground',[16,0,-14]);a=Platform('air',[16,6,-13])
    groups={name:[t for t in targets if t['group']==name] for name in ['nacelle','fuselage','upper_wing']}
    events=[]
    def event(tick,message):events.append(dict(tick=tick,time_s=tick*DT,message=message));print(json.dumps(events[-1]),flush=True)
    def assign(actor,planner,group,tick):
        _,look,path=planner.inspection_station(actor.position,groups[group]);actor.look=look;actor.group=group
        actor.mode='inspect '+group;actor.command(path);event(tick,actor.name+' A* route -> '+group)
    assign(g,ground,'nacelle',0);assign(a,air,'upper_wing',0)
    g.rotation=look_rotation(g.camera,g.look);a.rotation=look_rotation(a.camera,a.look)
    renderer=AircraftRenderer((360,640));robots=Robots(renderer);viz=Visualizer(renderer,world,targets,out)
    dwell=np.zeros((2,len(targets)),int);done=np.zeros(len(targets),bool);trace=[];packets=[];data_g=[];data_a=[];data_ticks=[]
    previous_air=None;min_peer=np.inf;success=False;gprev=g.position.copy();aprev=a.position.copy()
    try:
        for tick in range(901):
            g.advance(ground);a.advance(air)
            # Relative swept bounding spheres: UGV enclosed by r=.90 at height .70, UAV r=.35.
            r0=aprev-(gprev+[0,.7,0]);r1=a.position-(g.position+[0,.7,0]);delta=r1-r0
            t=np.clip(-r0@delta/max(delta@delta,1e-12),0,1);peer=float(np.linalg.norm(r0+t*delta));min_peer=min(min_peer,peer)
            assert peer>PEER_MIN_CENTRE_DISTANCE,('peer separation violation',tick,peer)
            gprev=g.position.copy();aprev=a.position.copy()
            if a.mode=='follow':a.look=g.camera
            for actor in [g,a]:actor.rotation,_=turn(actor.rotation,look_rotation(actor.camera,actor.look),np.deg2rad(60)*DT)
            robots.update(g.position,a.position,g.yaw)
            go=robots.camera('ground',g.camera,g.rotation);ao=robots.camera('air',a.camera,a.rotation)
            qg=observed_targets(g,go,targets,world);qa=observed_targets(a,ao,targets,world)
            # The ground coordinator receives aerial evidence after one tick.
            received=np.zeros(len(targets),bool) if previous_air is None else previous_air['qualified']
            previous_air=dict(captured_tick=tick,qualified=qa.copy())
            dwell[0]=np.where(qg,dwell[0]+1,0);dwell[1]=np.where(received,dwell[1]+1,0)
            new=(dwell>=3).any(0)&~done
            for i in np.flatnonzero(new):
                done[i]=True;event(tick,'qualified: '+targets[i]['id'])
            packets.append(dict(captured_tick=tick,available_tick=tick+1,air_qualified=qa.tolist()))
            if tick%5==0 or new.any():
                data_g.append(go['depth_network']);data_a.append(ao['depth_network']);data_ticks.append(tick)
                viz.frame(tick,g,a,go,ao,done,events)
            trace.append(dict(tick=tick,time_s=tick*DT,ground=g.position.tolist(),air=a.position.tolist(),
                ground_velocity=g.velocity.tolist(),air_velocity=a.velocity.tolist(),ground_camera_rotation=g.rotation.tolist(),
                air_camera_rotation=a.rotation.tolist(),ground_mode=g.mode,air_mode=a.mode,done=done.tolist(),
                ground_qualified=qg.tolist(),air_received_qualified=received.tolist(),peer_distance_m=peer))
            def group_done(group):return all(done[i] for i,t in enumerate(targets) if t['group']==group)
            if not g.queue and np.linalg.norm(g.velocity)<1e-7:
                if g.group=='nacelle' and group_done('nacelle'):assign(g,ground,'fuselage',tick)
                elif g.group=='fuselage' and group_done('fuselage'):g.mode='completed'
            if not a.queue and np.linalg.norm(a.velocity)<1e-7 and group_done('upper_wing'):
                if a.mode!='follow':a.mode='follow';event(tick,'air -> follow ground with new A* goals')
                # Current observed ground state only. Stop-to-stop short commands, no future observation access.
                goal=g.position+g.velocity*2+FOLLOW_OFFSET
                if np.linalg.norm(a.position-goal)>.45:
                    direction=goal-a.position;short=a.position+direction*min(1.,2.5/np.linalg.norm(direction))
                    path=air.search(a.position,short)
                    if path is None:path=air.search(a.position,goal)
                    if path is not None:a.command(path)
            if done.all() and g.mode=='completed' and np.linalg.norm(a.position-(g.position+FOLLOW_OFFSET))<.5 and not a.queue:
                event(tick,'all 9 targets complete; UAV follow station reached');success=True
                viz.frame(tick,g,a,go,ao,done,events);break
            if tick%100==0:print(json.dumps(dict(tick=tick,done=int(done.sum()),ground=g.position.tolist(),air=a.position.tolist())),flush=True)
        # Full-size body closeups verify the two meshes are present, upright and correctly placed.
        cg=renderer.observe(g.position+[3,2.2,-3],g.position+[0,.7,0])['rgb']
        ca=renderer.observe(a.position+[1.7,1.1,-1.7],a.position)['rgb']
        closeup=Image.new('RGB',(1280,390),'#101e2e');closeup.paste(Image.fromarray(cg[...,:3]),(0,30));closeup.paste(Image.fromarray(ca[...,:3]),(640,30))
        draw=ImageDraw.Draw(closeup);draw.text((12,8),'UGV - actual simulator object',font=viz.font,fill='#ff962c');draw.text((652,8),'UAV - actual simulator object',font=viz.font,fill='#22d3ee')
        closeup.save(out/'robot_closeups.jpg',quality=95)
        report=dict(status='passed' if success else 'incomplete',targets_completed=int(done.sum()),targets_total=len(targets),
            aircraft_body_clearance_required_m=2.0,task_scope='nine local surface patches on one side, not whole-aircraft inspection',
            simulation_duration_s=tick*DT,ground_distance_m=g.distance,air_distance_m=a.distance,
            ground_astar_calls=len(ground.calls),air_astar_calls=len(air.calls),
            astar_expanded_nodes=sum(x['expanded_nodes'] for x in ground.calls+air.calls),
            min_peer_center_distance_m=min_peer,ground_speed_max_mps=max(np.linalg.norm(t['ground_velocity']) for t in trace),
            air_speed_max_mps=max(np.linalg.norm(t['air_velocity']) for t in trace),
            collected_depth_pairs=len(data_ticks),aerial_delay_s=DT,dt_s=DT,qualified_consecutive_steps=3,
            elapsed_wall_s=time.time()-started,
            protocol='engineering rule-demo; 180s cap, not the original 50s SOS evaluation',
            limits=['known static CAD, ideal localization and ideal communication except one-tick observation delay',
                    'kinematic robots; no wheel/rotor dynamics or aerodynamic effects',
                    'centre-ray depth/range/incidence/stability qualification, not defect-image quality',
                    'rule allocation and A*, no trained world model or learned benefit claim'])
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:
        (out/'trace.json').write_text(json.dumps(trace));(out/'events.json').write_text(json.dumps(events,indent=2))
        (out/'plans.json').write_text(json.dumps(ground.calls+air.calls,indent=2));(out/'aerial_packets.json').write_text(json.dumps(packets))
        (out/'targets.json').write_text(json.dumps(targets,indent=2))
        np.savez_compressed(out/'observations.npz',ticks=data_ticks,ground_depth=data_g,air_depth=data_a)
        if viz.frames:viz.close()
        renderer.close()
    assert success,'Rule demo did not complete; preserved evidence in '+str(out)

if __name__=='__main__':main()
