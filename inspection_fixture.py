"""Executable scene fixture: nine targets, paired real observations, checked routes.

This is a scripted environment acceptance run, not a learned planning experiment.
It intentionally does not modify or claim to evaluate the original SOS score.
"""
import json,math,sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image,ImageDraw
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,qualified_geometry,look_rotation

def make_targets(world):
    groups=[('nacelle','left_nacelle',[[x,2,-7.48] for x in [4.3,5.3,6.3]],
             [5.3,1.4,-10],[5.3,3.,-10]),
            ('fuselage','fuselage',[[x,3.98,-1.98] for x in [8,9,10]],
             [12,1.4,-4],[9,4.,-5]),
            ('upper_wing','left_wing',[[x,3.8,-10] for x in [-.5,-1.5,-2.5]],
             [-1.5,1.4,-10],[-1.5,7,-10])]
    targets=[]
    for group,part,queries,g,a in groups:
        m=world.parts[part];points,_,ids=trimesh.proximity.closest_point(m,np.asarray(queries,float))
        for i,(p,face) in enumerate(zip(points,ids)):
            n=m.face_normals[face]
            eg=qualified_geometry(g,p,n,world);ea=qualified_geometry(a,p,n,world)
            assert eg or ea,(group,i)
            targets.append(dict(id=f'{group}_{i}',group=group,component=part,center=p.tolist(),normal=n.tolist(),
                patch_radius_m=.18,ground_candidate_camera=g,air_candidate_camera=a,
                geometric_ground_eligible=bool(eg),geometric_air_eligible=bool(ea)))
    assert not any(t['geometric_ground_eligible'] for t in targets if t['group']=='upper_wing')
    return targets

def timed_route(points,speed,acceleration,dt=.2,dwell=1.):
    """Stop at waypoints with continuous trapezoidal velocity, sampled on control ticks."""
    points=np.asarray(points,float);out=[points[0]];times=[0.];vel=[np.zeros(3)]
    for a,b in zip(points[:-1],points[1:]):
        length=np.linalg.norm(b-a);direction=(b-a)/length
        ta=min(speed/acceleration,np.sqrt(length/acceleration));v=ta*acceleration
        tc=max(0.,(length-v*ta)/v);duration=2*ta+tc
        # Stretch to integer ticks; stretching only lowers speed/acceleration.
        count=int(np.ceil(duration/dt));stretch=count*dt/duration
        for j in range(1,count+1):
            t=j*dt/stretch
            if t<ta:s=.5*acceleration*t*t;vs=acceleration*t
            elif t<ta+tc:s=.5*v*ta+v*(t-ta);vs=v
            else:q=duration-t;s=length-.5*acceleration*q*q;vs=acceleration*q
            out.append(a+direction*s);vel.append(direction*vs/stretch);times.append(times[-1]+dt)
        for _ in range(round(dwell/dt)):
            out.append(b);vel.append(np.zeros(3));times.append(times[-1]+dt)
    return np.asarray(out),np.asarray(vel),np.asarray(times)

def main():
    world=CollisionWorld();targets=make_targets(world)
    groute=np.array([[12,0,-13],[5.3,0,-13],[5.3,0,-10],[5.3,0,-13],[14,0,-13],[14,0,-4],[12,0,-4]])
    aroute=np.array([[12,5,-13],[5.3,5,-10],[5.3,3,-10],[5.3,7,-10],[-1.5,7,-10],[9,7,-5],[9,4,-5]])
    gs=[world.ground_segment(a,b) for a,b in zip(groute[:-1],groute[1:])]
    aa=[world.air_segment(a,b) for a,b in zip(aroute[:-1],aroute[1:])]
    assert all(gs) and all(aa),(gs,aa)
    (ROOT/'assets/inspection_tasks.json').write_text(json.dumps(dict(targets=targets,
        ground_route=groute.tolist(),air_route=aroute.tolist(),
        use='scripted scene acceptance fixture; not a trained policy or final evaluation protocol'),indent=2))
    gp,gv,gt=timed_route(groute,.6,.5);ap,av,at=timed_route(aroute,.8,.8)
    assert np.linalg.norm(gv,axis=1).max()<=.6+1e-6 and np.linalg.norm(av,axis=1).max()<=.8+1e-6
    assert np.linalg.norm(np.diff(gv,axis=0),axis=1).max()/.2<=.5+1e-6
    assert np.linalg.norm(np.diff(av,axis=0),axis=1).max()/.2<=.8+1e-6
    OUT=ROOT/'validation';renderer=AircraftRenderer((240,400));frames=[];depth_g=[];depth_a=[];meta=[]
    # Geometry for candidate generation is public. Depth is acquired ONLY at the executed pose.
    try:
        for tick in range(0,max(len(gp),len(ap)),10):
            gi=min(tick,len(gp)-1);ai=min(tick,len(ap)-1)
            ground=gp[gi]+[0,1.4,0];air=ap[ai]
            ground_target=np.array([5.3,2,-7.48]) if tick*.2<gt[-1]*.5 else np.array([9,3.98,-1.98])
            air_target=np.array([5.3,2,-7.48]) if tick*.2<at[-1]*.4 else (
                np.array([-1.5,3.8,-10]) if tick*.2<at[-1]*.75 else np.array([9,3.98,-1.98]))
            go=renderer.observe(ground,ground_target);ao=renderer.observe(air,air_target)
            depth_g.append(go['depth_network']);depth_a.append(ao['depth_network'])
            meta.append(dict(tick=tick,time_s=tick*.2,ground_camera=ground.tolist(),air_camera=air.tolist(),
                             ground_rotation=look_rotation(ground,ground_target).tolist(),
                             air_rotation=look_rotation(air,air_target).tolist(),
                             aerial_received_tick=tick+1))
            frame=Image.new('RGB',(800,270),'#142232');frame.paste(Image.fromarray(go['rgb'][...,:3]),(0,30))
            frame.paste(Image.fromarray(ao['rgb'][...,:3]),(400,30));draw=ImageDraw.Draw(frame)
            draw.text((10,8),f'UGV camera | t={tick*.2:.1f}s',fill='white')
            draw.text((410,8),'UAV camera | scripted scene check',fill='white');frames.append(frame)
        frames[0].save(OUT/'air_ground_scene_demo.gif',save_all=True,append_images=frames[1:],duration=200,loop=0)
    finally:renderer.close()
    np.savez_compressed(OUT/'paired_scene_observations.npz',ground_depth=depth_g,air_depth=depth_a,
        ground_position=gp,air_position=ap,ground_velocity=gv,air_velocity=av,ground_time=gt,air_time=at)
    (OUT/'paired_observation_poses.json').write_text(json.dumps(meta,indent=2))
    report=dict(status='passed',targets=len(targets),ground_eligible_at_fixture_stations=sum(t['geometric_ground_eligible'] for t in targets),
        air_eligible_at_fixture_stations=sum(t['geometric_air_eligible'] for t in targets),
        ground_segments_validated=gs,air_segments_validated=aa,ground_duration_s=float(gt[-1]),air_duration_s=float(at[-1]),
        paired_real_sensor_frames=len(meta),ground_max_speed=float(np.linalg.norm(gv,axis=1).max()),
        air_max_speed=float(np.linalg.norm(av,axis=1).max()),
        limits=['Scripted independent routes, NOT learned joint planning',
                'Camera look-at is ideal here; gimbal dynamics not tested',
                'No score or original deadline changed; fixture durations are engineering timings',
                'Receive timestamps supplied, no end-to-end communication controller tested'])
    (OUT/'fixture_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
