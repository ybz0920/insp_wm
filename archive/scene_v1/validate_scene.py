"""Build evidence for the scene, NOT evidence of learned policy performance."""
from pathlib import Path
import json,time
import numpy as np
from PIL import Image,ImageDraw
from scene_runtime import ROOT,CollisionWorld,AircraftRenderer,look_rotation

OUT=ROOT/'validation'

def main():
    OUT.mkdir(exist_ok=True);t=time.time();world=CollisionWorld()
    parts=world.parts
    aircraft=[m for n,m in parts.items() if n not in ['apron','service_cart']]
    lo=np.min([m.bounds[0] for m in aircraft],axis=0);hi=np.max([m.bounds[1] for m in aircraft],axis=0)
    dims=(hi-lo)[[0,2,1]]
    assert np.allclose(dims,[38.9,35.8,11.95],atol=1e-5),dims
    assert all(m.is_watertight for m in parts.values())
    tests={
      'solid_fuselage_interior_rejected':not world.air_segment([0,3.98,0],[1,3.98,0]),
      'wing_crossing_rejected':not world.air_segment([0,2.0,-10],[0,6,-10]),
      'engine_shell_crossing_rejected':not world.air_segment([5,2,-9],[5,2,-3]),
      'gear_ground_crossing_rejected':not world.ground_segment([2,0,-3.81],[-1,0,-3.81]),
      'free_apron_ground_route':world.ground_segment([22,0,-10],[22,0,10]),
      'low_altitude_air_route':world.air_segment([22,4,-10],[22,4,10]),
      'above_wing_air_route':world.air_segment([5,7,-12],[-8,7,-12]),
      'under_engine_ground_route_rejected':not world.ground_segment([9,0,-6.13],[2,0,-6.13]),
      'altitude_limit_enforced':not world.air_segment([22,14,0],[22,16,0]),
      'airframe_blocks_far_side':not world.visible([0,4,-8],[[0,3.98,1.98]])[0],
      'near_side_visible':bool(world.visible([10,4,-8],[[10,3.98,-1.98]])[0]),
    }
    print(json.dumps(tests),flush=True)
    assert all(tests.values()),tests
    views=[
      ('01_overview',[34,25,-38],[0,3,0]),
      ('02_front',[30,5,0],[0,4,0]),
      ('03_ground_engine',[12,1.4,-9],[5.5,2,-6.13]),
      ('04_ground_gear',[5,1.4,-4.8],[.7,.8,-3.81]),
      ('05_air_wing',[1,8,-11],[-1,3.7,-10]),
      ('06_air_tail',[-23,13,-12],[-15,7,0]),
    ]
    renderer=AircraftRenderer();checks=[];panels=[]
    try:
        for name,p,target in views:
            obs=renderer.observe(p,target);rgb=Image.fromarray(obs['rgb'][...,:3]);rgb.save(OUT/(name+'.png'))
            np.savez_compressed(OUT/(name+'_sensors.npz'),depth=obs['depth'],depth_network=obs['depth_network'],
                                camera_position=p,camera_rotation=look_rotation(p,target))
            assert np.isfinite(obs['depth']).all() and obs['depth'].max()>0
            assert obs['depth_network'].shape==(128,128)
            h,w=obs['depth'].shape
            # Interior image ray endpoints from camera z-depth must lie on scene surfaces.
            yy,xx=np.meshgrid(np.arange(16,h,32),np.arange(16,w,32),indexing='ij')
            z=obs['depth'][yy,xx].ravel();fx=w/2
            dirs=np.c_[((xx.ravel()+.5)-w/2)/fx,-((yy.ravel()+.5)-h/2)/fx,-np.ones(len(z))]
            endpoints=np.asarray(p)+((dirs*z[:,None])@look_rotation(p,target).T)
            valid=(z>0)&(z<145)
            d=world.distance(endpoints[valid])
            # Marker decals may be a few cm off the physical mesh.
            fraction=float(np.mean(d<.08));assert fraction>.94,(name,fraction,float(np.max(d)))
            checks.append(dict(view=name,valid_depth_fraction=float(valid.mean()),
                depth_surface_alignment_fraction=fraction,network_depth_shape=list(obs['depth_network'].shape)))
            canvas=Image.new('RGB',(640,420),'#142232');canvas.paste(rgb,(0,30))
            ImageDraw.Draw(canvas).text((12,8),name.replace('_',' '),fill='white');panels.append(canvas)
        contact=Image.new('RGB',(1280,1260),'#142232')
        for i,p in enumerate(panels):contact.paste(p,((i%2)*640,(i//2)*420))
        contact.save(OUT/'scene_preview.jpg',quality=95)
    finally:renderer.close()
    report=dict(status='passed',aircraft_dimensions_length_span_height_m=dims.tolist(),
        closed_collision_components=len(parts),geometry_tests=tests,sensor_tests=checks,
        elapsed_s=time.time()-t,scope='Scene geometry/sensing only; no joint trained policy result')
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
