"""Standalone C919 scene adapter for the existing Habitat/SOS runtime.

Physics contract: exact triangle ray visibility + conservative swept-body checks,
kinematic execution, no Bullet/PX4 claim. All APIs use metres and Y-up.
"""
from pathlib import Path
import json
import numpy as np
import trimesh
from safety import GROUND_MARGIN,AIR_MARGIN,AIR_ALTITUDE

ROOT=Path(__file__).resolve().parent

def look_rotation(position,target):
    f=np.asarray(target,float)-position;f/=np.linalg.norm(f)
    r=np.cross(f,[0,1.,0])
    if np.linalg.norm(r)<1e-8:r=np.array([1.,0,0])
    r/=np.linalg.norm(r);u=np.cross(r,f)
    return np.column_stack([r,u,-f])

class CollisionWorld:
    def __init__(self):
        raw=np.load(ROOT/'assets/collision_parts.npz')
        self.parts={k:trimesh.Trimesh(vertices=v.reshape(-1,3),faces=np.arange(v.size//3).reshape(-1,3),process=True)
                    for k,v in raw.items()}
        self.mesh=trimesh.util.concatenate(list(self.parts.values()))
        self.body_mesh=trimesh.util.concatenate([m for n,m in self.parts.items() if n!='apron'])

    def distance(self,points,ground=False):
        p=np.asarray(points,float).reshape(-1,3)
        mesh=self.body_mesh if ground else self.mesh
        _,d,_=trimesh.proximity.closest_point(mesh,p)
        # Unsigned triangle distance alone is NOT a free-space test inside solids.
        for name,m in self.parts.items():
            if ground and name=='apron':continue
            b=m.bounds;near=np.all((p>=b[0])&(p<=b[1]),axis=1)
            ids=np.flatnonzero(near)
            if len(ids):d[ids[m.contains(p[ids])]]=0
        return d

    def air_segment(self,a,b,radius=.35,margin=AIR_MARGIN,altitude=AIR_ALTITUDE):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if min(a[1],b[1])<altitude[0] or max(a[1],b[1])>altitude[1]:return False
        if np.any(np.abs(np.array([a,b])[:,[0,2]])>np.array([44,39])):return False
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/.15))+1)
        p=np.linspace(a,b,n);d=self.distance(p);gap=np.linalg.norm(b-a)/(n-1)
        # 1-Lipschitz lower bound valid throughout each interval, including endpoints.
        bound=np.minimum(np.minimum(d[:-1],d[1:]),(d[:-1]+d[1:]-gap)/2)
        return bool(np.all(bound>radius+margin))

    def ground_segment(self,a,b,radius=.55,height=1.4,margin=GROUND_MARGIN,sampling_step=.15):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if abs(a[1])>1e-8 or abs(b[1])>1e-8:return False
        if np.any(np.abs(np.array([a,b])[:,[0,2]])>np.array([43,38])):return False
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/sampling_step))+1)
        levels=np.arange(.05,height,.1)
        p=np.linspace(a,b,n)[:,None,:]+np.array([0,1,0])[None,None,:]*levels[None,:,None]
        d=self.distance(p.reshape(-1,3),ground=True).reshape(n,-1)
        gap=np.linalg.norm(b-a)/(n-1)
        # Spheres cover the whole vertical cylinder, not only its centreline.
        bound=np.minimum(np.minimum(d[:-1],d[1:]),(d[:-1]+d[1:]-gap)/2)
        return bool(np.all(bound>np.sqrt(radius**2+.05**2)+margin))

    def visible(self,origin,points,tolerance=.015):
        origin=np.asarray(origin,float);points=np.asarray(points,float).reshape(-1,3)
        vectors=points-origin;length=np.linalg.norm(vectors,axis=1)
        locations,ray,_=self.mesh.ray.intersects_location(np.repeat(origin[None],len(points),axis=0),
                vectors/np.maximum(length[:,None],1e-9),multiple_hits=False)
        nearest=np.full(len(points),np.inf);nearest[ray]=np.linalg.norm(locations-origin,axis=1)
        return nearest>=length-tolerance

class AircraftRenderer:
    def __init__(self,resolution=(384,640),gpu=0):
        import habitat_sim
        import magnum as mn
        if gpu not in (0,1):raise ValueError('At most physical GPUs 0/1 are authorized')
        self.habitat_sim=habitat_sim;self.resolution=resolution
        cfg=habitat_sim.SimulatorConfiguration()
        cfg.scene_id=str(ROOT/'assets/c919.stage_config.json')
        cfg.enable_physics=False;cfg.gpu_device_id=gpu
        cfg.override_scene_light_defaults=True;cfg.scene_light_setup='inspection_daylight'
        agent=habitat_sim.agent.AgentConfiguration();sensors=[]
        for name,typ,res in [('rgb',habitat_sim.SensorType.COLOR,resolution),
                             ('depth',habitat_sim.SensorType.DEPTH,resolution),
                             ('depth_network',habitat_sim.SensorType.DEPTH,(128,128))]:
            s=habitat_sim.CameraSensorSpec();s.uuid=name;s.sensor_type=typ
            s.resolution=list(res);s.position=mn.Vector3(0.,0.,0.);s.hfov=mn.Deg(90);s.near=.05;s.far=150.
            sensors.append(s)
        agent.sensor_specifications=sensors
        self.sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]))
        self.sim.set_light_setup([
            habitat_sim.gfx.LightInfo(vector=mn.Vector4(-.5,-1.,.5,0.),color=mn.Color3(1.2,1.2,1.2),model=habitat_sim.gfx.LightPositionModel.Global),
            habitat_sim.gfx.LightInfo(vector=mn.Vector4(.5,-1.,-.5,0.),color=mn.Color3(.8,.8,.8),model=habitat_sim.gfx.LightPositionModel.Global),
            habitat_sim.gfx.LightInfo(vector=mn.Vector4(0.,0.,-1.,0.),color=mn.Color3(.65,.65,.65),model=habitat_sim.gfx.LightPositionModel.Camera),
        ],'inspection_daylight')
        attrs=self.sim.get_stage_initialization_template()
        assert np.allclose(attrs.orient_up,[0,1,0]) and np.allclose(attrs.orient_front,[0,0,-1]),'Coordinate mismatch'

    def observe(self,position,target):
        import quaternion
        state=self.habitat_sim.AgentState();state.position=np.asarray(position,float)
        state.rotation=quaternion.from_rotation_matrix(look_rotation(position,target))
        self.sim.get_agent(0).set_state(state)
        obs=self.sim.get_sensor_observations()
        return {k:v.copy() for k,v in obs.items()}

    def close(self):self.sim.close()

def qualified_geometry(camera,target,normal,world,max_range=8.,max_incidence=65.,hfov=90.,look_at=None):
    """Geometry gate only. This does not measure blur/defects or substitute for RGB/depth."""
    camera,target,normal=map(lambda x:np.asarray(x,float),(camera,target,normal))
    delta=camera-target;d=np.linalg.norm(delta)
    if not 1<=d<=max_range or delta@normal/max(d,1e-9)<np.cos(np.radians(max_incidence)):return False
    if look_at is not None:
        f=np.asarray(look_at)-camera;v=target-camera
        if f@v/(np.linalg.norm(f)*d)<np.cos(np.radians(hfov/2)):return False
    return bool(world.visible(camera,[target])[0])
