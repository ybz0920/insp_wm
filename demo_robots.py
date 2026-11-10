"""Visible mobile UGV/UAV meshes in Habitat; collision safety is in rule_planner."""
from pathlib import Path
import numpy as np
import trimesh
from scene_runtime import ROOT

def assets():
    out=ROOT/'robot_assets';out.mkdir(exist_ok=True)
    # Preserve the historical display asset. The v2 mast fits the original
    # radius .55 m / height 1.4 m collision envelope and unchanged camera pose.
    existing=(out/'ugv_collision_aligned_v2.glb',out/'uav.glb')
    if all(p.exists() and p.stat().st_size>0 for p in existing):return existing
    def make(name,objects):
        scene=trimesh.Scene()
        for i,(mesh,color) in enumerate(objects):
            mesh.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=color,metallicFactor=0.,roughnessFactor=.8))
            scene.add_geometry(mesh,geom_name=f'{name}_{i}')
        path=out/f'{name}.glb';scene.export(path);return path
    def box(center,size):
        m=trimesh.creation.box(size);m.apply_translation(center);return m
    def cyl(center,r,h):
        m=trimesh.creation.cylinder(r,h,sections=20)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]));m.apply_translation(center);return m
    orange=[245,115,23,255];black=[28,36,44,255];cyan=[18,185,226,255]
    ugv=[(box([0,.4,0],[.72,.45,.60]),orange),(box([.18,.90,0],[.06,1.,.06]),black),
         (box([.18,1.35,0],[.18,.10,.17]),cyan)]
    for x in [-.24,.24]:
        for z in [-.29,.29]:
            m=trimesh.creation.cylinder(.16,.12,sections=20);m.apply_translation([x,.16,z]);ugv.append((m,black))
    uav=[(box([0,0,0],[.23,.12,.23]),cyan),(box([0,0,0],[.58,.035,.04]),black),
         (box([0,0,0],[.04,.035,.58]),black),(box([0,-.12,0],[.1,.1,.1]),orange)]
    for x,z in [(-.22,0),(.22,0),(0,-.22),(0,.22)]:uav.append((cyl([x,.04,z],.09,.015),black))
    return make('ugv_collision_aligned_v2',ugv),existing[1] if existing[1].exists() else make('uav',uav)

class Robots:
    def __init__(self,renderer):
        import habitat_sim
        self.renderer=renderer;self.objects={}
        paths=assets();templates=renderer.sim.get_object_template_manager();manager=renderer.sim.get_rigid_object_manager()
        for name,path in zip(['ground','air'],paths):
            attr=habitat_sim.attributes.ObjectAttributes(name)
            attr.render_asset_handle=str(path);attr.collision_asset_handle=str(path)
            # Preserve UGV ground-contact origin; default COM recentering sinks it into the apron.
            attr.compute_COM_from_shape=False
            idx=templates.register_template(attr)
            obj=manager.add_object_by_template_id(idx,light_setup_key='inspection_daylight')
            obj.motion_type=habitat_sim.physics.MotionType.KINEMATIC
            self.objects[name]=obj

    def update(self,ground,air,yaw):
        import magnum as mn
        self.objects['ground'].translation=mn.Vector3(*map(float,ground))
        self.objects['ground'].rotation=mn.Quaternion.rotation(mn.Rad(float(yaw)),mn.Vector3.y_axis())
        self.objects['air'].translation=mn.Vector3(*map(float,air))

    def camera(self,name,position,rotation):
        """Ideal external camera: hide only its own body, preserving the peer in view."""
        import quaternion
        import magnum as mn
        obj=self.objects[name];saved=obj.translation;obj.translation=mn.Vector3(0.,-100.,0.)
        try:
            state=self.renderer.habitat_sim.AgentState();state.position=np.asarray(position,float)
            state.rotation=quaternion.from_rotation_matrix(rotation)
            self.renderer.sim.get_agent(0).set_state(state)
            return {k:v.copy() for k,v in self.renderer.sim.get_sensor_observations().items()}
        finally:obj.translation=saved
