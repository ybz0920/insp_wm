"""C919 public-dimension inspection proxy. Parametric geometry, NOT OEM CAD."""
from pathlib import Path
import json, hashlib
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'assets'
# Construction coordinates: X nose, Y left wing, Z up. Export: X nose,Y up,Z right.
T = np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]], float)

def world(p):
    return np.asarray(p) @ T[:3,:3].T

def loft(xs, radii, heights, sections=64):
    rings=[]
    for x,r,h in zip(xs,radii,heights):
        a=np.arange(sections)*2*np.pi/sections
        rings.append(np.c_[np.full(sections,x),r*np.cos(a),h+r*np.sin(a)])
    v=np.concatenate(rings); f=[]
    for k in range(len(xs)-1):
        for j in range(sections):
            a=k*sections+j; b=k*sections+(j+1)%sections;c=b+sections;d=a+sections
            f.extend([[a,b,c],[a,c,d]])
    v=np.vstack([v,[xs[0],0,heights[0]],[xs[-1],0,heights[-1]]])
    for j in range(sections):
        f.extend([[len(v)-2,(j+1)%sections,j],
                  [len(v)-1,(len(xs)-1)*sections+j,(len(xs)-1)*sections+(j+1)%sections]])
    m=trimesh.Trimesh(v,f,process=True);m.fix_normals();return m

def tube(x0,x1,y,z,r,inner):
    n=64;a=np.arange(n)*2*np.pi/n;v=[];f=[]
    for x,rad in [(x0,r),(x1,r),(x0,inner),(x1,inner)]:
        v.extend(np.c_[np.full(n,x),y+rad*np.cos(a),z+rad*np.sin(a)])
    for l,h in [(0,1),(3,2),(2,0),(1,3)]:
        for j in range(n):
            k=(j+1)%n;a0=l*n+j;b=l*n+k;c=h*n+k;d=h*n+j
            f.extend([[a0,b,c],[a0,c,d]])
    m=trimesh.Trimesh(v,f,process=True);m.fix_normals();return m

def box(center,size):
    m=trimesh.creation.box(size);m.apply_translation(center);return m

def cylinder(center,radius,length,axis='z'):
    m=trimesh.creation.cylinder(radius,length,sections=32)
    if axis=='x':m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    if axis=='y':m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    m.apply_translation(center);return m

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    scene=trimesh.Scene();colliders={};records=[];task_meshes={}
    def add(name,m,color,collision=True,inspect=False):
        m.apply_transform(T)
        m.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=color,metallicFactor=0.0,roughnessFactor=.85,doubleSided=False))
        scene.add_geometry(m,geom_name=name,node_name=name)
        if collision:
            assert m.is_watertight and m.is_winding_consistent,name
            colliders[name]=m.copy()
        if inspect:task_meshes[name]=m.copy()
        records.append(dict(name=name,collision=collision,inspectable=inspect,
                            bounds_m=m.bounds.tolist(),triangles=len(m.faces),watertight=bool(m.is_watertight)))
    white=[218,226,234,255];blue=[35,94,154,255];metal=[133,146,158,255];dark=[35,40,46,255]
    add('fuselage',loft([-19.45,-18,-16,-13,-10,0,11,14,16,18,19.45],
        [.06,.45,1.0,1.65,1.98,1.98,1.98,1.85,1.55,.9,.04],
        [5.15,4.95,4.5,4.1,3.98,3.98,3.98,3.98,3.9,3.5,3.2]),white,inspect=True)
    fairing=trimesh.creation.icosphere(subdivisions=3)
    fairing.apply_scale([4.8,1.8,.75]);fairing.apply_translation([0,0,2.2])
    add('belly_fairing',fairing,metal,inspect=True)
    for side,label in [(1,'left'),(-1,'right')]:
        # Swept, tapered, dihedral wing solid, with shared render/collision geometry.
        p=np.array([[5.8,side*1.5,2.85],[-2.5,side*1.5,2.85],[-6.4,side*16.7,4.25],[-4.9,side*16.7,4.25]])
        q=p.copy();q[:,2]+=[.45,.45,.12,.12]
        add(label+'_wing',trimesh.convex.convex_hull(np.vstack([p,q])),white,inspect=True)
        p=np.array([[-4.9,side*16.65,4.25],[-6.4,side*16.65,4.25],[-7.1,side*17.9,5.35],[-6.2,side*17.9,5.35]])
        q=p.copy();q[:,2]+=.08
        add(label+'_winglet',trimesh.convex.convex_hull(np.vstack([p,q])),blue,inspect=True)
        p=np.array([[-12,side*.7,5.1],[-18.4,side*.7,5.1],[-18.5,side*6.3,5.6],[-16.5,side*6.3,5.6]])
        q=p.copy();q[:,2]+=.22
        add(label+'_horizontal_tail',trimesh.convex.convex_hull(np.vstack([p,q])),white,inspect=True)
        add(label+'_pylon',box([4.8,side*6.13,3.05],[3.3,.4,1.5]),metal,inspect=True)
        add(label+'_nacelle',tube(3.37,7.37,side*6.13,2.,1.35,1.05),white,inspect=True)
        add(label+'_fan',cylinder([6.75,side*6.13,2.],1.05,.1,'x'),dark,inspect=True)
        for j in range(12):
            a=j*np.pi/6
            blade=box([6.82,side*6.13+.55*np.cos(a),2.+.55*np.sin(a)],[.04,.5,.09])
            # Decoration stays out of collision oracle; fan backing is physical.
            add(label+f'_blade_{j}',blade,metal,collision=False)
        add(label+'_main_strut',cylinder([.7,side*3.81,1.65],.12,2.2),metal,inspect=True)
        add(label+'_axle',cylinder([.7,side*3.81,.58],.10,1.15,'y'),metal)
        for dy in [-.43,.43]:
            add(label+f'_wheel_{dy}',cylinder([.7,side*3.81+dy,.58],.58,.5,'y'),dark,inspect=True)
        # Passenger windows are intentionally visual markers, not extra obstacles.
        for j,x in enumerate(np.arange(-10,13,.65)):
            # Project window centres onto the same fuselage loft, including taper.
            rad=np.interp(x,[-10,11,14],[1.98,1.98,1.85]);y=np.sqrt(rad*rad-.65**2)
            add(label+f'_window_{j}',box([x,side*(y+.01),4.63],[.25,.025,.26]),[20,47,65,255],collision=False)
        for j,x in enumerate([14.4,-12.2]):
            rad=np.interp(x,[-13,-10,11,14,16],[1.65,1.98,1.98,1.85,1.55])
            add(label+f'_door_{j}',box([x,side*rad,3.95],[.75,.03,1.5]),metal,collision=False)
    p=np.array([[-11.7,-.18,5.35],[-18.8,-.18,5.35],[-18.4,-.08,11.95],[-16.6,-.08,11.95]])
    q=p.copy();q[:,1]*=-1
    add('vertical_tail',trimesh.convex.convex_hull(np.vstack([p,q])),blue,inspect=True)
    add('nose_strut',cylinder([14.17,0,1.25],.09,1.8),metal,inspect=True)
    for y in [-.23,.23]:add(f'nose_wheel_{y}',cylinder([14.17,y,.36],.36,.25,'y'),dark,inspect=True)
    # Cockpit glazing is an approximate visual cue; cabin interior is out of scope.
    for side in [-1,1]:add(f'cockpit_{side}',box([17.,side*.78,4.6],[1.1,.7,.07]),[20,47,65,255],collision=False)
    add('apron',box([0,0,-.15],[90,80,.3]),[100,108,114,255])
    # A parked service unit supplies a visible but static ground obstruction.
    add('service_cart',box([10,10,.8],[3,1.4,1.6]),[230,164,38,255])
    for x in [-30,30]:add(f'apron_line_{x}',box([x,0,.006],[.12,65,.012]),[235,196,38,255],collision=False)
    add('stand_centerline',box([26,0,.008],[12,.12,.016]),[235,196,38,255],collision=False)
    scene.export(OUT/'c919_apron.glb')
    collision_scene=trimesh.Scene()
    for name,m in colliders.items():collision_scene.add_geometry(m,geom_name=name,node_name=name)
    collision_scene.export(OUT/'collision.glb')
    np.savez_compressed(OUT/'collision_parts.npz',**{k:m.triangles for k,m in colliders.items()})
    # Per-triangle surface labels; reject hidden intersections, not only named parts.
    combined=trimesh.util.concatenate(list(colliders.values()));external={}
    for name,m in task_meshes.items():
        pts=m.triangles_center;mnorm=m.face_normals;active=np.ones(len(pts),bool)
        for other,obstacle in colliders.items():
            if other==name:continue
            b=obstacle.bounds
            near=np.all((pts>b[0])&(pts<b[1]),axis=1)
            if near.any():active[near]&=~obstacle.contains(pts[near]+.005*mnorm[near])
        external[name]=active
    np.savez_compressed(OUT/'surface_labels.npz',
        triangles=np.concatenate([m.triangles for m in task_meshes.values()]),
        normals=np.concatenate([m.face_normals for m in task_meshes.values()]),
        components=np.concatenate([np.repeat(n,len(m.faces)) for n,m in task_meshes.items()]),
        external=np.concatenate(list(external.values())))
    # Scene contract shared by renderer/planner; no undocumented coordinate rotation.
    config=dict(version=1,provenance='C919 public-dimension parametric proxy; not manufacturer CAD',
        units='metres',axes={'x':'toward nose','y':'up','z':'right wing'},
        length_m=38.90,wingspan_m=35.80,height_m=11.95,fuselage_width_m=3.96,apron_m=[90,80],
        source=dict(url='https://www.comac.cc/fujian/c919acap_cn.pdf',pdf_pages=[31,33,34],
                    dimension_revision='02-02 DM003 2025-10-17',accessed='2026-11-09'),
        nominal_geometry=dict(nose_gear_from_nose_m=5.28,wheelbase_m=13.47,main_gear_track_m=7.62,
            main_outer_wheel_width_m=8.98,engine_axis_offset_m=6.13,engine_front_from_nose_m=12.08,
            horizontal_tail_span_m=12.60,engine_bottom_m=.65,belly_bottom_m=1.45),
        approximations=['cross sections, local contours, wing chord/thickness, pylon and gear geometry',
            'nominal envelope and selected lower-clearance values, not one certified loading condition',
            'visual windows/doors/cockpit are approximate markers; no actual defect textures'],
        render_asset='c919_apron.glb',collision_asset='collision.glb',
        ugv=dict(body_radius_m=.55,body_height_m=1.4,camera_height_m=1.4,max_speed_mps=.6),
        uav=dict(body_radius_m=.35,planning_margin_m=.25,altitude_m=[1.2,15],max_speed_mps=.8,max_acceleration_mps2=.8),
        camera=dict(hfov_deg=90,depth_far_m=150,network_resolution=[128,128]),
        components=records,
        limits=['kinematic planning, no rotor dynamics or aerodynamic ground effect',
                'ideal camera/pose; no validated defect, glare or blur model',
                'static parked aircraft; service cart is static in this scene version'])
    (OUT/'scene.json').write_text(json.dumps(config,indent=2))
    (OUT/'c919.stage_config.json').write_text(json.dumps({
        'render_asset':'c919_apron.glb','collision_asset':'collision.glb',
        'up':[0,1,0],'front':[0,0,-1],'units_to_meters':1.0,
        'requires_lighting':True,'is_collidable':True},indent=2))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(status='built',components=len(records),colliders=len(colliders),
                         triangles=len(combined.faces),bounds=combined.bounds.tolist())))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'generated_scene/assets',
                        help='New geometry directory; default preserves the verified V8 assets.')
    args=parser.parse_args();OUT=args.output.resolve();main()
