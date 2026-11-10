"""Nine distinct surface targets around the aircraft, not a mirrored local fixture."""
import json
import numpy as np
import trimesh
from scene_runtime import ROOT, CollisionWorld
from rule_planner import AStar

TASK_VERSION='c919_whole_perimeter_nine_v1'
# X toward nose, Y up, Z toward aircraft right. Queries are projected to CAD.
SPECS=[
    ('nose','机头','fuselage',[19.,2.7,0.],'ground'),
    ('left_front_fuselage','左前机身','fuselage',[12.,3.98,-2.],'ground'),
    ('left_nacelle','左发动机短舱','left_nacelle',[5.3,2.,-7.48],'ground'),
    ('left_outer_wing','左外翼上表面','left_wing',[-5.1,7.,-14.5],'air'),
    ('left_tail','左水平尾翼','left_horizontal_tail',[-17.,8.,-4.5],'air'),
    ('right_tail','右水平尾翼','right_horizontal_tail',[-17.,8.,4.5],'air'),
    ('right_outer_wing','右外翼上表面','right_wing',[-5.1,7.,14.5],'air'),
    ('right_nacelle','右发动机短舱','right_nacelle',[5.3,2.,7.48],'ground'),
    ('right_front_fuselage','右前机身','fuselage',[12.,3.98,2.],'ground'),
]
GROUND_TRANSIT={3:[-7.,0.,-22.],4:[-23.,0.,-10.],5:[-23.,0.,10.],6:[-7.,0.,22.]}
HOME=np.array([25.,0.,0.])

def make_whole_targets(world):
    targets=[]
    for i,(name,label,part,query,owner) in enumerate(SPECS):
        mesh=world.parts[part];point,_,face=trimesh.proximity.closest_point(mesh,np.array([query]))
        targets.append(dict(id=f'T{i+1}',group=name,label=label,component=part,
            center=point[0].tolist(),normal=mesh.face_normals[face[0]].tolist(),
            owner=owner,patch_radius_m=.18,meaning='surface inspection target, never a robot destination'))
    assert sum(t['center'][2]<-.1 for t in targets)==4
    assert sum(t['center'][2]>.1 for t in targets)==4
    assert min(t['center'][0] for t in targets)<-15 and max(t['center'][0] for t in targets)>18
    return targets

def prepare_mission(world):
    targets=make_whole_targets(world);gp,ap=AStar(world,'ground'),AStar(world,'air')
    g=HOME.copy();a=HOME+[0,8.5,0];stages=[]
    for i,t in enumerate(targets):
        if t['owner']=='ground':
            gv,_,gpath=gp.inspection_station(g,[t])
            side=-1 if t['center'][2]<0 else 1
            av=gv+[0,8.5,side*3.5] if i else gv+[0,8.5,0]
            apath=ap.search(a,av)
        else:
            gv=np.array(GROUND_TRANSIT[i]);gpath=gp.search(g,gv)
            av,_,apath=ap.inspection_station(a,[t])
        if gpath is None or apath is None:raise RuntimeError(f'No safe approach to {t["id"]}')
        stages.append(dict(target_index=i,ground_station=gv.tolist(),air_station=av.tolist(),
            ground_path=gpath.tolist(),air_path=apath.tolist(),owner=t['owner']))
        g,a=gv,av
    gr=gp.search(g,HOME);ar=ap.search(a,HOME+[0,8.5,0])
    if gr is None or ar is None:raise RuntimeError('No safe loop closure')
    stages.append(dict(target_index=None,ground_station=HOME.tolist(),air_station=(HOME+[0,8.5,0]).tolist(),
        ground_path=gr.tolist(),air_path=ar.tolist(),owner=None))
    return dict(version=TASK_VERSION,axes={'x':'nose','y':'up','z':'right'},targets=targets,stages=stages,
        clearance_m=2.,mission='one episode visits both sides, nose and tail, then returns to start',
        scope='nine representative surface targets around whole aircraft; not 100 percent surface coverage',
        planner='existing A*; target owner and stage order explicit rules; all coordination on UGV',
        calls=gp.calls+ap.calls)

if __name__=='__main__':
    result=prepare_mission(CollisionWorld())
    (ROOT/'assets/whole_aircraft_tasks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['calls','stages']},ensure_ascii=False),flush=True)
