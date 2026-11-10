"""Audit actual exported Habitat geometry and target definitions, without editing them."""
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
out=root/'target_layout_audit';out.mkdir(exist_ok=True)
raw=np.load(root/'assets/collision_parts.npz')
parts={k:trimesh.Trimesh(vertices=v.reshape(-1,3),faces=np.arange(v.size//3).reshape(-1,3),process=True) for k,v in raw.items()}
targets=json.loads((root/'assets/inspection_tasks.json').read_text())['targets']
rows=[]
for i,t in enumerate(targets):
    m=parts[t['component']];p=np.array(t['center']);q,d,face=trimesh.proximity.closest_point(m,p[None])
    rows.append(dict(index=i+1,id=t['id'],component=t['component'],xyz_m=t['center'],
        distance_to_named_mesh_m=float(d[0]),normal_dot_mesh=float(np.array(t['normal'])@m.face_normals[face[0]]),
        aircraft_side='left' if p[2]<0 else 'right',normal=t['normal']))
manifest=json.loads((root/'data_v1/manifest.json').read_text())
episodes=[]
for split,entries in manifest['splits'].items():
    for entry in entries:
        data=np.load(root/'data_v1'/entry['file']);xyz=data['task'][0,:,:3];norm=data['task'][0,:,3:6]
        distances=[]
        for i,p in enumerate(xyz):
            side='left' if p[2]<0 else 'right';part=[side+'_nacelle','fuselage',side+'_wing'][i//3]
            distances.append(float(trimesh.proximity.closest_point(parts[part],p[None])[1][0]))
        episodes.append(dict(seed=entry['seed'],split=split,negative_z=int((xyz[:,2]<0).sum()),positive_z=int((xyz[:,2]>0).sum()),
            max_surface_distance_m=max(distances),min_upper_wing_normal_y=float(norm[6:,1].min())))
result=dict(axes={'x':'nose','y':'up','z':'right wing'},fixture_targets=rows,
    original_episodes=len(episodes),all_episodes_single_side=all(e['negative_z']==9 or e['positive_z']==9 for e in episodes),
    negative_z_episodes=sum(e['negative_z']==9 for e in episodes),positive_z_episodes=sum(e['positive_z']==9 for e in episodes),
    max_dataset_surface_distance_m=max(e['max_surface_distance_m'] for e in episodes),
    min_dataset_upper_wing_normal_y=min(e['min_upper_wing_normal_y'] for e in episodes),
    episodes=episodes,conclusion='Nine surface patches in three local clusters, NOT nine around-aircraft observation stations or full-aircraft coverage')
(out/'audit.json').write_text(json.dumps(result,indent=2))
im=Image.new('RGB',(1300,1080),'#101c2b');draw=ImageDraw.Draw(im)
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(fontpath,20);small=ImageFont.truetype(fontpath,16);large=ImageFont.truetype(fontpath,27)
def point(p):return (int(470+p[2]*21),int(550+p[0]*21))
for name,m in parts.items():
    if name in ['apron','service_cart']:continue
    pts=np.unique(m.vertices[:,[0,2]],axis=0)
    if len(pts)>2:
        hull=ConvexHull(pts);draw.polygon([point([p[0],0,p[1]]) for p in pts[hull.vertices]],fill='#708298',outline='#abb9c8')
draw.line([point([-21,0,0]),point([21,0,0])],fill='#d4dce7',width=1)
for i,t in enumerate(targets):
    x,y=point(t['center']);color=['#ffaf55','#f677a9','#37d8ee'][i//3]
    draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline='white',width=1)
    draw.text((x+10,y-10),str(i+1),fill='white',font=small)
draw.text((35,20),'Actual Habitat target layout: 9 patches, 3 LEFT-side clusters',font=large,fill='white')
draw.text((35,62),'Top view oriented like the reference: nose down, tail up. Units: metres.',font=font,fill='#ccd9e7')
draw.text((420,985),'NOSE / +X',font=font,fill='white');draw.text((420,110),'TAIL / -X',font=font,fill='white')
draw.text((75,150),'LEFT / -Z',font=font,fill='white');draw.text((710,150),'RIGHT / +Z',font=font,fill='white')
labels=[('1-3: left nacelle', '#ffaf55'),('4-6: left fuselage', '#f677a9'),('7-9: left upper wing', '#37d8ee')]
for i,(label,color) in enumerate(labels):draw.text((890,265+i*40),label,font=font,fill=color)
notes=['Not covered by this fixture:', 'right nacelle / right wing', 'nose / rear fuselage / tail', 'wingtips / landing gear', '', 'Training mirrors left/right,', 'but each episode stays', 'on ONE side.', '', '9/9 = these 9 patches.', 'It does NOT mean', 'whole-aircraft inspection.']
for i,line in enumerate(notes):draw.text((890,430+i*30),line,font=small,fill='#d5dfea')
im.save(out/'target_layout.png')
print(json.dumps({k:v for k,v in result.items() if k not in ['fixture_targets','episodes']}))
