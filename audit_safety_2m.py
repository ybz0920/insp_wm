"""Independent executed-trajectory clearance bound and target/viewpoint diagram."""
import json, shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from scipy.spatial import ConvexHull
from scene_runtime import ROOT, CollisionWorld
from rule_planner import AStar

out=ROOT/'runs/rule_safe_2m_v2';world=CollisionWorld()
trace=json.loads((out/'trace.json').read_text());plans=json.loads((out/'plans.json').read_text())
targets=json.loads((out/'targets.json').read_text())
positions=[np.array([r[k] for r in trace]) for k in ['ground','air']]
bounds=[]
for j,pos in enumerate(positions):
    levels=np.arange(.05,1.4,.1) if j==0 else np.array([0.])
    p=pos[:,None]+np.array([0,1,0])[None,None]*levels[None,:,None]
    ds=[]
    for chunk in np.array_split(p.reshape(-1,3),30):ds.extend(world.distance(chunk,ground=True))
    ds=np.asarray(ds).reshape(len(pos),-1);gap=np.linalg.norm(np.diff(pos,axis=0),axis=1)[:,None]
    lower=np.minimum(np.minimum(ds[:-1],ds[1:]),(ds[:-1]+ds[1:]-gap)/2)
    radius=np.sqrt(.55**2+.05**2) if j==0 else .35
    bounds.append(float(lower.min()-radius))
    assert bounds[-1]>=2.,(j,bounds[-1])
report=dict(status='passed',required_body_surface_clearance_m=2.,
    continuous_ground_body_clearance_lower_m=bounds[0],continuous_air_body_clearance_lower_m=bounds[1],
    method='1-Lipschitz distance bound over each executed straight segment; sphere cover of ground cylinder; aircraft plus service cart, apron excluded',
    constraints='surface target is NOT a navigation endpoint; all observation stations and paths outside inflated obstacles',
    source='actual rule_safe_2m_v2 executed trace, not a neural rollout',targets_completed=9,
    remaining_scope='single-side local task; not whole-aircraft inspection or physical-robot certification')
(out/'clearance_audit.json').write_text(json.dumps(report,indent=2))
src=out/'source';src.mkdir(exist_ok=True)
for p in ROOT.glob('*.py'):shutil.copy2(p,src/p.name)

im=Image.new('RGB',(1450,1100),'#101c2b');draw=ImageDraw.Draw(im)
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(fontpath,20);small=ImageFont.truetype(fontpath,16);big=ImageFont.truetype(fontpath,26)
def xy(p):return (int(500+p[2]*21),int(555+p[0]*21))
mask=Image.new('L',im.size,0);md=ImageDraw.Draw(mask)
for box in AStar(world,'ground').boxes:
    a=xy(box[0]);b=xy(box[1]);md.rectangle((min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1])),fill=255)
im.paste('#392c27',mask=mask);edge=mask.filter(ImageFilter.FIND_EDGES);im.paste('#d39a4e',mask=edge);draw=ImageDraw.Draw(im)
for name,m in world.parts.items():
    if name=='apron':continue
    pts=np.unique(m.vertices[:,[0,2]],axis=0)
    if len(pts)>2:
        hull=ConvexHull(pts);draw.polygon([xy([p[0],0,p[1]]) for p in pts[hull.vertices]],fill='#718296',outline='#b4c0cb')
colors=['#ffae48','#2fd6ec']
for j,pos in enumerate(positions):
    draw.line([xy(p) for p in pos],fill=colors[j],width=4)
    x,y=xy(pos[0]);draw.rectangle((x-5,y-5,x+5,y+5),fill=colors[j])
for i,t in enumerate(targets):
    x,y=xy(t['center']);draw.ellipse((x-5,y-5,x+5,y+5),fill='#fc7cab')
    draw.text((x+8,y-9),str(i+1),font=small,fill='white')
stations=[]
for platform,group in [('ground','nacelle'),('ground','fuselage'),('air','upper_wing')]:
    subset=[p for p in plans if p['platform']==platform]
    plan=subset[1 if group=='fuselage' else 0];goal=plan['goal'];center=np.mean([t['center'] for t in targets if t['group']==group],axis=0)
    x,y=xy(goal);color=colors[platform=='air'];draw.line([xy(goal),xy(center)],fill='#dbe1e8',width=2)
    draw.ellipse((x-10,y-10,x+10,y+10),outline=color,width=3)
    label={'nacelle':'G1','fuselage':'G2','upper_wing':'A1'}[group]
    draw.text((x-32,y-26),label,font=font,fill=color)
    stations.append(dict(label=label,platform=platform,group=group,body_position=goal,target_center=center.tolist()))
(out/'observation_stations.json').write_text(json.dumps(stations,indent=2))
draw.text((30,20),'Surface targets are NOT vehicle goals | 2 m body clearance',font=big,fill='white')
draw.text((30,60),'Actual executed paths; nose down. Original nine LOCAL targets retained for this safety check.',font=font,fill='#c8d6e5')
draw.text((450,125),'TAIL / -X',font=font,fill='white');draw.text((450,1000),'NOSE / +X',font=font,fill='white')
notes=[('Pink 1-9: surface targets','#fc7cab'),('Hollow G1/G2: ground view stations',colors[0]),('Hollow A1: aerial view station',colors[1]),('White lines: viewing direction','#dbe1e8'),('Solid lines: executed robot paths','#dbe1e8'),('', 'white'),('Amber region: UGV centre excluded','#d39a4e'),('Aircraft geometry + robot body + 2 m','#d39a4e'),('Air safety uses 3D checks at altitude.','#dbe1e8'),('', 'white'),('Verified continuous clearance bounds:','white'),(f'UGV >= {bounds[0]:.3f} m',colors[0]),(f'UAV >= {bounds[1]:.3f} m',colors[1]),('', 'white'),('9/9 local targets; 53.6 simulated s','white'),('Not whole-aircraft task coverage.','#fc7cab')]
for i,(line,color) in enumerate(notes):draw.text((955,235+i*32),line,font=small,fill=color)
im.save(out/'safety_and_viewpoints.png');print(json.dumps(report))
