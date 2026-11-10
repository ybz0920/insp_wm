"""Check that rendered robot meshes fit their declared collision envelopes."""
import json,hashlib
import numpy as np
import trimesh
from scene_runtime import ROOT
from demo_robots import assets

rows={};hashes={}
for name,path in zip(['ground','air'],assets()):
    hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    scene=trimesh.load(path,force='scene');mesh=scene.dump(concatenate=True);v=np.asarray(mesh.vertices)
    if name=='ground':
        radius=float(np.linalg.norm(v[:,[0,2]],axis=-1).max());height=float(v[:,1].max());bottom=float(v[:,1].min())
        fits=radius<=.55+1e-6 and height<=1.4+1e-6 and bottom>=-1e-6
        rows[name]=dict(radius_m=radius,height_m=height,bottom_m=bottom,fits_declared_envelope=bool(fits))
    else:
        radius=float(np.linalg.norm(v,axis=-1).max());rows[name]=dict(radius_m=radius,fits_declared_envelope=bool(radius<=.35+1e-6))
result=dict(status='passed' if all(r['fits_declared_envelope'] for r in rows.values()) else 'failed',robots=rows,asset_sha256=hashes)
(ROOT/'robot_asset_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
