import json,hashlib
from pathlib import Path
import numpy as np
from scene_runtime import ROOT,CollisionWorld
from safety import GROUND_MARGIN,AIR_MARGIN

def main():
    manifest=json.loads((ROOT/'data_v1/manifest.json').read_text());world=CollisionWorld()
    trace=json.loads((ROOT/'runs/rule_safe_v1/trace.json').read_text())
    gp=np.array([r['ground'] for r in trace]);ap=np.array([r['air'] for r in trace])
    heights=np.arange(.05,1.4,.1);points=gp[:,None]+np.array([0,1,0])[None,None]*heights[None,:,None]
    distances=[]
    for chunk in np.array_split(points.reshape(-1,3),30):distances.extend(world.distance(chunk,ground=True))
    ground_lower=float(np.min(distances)-np.sqrt(.55**2+.05**2));air_lower=float(world.distance(ap).min()-.35)
    assert ground_lower>=GROUND_MARGIN-.02 and air_lower>=AIR_MARGIN-.02
    ids=[r['seed'] for split in manifest['splits'].values() for r in split];assert len(ids)==len(set(ids))==128
    stats={}
    for name,entries in manifest['splits'].items():
        stats[name]=dict(episodes=len(entries),completed=sum(r['success'] for r in entries),
            paired_observation_steps=sum(r['steps'] for r in entries),left=sum(r['side']==1 for r in entries),right=sum(r['side']==-1 for r in entries))
    allrows=[r for v in manifest['splits'].values() for r in v]
    result=dict(status='passed',safe_rule_ground_body_clearance_lower_m=ground_lower,safe_rule_air_body_clearance_lower_m=air_lower,
        ground_required_margin_m=GROUND_MARGIN,air_required_margin_m=AIR_MARGIN,split_stats=stats,
        total_recorded_steps=sum(r['steps'] for r in allrows),all_episodes_completed=all(r['success'] for r in allrows),
        compressed_air_payload_kbps=dict(median=float(np.median([r['air_kbps'] for r in allrows])),max=float(max(r['air_kbps'] for r in allrows))),
        bandwidth_scope='32x64 uint16 depth plus 64 bytes pose/time metadata at 5Hz; excludes RGB and transport overhead',
        safety_scope='sampled executed poses + conservative continuous route checks; no physical-flight validation')
    (ROOT/'mainline_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
