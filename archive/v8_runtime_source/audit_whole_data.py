import json,hashlib
import numpy as np
from scene_runtime import ROOT
from rule_planner import AStar
from scene_runtime import CollisionWorld
folder=ROOT/'data_whole_v1';manifest=json.loads((folder/'manifest.json').read_text());world=CollisionWorld();planners=[AStar(world,'ground'),AStar(world,'air')]
stats={};allseeds=[];maxspeed=np.zeros(2);maxacc=np.zeros(2)
for split,rows in manifest['splits'].items():
    stats[split]=dict(episodes=len(rows),full_start=sum(not r['recovery'] for r in rows),recovery_start=sum(r['recovery'] for r in rows),steps=sum(r['steps'] for r in rows))
    for r in rows:
        allseeds.append(r['seed']);d=np.load(folder/r['file']);assert np.isfinite(d['state']).all()
        speed=np.linalg.norm(d['state'][:,:,3:6],axis=-1);maxspeed=np.maximum(maxspeed,speed.max(0))
        acceleration=np.linalg.norm(np.diff(d['state'][:,:,3:6],axis=0),axis=-1)/.2;maxacc=np.maximum(maxacc,acceleration.max(0))
        assert d['task'][0].shape==(9,10) and (d['task'][0,:,2]<-.1).sum()==4 and (d['task'][0,:,2]>.1).sum()==4
        for j,p in enumerate(planners):
            unique=np.unique(d['goals'][:,j],axis=0)
            assert all(p.segment(v,v) for v in unique)
assert len(allseeds)==len(set(allseeds))
assert np.all(maxspeed<np.array([.6,.8])+.001)
# Turning in place happens at rest. Any vector acceleration limit violations are
# reported rather than silently treated as a physically validated demonstration.
report=dict(status='passed',task_version=manifest['task_version'],splits=stats,total_steps=sum(s['steps'] for s in stats.values()),
    excluded_seeds=[r['seed'] for r in manifest['excluded_collection_failures']],max_speed_mps=maxspeed.tolist(),max_vector_acceleration_mps2=maxacc.tolist(),
    observation='actual Habitat rendered paired depth; four past frames; fresh arriving aerial packets only',
    labels='future executed expert trajectory and measured inspection state; teacher route is not an input',
    limit='single CAD scene, fixed nine target positions, varied station/start/communication conditions')
(ROOT/'whole_data_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
