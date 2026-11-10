"""Necessary reachability bounds of the old goal-plus-residual air decoder."""
import json
import numpy as np
from dataset import ROOT

folder=ROOT/'data_whole_v4';manifest=json.loads((folder/'manifest.json').read_text())
count=0;violations=0;stages={};examples=[]
for row in manifest['splits']['train']:
    with np.load(folder/row['file']) as d:
        state=d['state'];position=state[:-1,1,:3];prior_velocity=state[:-1,1,3:6];target_velocity=state[1:,1,3:6]
        delta=d['goals'][:-1,1]-position
        nominal=delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True)/.8,1)
        # The old norm cap only scales desired velocities toward zero. Its
        # acceleration step lies on the segment from old to desired velocity.
        lower=np.minimum(prior_velocity,nominal-.8);upper=np.maximum(prior_velocity,nominal+.8)
        bad=np.any((target_velocity<lower-1e-5)|(target_velocity>upper+1e-5),axis=-1)
        same=np.all(np.abs(d['goals'][1:]-d['goals'][:-1])<1e-4,axis=(1,2))
        bad&=same;count+=int(same.sum());violations+=int(bad.sum())
        stage=np.rint(state[:-1,0,13]*9).astype(int)
        for s in np.unique(stage):
            totals=stages.setdefault(int(s),dict(transitions=0,old_decoder_impossible=0))
            totals['transitions']+=int(((stage==s)&same).sum());totals['old_decoder_impossible']+=int(((stage==s)&bad).sum())
        if bad.any() and len(examples)<6:
            i=int(np.flatnonzero(bad)[0]);examples.append(dict(seed=row['seed'],index=i,stage=int(stage[i]),
                old_velocity=prior_velocity[i].tolist(),teacher_next_velocity=target_velocity[i].tolist(),
                component_lower=lower[i].tolist(),component_upper=upper[i].tolist(),goal_prior=nominal[i].tolist()))
result=dict(scope='TRAIN demonstrated transitions only; necessary componentwise bound, not a task score',
    transitions=count,provably_unrepresentable_old_decoder_transitions=violations,stage_counts=stages,examples=examples)
(ROOT/'air_authority_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
