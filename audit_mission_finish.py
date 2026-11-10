"""Independent task/return audit on saved executed traces, unchanged task gates."""
import argparse,json
import numpy as np
from scene_runtime import ROOT
from whole_aircraft_tasks import HOME

p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
out=ROOT/'evaluation'/a.name;report=json.loads((out/'report.json').read_text())
trace=json.loads((out/'trace.json').read_text());safety=json.loads((out/'safety_audit.json').read_text())
kinematics=json.loads((out/'kinematic_audit.json').read_text())
ground=np.array([r['ground'] for r in trace]);air=np.array([r['air'] for r in trace])
done=np.array([r['done'] for r in trace]);stages={r['stage'] for r in trace}
angle=np.unwrap(np.arctan2(ground[:,2],ground[:,0]));winding=float((angle[-1]-angle[0])/(2*np.pi))
return_errors=[float(np.linalg.norm(ground[-1]-HOME)),float(np.linalg.norm(air[-1]-(HOME+[0,8.5,0])))]
speeds=[float(np.linalg.norm(trace[-1][k+'_velocity'])) for k in ['ground','air']]
checks=dict(all_nine_in_same_episode=bool(done[-1].all()),all_stages_visited=stages==set(range(10)),
    completion_monotone=bool(np.all(np.diff(done.astype(int),axis=0)>=0)),
    whole_ground_loop=abs(winding)>.99,return_within_original_035m_gate=max(return_errors)<.35,
    stopped_within_original_008mps_gate=max(speeds)<.08,
    continuous_safety_passed=safety['status']=='passed',no_AStar=report['AStar_search_calls']==report['AStar_fallback_steps']==0,
    kinematic_limits_passed=kinematics['status']=='passed',
    evaluator_completed=report['status']=='complete')
result=dict(status='passed' if all(checks.values()) else 'incomplete',checks=checks,ground_winding_turns=winding,
    return_errors_m=return_errors,final_speeds_mps=speeds,
    path_lengths_m=[float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()) for q in [ground,air]],
    scope='fixed engineering development case; nine representative targets, not full surface coverage or generalization')
(out/'mission_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
