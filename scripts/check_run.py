"""Fail the shell workflow if any recorded task/safety/kinematic audit failed."""
from pathlib import Path
import json,sys
root=Path(__file__).resolve().parents[1]
folder=root/'evaluation'/sys.argv[1]
report=json.loads((folder/'report.json').read_text())
assert report['status']=='complete' and report['targets_completed']==9,report
assert report['AStar_search_calls']==report['AStar_fallback_steps']==0
for name in ['safety_audit','kinematic_audit','mission_audit']:
    audit=json.loads((folder/(name+'.json')).read_text())
    assert audit['status']=='passed',(name,audit)
print('PASS: 9/9, return, safety, kinematics, no A* inference')
