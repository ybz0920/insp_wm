"""Promote only a verified whole-perimeter mission; preserve legacy assets."""
import json,hashlib,shutil
from scene_runtime import ROOT
run=ROOT/'runs/whole_aircraft_v1'
report=json.loads((run/'report.json').read_text())
assert report['status']=='passed' and report['targets_completed']==9
mission=json.loads((run/'mission.json').read_text())
active=ROOT/'assets/inspection_tasks.json';backup=ROOT/'assets/inspection_tasks_local_legacy.json'
if not backup.exists():shutil.copy2(active,backup)
new=dict(task_version=mission['version'],targets=mission['targets'],stages=mission['stages'],
    use='active whole-perimeter nine-site task; surface targets distinct from observation stations',
    clearance_m=2.,validation_run='runs/whole_aircraft_v1')
active.write_text(json.dumps(new,ensure_ascii=False,indent=2))
receipt=dict(active_task_version=mission['version'],active_task_file='assets/inspection_tasks.json',
    entrypoint='run_rule_demo.py',legacy_option='--local-fixture',
    target_file_sha256=hashlib.sha256(active.read_bytes()).hexdigest(),
    validated_run='runs/whole_aircraft_v1',old_network_compatibility='old single-side weights/data are historical, not validated on this task')
(ROOT/'active_task.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
