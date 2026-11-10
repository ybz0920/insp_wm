"""Portable integrity checks; only Python standard library required."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
for p in ROOT.rglob('*.py'):
    if not any(x in p.parts for x in ['.git','.venv','env']):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
model=ROOT/'checkpoints/v8';export=read(model/'export.json')
assert digest(model/'planner.pt')==export['weight_sha256']
for name,sha in export['source_code_sha256'].items():assert digest(model/name)==sha,name
for name,sha in read(ROOT/'assets/manifest.json').items():assert digest(ROOT/'assets'/name)==sha,name
for name,row in read(ROOT/'checkpoints/bootstrap/provenance.json').items():assert digest(ROOT/'checkpoints/bootstrap'/name)==row['sha256'],name
for folder in ['v8','v8_repeat']:
    result=ROOT/'evidence'/folder;r=read(result/'report.json')
    assert r['status']=='complete' and r['targets_completed']==9 and r['safety_rejections']==[0,0]
    for name in ['safety_audit','kinematic_audit','mission_audit']:assert read(result/(name+'.json'))['status']=='passed'
v=read(ROOT/'evidence/v8/video_check.json');assert digest(ROOT/'evidence/v8/demo.mp4')==v['sha256']
a=read(ROOT/'evidence/v8/trace.json');b=read(ROOT/'evidence/v8_repeat/trace.json');assert a==b
data=read(ROOT/'data_archives/dataset_manifest.json')
for item in data['parts']:assert digest(ROOT/'data_archives'/item['name'])==item['sha256'],item['name']
print('PASS: Python syntax, model/bootstrap/scene/data hashes, historical audits, identical repeat traces, video checksum')
