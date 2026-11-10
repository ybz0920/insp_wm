"""Export weights and standalone model code; no optimizer or teacher route shipped as policy input."""
import argparse,json,hashlib,shutil,sys
from pathlib import Path
import torch
from scene_runtime import ROOT
from model_whole import WholePlanner
from model import REMOTE_LEGACY

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='whole_mainline_v1');a=p.parse_args()
    source=ROOT/'training'/a.run;ck=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
    out=ROOT/'exports'/a.run;out.mkdir(parents=True,exist_ok=True)
    deployed={k:ck[k] for k in ['model','config','task_version','safety_contract','step']}
    deployed['config']=dict(ck['config'],feedback_version=ck['config'].get('feedback_version',1))
    torch.save(deployed,out/'planner.pt')
    # Export the exact source frozen when this training run began, not mutable
    # working files that may already contain the next iteration's decoder.
    code_hashes={}
    for name in ['model.py','model_whole.py']:
        frozen=source/'source'/name;assert frozen.is_file(),frozen
        shutil.copy2(frozen,out/name);code_hashes[name]=hashlib.sha256(frozen.read_bytes()).hexdigest()
    shutil.copy2(source/'protocol.json',out/'training_protocol.json')
    (out/'load_planner.py').write_text('''from pathlib import Path
import torch
from model_whole import WholePlanner

def load(device='cpu'):
    checkpoint=torch.load(Path(__file__).with_name('planner.pt'),map_location='cpu',weights_only=True)
    model=WholePlanner(**checkpoint['config']).to(device).eval()
    model.load_state_dict(checkpoint['model'],strict=True)
    return model

if __name__=='__main__':
    model=load()
    print('Strict load OK:',sum(p.numel() for p in model.parameters()),'parameters')
''')
    (out/'legacy').mkdir(exist_ok=True)
    shutil.copy2(REMOTE_LEGACY/'task_consequence_surrogate_s609_v1.py',out/'legacy/task_consequence_surrogate_s609_v1.py')
    tasks=json.loads((ROOT/'assets/inspection_tasks.json').read_text())
    tasks['stages']=[{k:s[k] for k in ['target_index','owner','ground_station','air_station']} for s in tasks['stages']]
    (out/'task_contract.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2))
    receipt=dict(status='exported',checkpoint_step=ck['step'],task_version=ck['task_version'],
        source_checkpoint_sha256=hashlib.sha256((source/'best.pt').read_bytes()).hexdigest(),source_code_sha256=code_hashes,
        goal_motion_prior=deployed['config']['feedback_version']>=3,
        air_geometric_projection=deployed['config']['feedback_version']>=6,
        ground_geometric_projection=deployed['config']['feedback_version']>=7,
        external_execution_safety_gate_required=True,
        weight_sha256=hashlib.sha256((out/'planner.pt').read_bytes()).hexdigest(),parameters=sum(v.numel() for v in ck['model'].values()),
        output='trajectory [batch,24,2,3] in metres, Y-up; each .2 seconds',
        compute='all model inference and planning on UGV; UAV sends depth+capture pose/time and executes commands',
        input_keys=['depth','image_pose','packet','state','task','goals','active','boxes'],
        not_included=['no trajectory library','no optimizer','no expert route input','no physical flight stack integration'])
    (out/'export.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
if __name__=='__main__':main()
