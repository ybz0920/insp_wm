import json,torch
from dataset import PairedDataset,freeze_manifest
from model import InspectionPlanner,loss_fn
from torch.utils.data import DataLoader
freeze_manifest();d=PairedDataset();x,y=next(iter(DataLoader(d,batch_size=4)))
m=InspectionPlanner().cuda();warm=m.initialize_sos();x={k:v.cuda() for k,v in x.items()};y={k:v.cuda() for k,v in y.items()}
with torch.autocast('cuda',dtype=torch.bfloat16):
    p=m(x,teacher_trajectory=y['trajectory'],teacher_look=y['look']);loss,metrics=loss_fn(p,y,x)
loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
m.eval()
with torch.no_grad():
    out=m(x);assert out['trajectory'].shape==(4,24,2,3)
    # Unseen teacher futures may change consequence outputs but cannot change the direct planner.
    other=m(x,teacher_trajectory=y['trajectory']+4,teacher_look=y['look'])
    assert torch.equal(out['trajectory'],other['trajectory'])
result=dict(status='passed',parameters=sum(p.numel() for p in m.parameters()),loss=float(loss),
    direct_trajectory_shape=list(out['trajectory'].shape),planner_independent_of_teacher_future=True,finite_gradients=True,warm_start=warm)
from pathlib import Path
(Path(__file__).parent/'model_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
