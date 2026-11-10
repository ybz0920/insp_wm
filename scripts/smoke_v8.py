"""Validate packaged training inputs, warm initialization and one backward pass; no updates."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from dataset_whole import WholeDataset
from model_whole import WholePlanner,loss_fn
from train import move
torch.set_num_threads(2)
model=WholePlanner(feedback_version=7).cuda()
warm=model.initialize_sos()
v7=torch.load(ROOT/'checkpoints/bootstrap/v7_init.pt',map_location='cpu',weights_only=True)['model']
model.load_state_dict(v7,strict=True)
data=WholeDataset('data_whole_v4',hold_task_boundary=True)
x,y=next(iter(DataLoader(data,batch_size=2)));x,y=move(x,'cuda'),move(y,'cuda')
with torch.autocast('cuda',dtype=torch.bfloat16):
    output=model(x,teacher_trajectory=y['trajectory'],teacher_look=y['look'])
    loss,metrics=loss_fn(output,y,x)
assert output['trajectory'].shape==(2,24,2,3) and torch.isfinite(loss)
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
print(json.dumps({'status':'passed','windows':len(data),'loss':float(loss.detach()),
                  'trajectory_shape':list(output['trajectory'].shape),
                  'scope':'V7 warm initialization and one BF16 backward on packaged data; no optimizer update'}))
