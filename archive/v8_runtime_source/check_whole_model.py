import argparse,json,torch
from dataset_whole import WholeDataset,ROOT
from model_whole import WholePlanner,loss_fn
from torch.utils.data import DataLoader
parser=argparse.ArgumentParser();parser.add_argument('--feedback-version',type=int,default=3);args=parser.parse_args()
torch.set_num_threads(2)
x,y=next(iter(DataLoader(WholeDataset(),batch_size=4)));x={k:v.cuda() for k,v in x.items()};y={k:v.cuda() for k,v in y.items()}
m=WholePlanner(feedback_version=args.feedback_version).cuda().train();warm=m.initialize_sos()
with torch.autocast('cuda',dtype=torch.bfloat16):
    p=m(x,teacher_trajectory=y['trajectory'],teacher_look=y['look']);loss,_=loss_fn(p,y,x)
loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
m.zero_grad(set_to_none=True)
zero_goals=x['state'][:,:,:3].clone()
context=torch.zeros(4,256,device='cuda',requires_grad=True)
near=m.decode_goal(context,x['state'],zero_goals,x['boxes'])
near['trajectory'].square().mean().backward()
assert torch.isfinite(context.grad).all() and all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
m.eval()
with torch.no_grad():
    p=m(x,teacher_trajectory=y['trajectory'],teacher_look=y['look'])
    q=m(x,teacher_trajectory=y['trajectory']+10,teacher_look=-y['look'])
assert torch.equal(p['trajectory'],q['trajectory'])
result=dict(status='passed',parameters=sum(v.numel() for v in m.parameters()),output=list(p['trajectory'].shape),
    finite_bf16_backward=True,finite_zero_goal_backward=True,feedback_version=args.feedback_version,teacher_future_cannot_change_direct_plan=True,goal_input='terminal observation poses only; not a route')
(ROOT/f'whole_model_check_feedback{args.feedback_version}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
