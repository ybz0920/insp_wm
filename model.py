"""SOS-initialized dual-observation model with a DIRECT joint trajectory decoder.

No candidate index, route library or teacher route is an inference input.
All neural inference is intended for the UGV. The UAV needs no torch model.
"""
import importlib.util,hashlib,os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

HORIZON=24
DT=.2
REMOTE_LEGACY=Path(os.environ.get('INSP_LEGACY_DIR',str(Path(__file__).resolve().parent/'legacy')))
LEGACY=Path(__file__).resolve().parent/'legacy'
if not (LEGACY/'task_consequence_surrogate_s609_v1.py').exists():LEGACY=REMOTE_LEGACY
CHECKPOINT=Path(os.environ.get('INSP_SOS_CHECKPOINT',str(Path(__file__).resolve().parent/'checkpoints/bootstrap/sos_init.pt')))

class InspectionPlanner(nn.Module):
    def __init__(self,width=256,horizon=HORIZON):
        super().__init__();self.horizon=horizon;self.width=width
        spec=importlib.util.spec_from_file_location('original_sos',LEGACY/'task_consequence_surrogate_s609_v1.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        original=module.TaskConsequenceSurrogate(structured=False)
        self.spatial=original.spatial;self.measure=original.measure;self.history=original.history
        self.depth_adapter=nn.Conv2d(4,4,1)
        with torch.no_grad():self.depth_adapter.weight.copy_(torch.eye(4)[:,:,None,None]);self.depth_adapter.bias.zero_()
        self.obs_project=nn.Linear(48,width);self.state_project=nn.Sequential(nn.Linear(32,width),nn.GELU(),nn.Linear(width,width))
        self.target_project=nn.Sequential(nn.Linear(10,width),nn.GELU(),nn.Linear(width,width))
        self.box_project=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width))
        self.type_embed=nn.Embedding(4,width);self.platform_embed=nn.Embedding(2,width)
        self.fusion=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,8,width*4,dropout=.05,activation='gelu',batch_first=True,norm_first=True),4)
        self.norm=nn.LayerNorm(width)
        self.plan_cell=nn.GRUCell(width+4+11,width)
        self.plan_head=nn.Linear(width,11)
        self.consequence_initial=nn.Linear(width,128);self.consequence=nn.GRU(16,128,batch_first=True)
        self.task_head=nn.Sequential(nn.Linear(128+width,128),nn.GELU(),nn.Linear(128,3))
        self.stability_head=nn.Linear(128,2);self.los_head=nn.Linear(128,1)
        # Neutral initial motion; learning must create motion rather than a default nonzero speed.
        nn.init.zeros_(self.plan_head.weight);nn.init.zeros_(self.plan_head.bias)

    def initialize_sos(self):
        checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['model']
        copied=[]
        for name in ['spatial','measure','history']:
            part={k[len(name)+1:]:v for k,v in checkpoint.items() if k.startswith(name+'.')}
            getattr(self,name).load_state_dict(part,strict=True);copied.extend(name+'.'+k for k in part)
        return dict(source=str(CHECKPOINT),sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
            copied_parameters=copied,note='CNN/measurement/GRU warm start; raw-depth channel semantics differ from original residual/flag maps; all are fine-tuned')

    def encode(self,x):
        # [B,T,2,H,W], uint16 mm from actual packet capture, not future images.
        depth=x['depth'].float()/1000;valid=depth>0;d=torch.clamp(depth/30,0,1)
        dx=F.pad(d[...,1:]-d[...,:-1],(0,1));dy=F.pad(d[...,1:,:]-d[...,:-1,:],(0,0,0,1))
        maps=torch.stack([d,valid.float(),dx,dy],3);b,t,p=depth.shape[:3]
        image=self.spatial(self.depth_adapter(maps.reshape(b*t*p,4,32,64))).reshape(b,t,p,32)
        pose=x['image_pose'].float().clone();pose[...,:3]/=20
        packet=x['packet'].float() # valid, age in seconds, matching each captured image
        tokens=self.measure(torch.cat([image,pose,packet[...,:1],packet[...,1:2]/5],-1))*packet[...,:1]
        _,hidden=self.history(tokens.permute(0,2,1,3).reshape(b*p,t,48));obs=self.obs_project(hidden[-1].reshape(b,p,48))
        obs=obs+self.type_embed.weight[0]+self.platform_embed.weight[None]
        state=x['state'].float().clone();state[...,:3]/=20;state[...,11]/=5
        global_token=self.state_project(state.flatten(1))[:,None]+self.type_embed.weight[1]
        task=x['task'].float().clone();task[...,:3]/=20;task[...,7:9]=task[...,7:9].clamp(max=1)
        target=self.target_project(task)+self.type_embed.weight[2]
        boxes=self.box_project(x['boxes'].float()/20)+self.type_embed.weight[3]
        fused=self.norm(self.fusion(torch.cat([global_token,obs,target,boxes],1)))
        return fused[:,0],fused[:,3:12]

    def decode(self,context,state):
        b=len(context);h=context;last=torch.zeros(b,11,device=context.device,dtype=context.dtype)
        pos=state[...,:3].float();gv=state[:,0,3:6].norm(dim=-1);av=state[:,1,3:6].float()
        yaw=torch.atan2(state[:,0,7],state[:,0,6]);positions=[];velocities=[];looks=[];controls=[];yaws=[]
        for i in range(self.horizon):
            t=torch.full((b,1),(i+1)/self.horizon,device=context.device,dtype=context.dtype)
            temporal=torch.cat([t,t*t,torch.sin(t*torch.pi),torch.cos(t*torch.pi)],-1)
            h=self.plan_cell(torch.cat([context,temporal,last],-1),h);raw=self.plan_head(h).float()
            # Softsign permits exact zero speed while preserving gradient at initialization.
            desired_g=.6*torch.clamp(raw[:,0],min=0,max=1)
            gv=gv+(desired_g-gv).clamp(-.5*DT,.5*DT);omega=torch.tanh(raw[:,1])*torch.pi/2;yaw=yaw+omega*DT
            desired_a=.8*torch.tanh(raw[:,2:5]);desired_a=desired_a/torch.maximum(desired_a.norm(dim=-1,keepdim=True)/.8,torch.ones_like(desired_a[:,:1]))
            da=desired_a-av;av=av+da/torch.maximum(da.norm(dim=-1,keepdim=True)/(.8*DT),torch.ones_like(da[:,:1]))
            ground_v=torch.stack([gv*torch.cos(yaw),torch.zeros_like(gv),-gv*torch.sin(yaw)],-1)
            velocity=torch.stack([ground_v,av],1);pos=pos+velocity*DT
            look=F.normalize(state[:,:,8:11]+raw[:,5:].reshape(b,2,3),dim=-1)
            positions.append(pos);velocities.append(velocity);looks.append(look);controls.append(raw[:,:5]);yaws.append(yaw)
            last=raw.to(context.dtype)
        return dict(trajectory=torch.stack(positions,1),velocity=torch.stack(velocities,1),look=torch.stack(looks,1),
                    controls=torch.stack(controls,1),yaw=torch.stack(yaws,1))

    def consequences(self,context,target_tokens,x,trajectory,look):
        b,h=trajectory.shape[:2];relative=(trajectory-x['state'][:,:,:3][:,None])/5
        time=torch.arange(1,h+1,device=context.device,dtype=torch.float32)[None,:,None].expand(b,-1,-1)/h
        temporal=torch.cat([time,time*time,torch.sin(time*torch.pi),torch.cos(time*torch.pi)],-1)
        tokens=torch.cat([relative.flatten(2),look.flatten(2),temporal],-1)
        hidden,_=self.consequence(tokens,self.consequence_initial(context)[None])
        task=self.task_head(torch.cat([hidden[:,:,None].expand(-1,-1,9,-1),target_tokens[:,None].expand(-1,h,-1,-1)],-1))
        # Two platform quality heads + absorbing monotone completion head.
        qual=task[...,:2].permute(0,1,3,2)
        initial=x['task'][...,6][:,None]
        completed=initial+(1-initial)*task[...,2].sigmoid().cummax(1).values
        return dict(quality_logits=qual,completion=completed,stable_logits=self.stability_head(hidden),los_logits=self.los_head(hidden).squeeze(-1))

    def forward(self,x,teacher_trajectory=None,teacher_look=None):
        context,targets=self.encode(x);pred=self.decode(context,x['state'])
        trajectory=pred['trajectory'] if teacher_trajectory is None else teacher_trajectory
        look=pred['look'] if teacher_look is None else teacher_look
        pred.update(self.consequences(context,targets,x,trajectory,look));return pred

def loss_fn(pred,y,x):
    displacement=F.smooth_l1_loss(pred['trajectory'],y['trajectory'])
    velocity=F.smooth_l1_loss(pred['velocity'],y['velocity'])
    immediate=F.smooth_l1_loss(pred['velocity'][:,:4],y['velocity'][:,:4])
    yaw=(1-torch.cos(pred['yaw']-y['yaw'])).mean()
    look=(1-(pred['look']*y['look']).sum(-1)).mean()
    quality=F.binary_cross_entropy_with_logits(pred['quality_logits'],y['qualified'],pos_weight=torch.tensor(3.,device=look.device))
    with torch.autocast(device_type='cuda',enabled=False):
        completion=F.binary_cross_entropy(pred['completion'].float().clamp(1e-5,1-1e-5),y['done'].float())
    stable=F.binary_cross_entropy_with_logits(pred['stable_logits'],y['stable'])
    los=F.binary_cross_entropy_with_logits(pred['los_logits'],y['los'])
    # Known geometry stays analytic: penalty uses the SAME inflated boxes as the safety gate.
    clearance=[]
    for p in range(2):
        boxes=x['safe_boxes'][:,p];point=pred['trajectory'][:,:,p,None]
        lo=boxes[...,:3]
        hi=boxes[...,3:];signed=torch.maximum(lo[:,None]-point,point-hi[:,None]).amax(-1)
        valid=x['safe_box_valid'][:,p,None]
        clearance.append((F.relu(.05-signed).square()*valid).sum()/valid.expand_as(signed).sum().clamp_min(1))
    safety=sum(clearance)
    loss=displacement+2*velocity+3*immediate+.2*yaw+.15*look+.3*quality+.2*completion+.1*stable+.05*los+2*safety
    return loss,dict(loss=loss.detach(),trajectory=displacement.detach(),velocity=velocity.detach(),quality=quality.detach(),completion=completion.detach(),safety=safety.detach())
