"""Mid-horizon quality/progress world surrogate; whitelist excludes all labels/future traces.
Both variants have identical parameters. Structured mode uses an absorbing completion
 state and three consecutive qualified observations; direct mode regresses progress
 with monotonic completed credit and the same preserved initial completion.
"""
import torch
from torch import nn
KEYS=['x_history_residual','x_history_flags','x_history_camera','x_history_valid','x_history_age','x_surface','x_surface_normals','x_current_task','x_current_motion','x_fitted','x_initial_completed','x_initial_dwell','x_source_step','x_remaining_fraction','x_program','x_goal','x_intent','x_controller','x_route','x_route_valid']
CANDIDATE_KEYS=['x_program','x_goal','x_intent','x_controller','x_route','x_route_valid']
class TaskConsequenceSurrogate(nn.Module):
 def __init__(self,structured=True):
  super().__init__();self.structured=structured
  self.spatial=nn.Sequential(nn.Conv2d(4,16,5,2,2),nn.GELU(),nn.Conv2d(16,24,3,2,1),nn.GELU(),nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(192,32),nn.GELU())
  self.measure=nn.Linear(40,48);self.history=nn.GRU(48,48,batch_first=True)
  self.global_encoder=nn.Sequential(nn.Linear(246,96),nn.GELU(),nn.Linear(96,64),nn.GELU())
  self.route=nn.GRU(5,32,batch_first=True)
  self.candidate=nn.Sequential(nn.Linear(282,96),nn.GELU())
  self.initial=nn.Linear(304,64);self.future=nn.GRU(18,64,batch_first=True)
  self.region=nn.Sequential(nn.Linear(19,32),nn.GELU());self.region_head=nn.Sequential(nn.Linear(98,64),nn.GELU(),nn.Linear(64,3))
  self.shared_head=nn.Linear(64,2);self.end_head=nn.Linear(64,2)
  with torch.no_grad():self.shared_head.bias[1]=-5.
 def forward(self,x):
  residual=x['x_history_residual'].float();flags=x['x_history_flags'].long();v=x['x_history_valid'].float();b,t,c=residual.shape[:3];n=x['x_program'].shape[1]
  maps=torch.stack([residual,(flags&1).float(),((flags>>1)&1).float(),((flags>>2)&1).float()],3);im=self.spatial(maps.reshape(b*t*c,4,32,64)).reshape(b,t,c,32)
  token=self.measure(torch.cat([im,x['x_history_camera'].float(),v[...,None],(x['x_history_age'].float()/10)[...,None]],-1))*v[...,None];_,hidden=self.history(token.permute(0,2,1,3).reshape(b*c,t,48));hist=hidden[-1].reshape(b,144)
  surface=torch.cat([x['x_surface'].float(),x['x_surface_normals'].float()],-1)
  global_raw=torch.cat([surface.flatten(1),x['x_fitted'].float().flatten(1),x['x_current_task'].float(),x['x_current_motion'].float(),x['x_initial_completed'].float(),x['x_initial_dwell'].float(),x['x_source_step'].float().reshape(b,1),x['x_remaining_fraction'].float().reshape(b,1)],-1)
  context=torch.cat([hist,self.global_encoder(global_raw)],-1)
  _,rh=self.route(torch.cat([x['x_route'].float(),x['x_route_valid'].float()[...,None]],-1).reshape(b*n,32,5))
  ca=self.candidate(torch.cat([x['x_controller'].float(),x['x_intent'].float(),x['x_program'].float(),x['x_goal'].float(),rh[-1].reshape(b,n,32)],-1));h0=self.initial(torch.cat([ca,context[:,None].expand(-1,n,-1)],-1)).reshape(b*n,64)
  time=torch.arange(1,61,device=ca.device,dtype=ca.dtype)/60;temporal=torch.stack([time,time.square(),torch.sin(time*3.14159265),torch.cos(time*3.14159265)],-1)
  decoder=torch.cat([temporal[None,None].expand(b,n,-1,-1),x['x_program'].float()[:,:,None].expand(-1,-1,60,-1),x['x_goal'].float()[:,:,None].expand(-1,-1,60,-1)],-1)
  future,_=self.future(decoder.reshape(b*n,60,18),h0[None]);future=future.reshape(b,n,60,64);r=self.region(surface);initial=torch.stack([x['x_initial_completed'].float(),x['x_initial_dwell'].float()],-1)
  rr=self.region_head(torch.cat([future[:,:,:,None].expand(-1,-1,-1,9,-1),r[:,None,None].expand(-1,n,60,-1,-1),initial[:,None,None].expand(-1,n,60,-1,-1)],-1));shared=self.shared_head(future);qualified=rr[...,0].sigmoid();stable=shared[...,0].sigmoid();hazard=shared[...,1].sigmoid();collision=1-torch.cumprod(1-hazard,-1)
  if self.structured:
   done=x['x_initial_completed'].float()[:,None].expand(-1,n,-1);dwell=(x['x_initial_dwell']*3).round().long()[:,None].expand(-1,n,-1);p0=(1-done)*(dwell==0);p1=(1-done)*(dwell==1);p2=(1-done)*(dwell>=2);completions=[];progresses=[]
   for h in range(60):
    effective=qualified[:,:,h]*stable[:,:,h,None]*(1-collision[:,:,h,None]);done=done+p2*effective;p0,p1,p2=(p0+p1+p2)*(1-effective),p0*effective,p1*effective;completions.append(done);progresses.append(done+(p1+2*p2)/3)
   completed=torch.stack(completions,2);progress=torch.stack(progresses,2)
  else:
   initial_done=x['x_initial_completed'].float()[:,None,None];completed=(initial_done+(1-initial_done)*rr[...,1].sigmoid()).cummax(2).values;progress=torch.maximum(completed,rr[...,2].sigmoid())
  end=self.end_head(future).sigmoid()
  return dict(completed=completed,progress=progress,qualified=qualified,stable=stable,collision=collision,end=end)

def loss(pred,y,mask,local):
 target=y.float();valid=mask.float();den=valid.sum().clamp_min(1)
 def mse(p,t):return (((p-t).square().mean(-1))*valid).sum()/den
 def bce(p,t):return (nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),t,reduction='none').mean(-1)*valid).sum()/den
 completed=target[...,:9];progress=torch.where(completed>.5,torch.ones_like(completed),target[...,9:18]);objective=bce(pred['completed'],completed)+mse(pred['progress'],progress)+.5*bce(pred['qualified'],target[...,18:27])+.25*bce(pred['stable'][...,None],target[...,27,None])+2*bce(pred['collision'][...,None],target[...,28,None])
 last=(mask.sum(-1)-1).clamp_min(0).long();end=pred['end'].gather(2,last[...,None,None].expand(-1,-1,1,2)).squeeze(2);candidate=mask.any(-1).float();end_loss=((end-local.float()[...,[3,5]]).square().mean(-1)*candidate).sum()/candidate.sum().clamp_min(1)
 return objective+.2*end_loss
