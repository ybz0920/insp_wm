"""Goal-conditioned joint direct planner: SOS encoders + mission fusion + state-feedback decoder."""
import torch
from torch import nn
import torch.nn.functional as F
from model import InspectionPlanner,HORIZON,DT,loss_fn as base_loss

class WholePlanner(InspectionPlanner):
    def __init__(self,width=256,horizon=HORIZON,feedback_version=2):
        super().__init__(width,horizon)
        self.feedback_version=feedback_version
        self.mission_project=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Linear(width,width))
        self.active_project=nn.Linear(width,width)
        self.plan_cell=nn.GRUCell(width+4+11+12,width)
        self.plan_head=nn.Linear(width,11)
        nn.init.normal_(self.plan_head.weight,std=.005);nn.init.zeros_(self.plan_head.bias)
        self.plan_head.bias.data[0]=-1.
        if feedback_version>=4:
            # Metre-scale local face distances preserve geometry that is almost
            # invisible after global CAD normalization; these are not waypoints.
            self.geometry_project=nn.Sequential(nn.Linear(72,width),nn.GELU(),nn.Linear(width,width))
            nn.init.zeros_(self.geometry_project[-1].weight);nn.init.zeros_(self.geometry_project[-1].bias)
        if feedback_version>=5:
            # The old residual +/-0.8 could not counter a goal prior of 0.8
            # while commanding retreat/ascent around the tail. Add independent
            # learned correction authority; retain the final 0.8 m/s norm cap.
            # Zero initialization preserves the previous policy before fitting.
            self.air_correction=nn.Linear(width,3)
            nn.init.zeros_(self.air_correction.weight);nn.init.zeros_(self.air_correction.bias)
    def forward(self,x,teacher_trajectory=None,teacher_look=None):
        context,targets=self.encode(x)
        mission=torch.cat([(x['goals']-x['state'][:,:,:3]).flatten(1)/20,x['active']],-1)
        active=(targets*x['active'][:,:,None]).sum(1)
        context=self.norm(context+self.mission_project(mission)+self.active_project(active))
        pred=self.decode_goal(context,x['state'],x['goals'],x['boxes'])
        tr=pred['trajectory'] if teacher_trajectory is None else teacher_trajectory
        look=pred['look'] if teacher_look is None else teacher_look
        pred.update(self.consequences(context,targets,x,tr,look));return pred
    def local_geometry(self,pos,goals,physical):
        features=[]
        for j in range(2):
            lo=physical[...,:3].clone();hi=physical[...,3:].clone()
            valid=torch.ones_like(lo[...,0],dtype=torch.bool)
            if j==0:
                valid=lo[...,1]<=3.4
                lo[...,[0,2]]-=2.55;hi[...,[0,2]]+=2.55
                lo[...,1]=-100.;hi[...,1]=100.
            else:lo-=2.35;hi+=2.35
            faces=torch.cat([lo-pos[:,j,None],pos[:,j,None]-hi],-1)
            distance=faces.amax(-1).masked_fill(~valid,1e5)
            ids=distance.topk(3,largest=False).indices
            goal_faces=torch.cat([lo-goals[:,j,None],goals[:,j,None]-hi],-1)
            if j==0:
                faces=faces.clone();goal_faces=goal_faces.clone()
                faces[...,[1,4]]=0;goal_faces[...,[1,4]]=0
            pair=torch.cat([faces,goal_faces],-1)
            features.append(pair.gather(1,ids[...,None].expand(-1,-1,12)).flatten(1))
        return torch.cat(features,-1).clamp(-6,6)/2
    def constrained_air_velocity(self,position,previous,desired,physical):
        """Differentiable local face constraints, no path search or candidates.

        Choose one separating face per inflated box. The speed interval contains
        zero, and a braking-distance bound slows the normal component. Intersect
        it with the acceleration ball by a feasible line segment. The unchanged
        execution gate remains responsible for rejecting infeasible starts.
        """
        lo=physical[...,:3]-2.35;hi=physical[...,3:]+2.35
        faces=torch.cat([lo-position[:,None],position[:,None]-hi],-1)
        gap,face=faces.max(-1)
        def allowed(distance):
            return (torch.sqrt((.8*DT)**2+2*.8*(distance-.01).clamp_min(0))-.8*DT).clamp(0,.8)
        limit=allowed(gap);lower=[];upper=[]
        world_lo=position.new_tensor([-30.,2.5,-25.]);world_hi=position.new_tensor([30.,15.,25.])
        for axis in range(3):
            positive=torch.where(face==axis,limit,torch.full_like(limit,.8)).amin(-1)
            negative=torch.where(face==axis+3,limit,torch.full_like(limit,.8)).amin(-1)
            upper.append(torch.minimum(positive,allowed(world_hi[axis]-position[:,axis])))
            lower.append(-torch.minimum(negative,allowed(position[:,axis]-world_lo[axis])))
        lower=torch.stack(lower,-1);upper=torch.stack(upper,-1)
        target=torch.maximum(torch.minimum(desired,upper),lower)
        anchor=torch.maximum(torch.minimum(previous,upper),lower)
        offset=anchor-previous;direction=target-anchor
        aa=direction.square().sum(-1,keepdim=True);bb=(offset*direction).sum(-1,keepdim=True)
        cc=offset.square().sum(-1,keepdim=True);radius2=(.8*DT)**2
        fraction=((-bb+torch.sqrt((bb.square()+aa*(radius2-cc)).clamp_min(1e-12)))/aa.clamp_min(1e-12)).clamp(0,1)
        projected=anchor+fraction*direction
        infeasible=cc>radius2+1e-8
        brake=previous*(1-(.8*DT)/previous.norm(dim=-1,keepdim=True).clamp_min(1e-9)).clamp_min(0)
        return torch.where(infeasible,brake,projected),infeasible.squeeze(-1)
    def ground_velocity_bounds(self,position,physical):
        point=position[:,[0,2]]
        lo=physical[...,[0,2]]-2.55;hi=physical[...,[3,5]]+2.55
        valid=physical[...,1]<=3.4
        gap,face=torch.cat([lo-point[:,None],point[:,None]-hi],-1).max(-1)
        def allowed(distance):
            return (torch.sqrt((.5*DT)**2+2*.5*(distance-.01).clamp_min(0))-.5*DT).clamp(0,.6)
        limit=allowed(gap);lower=[];upper=[]
        world_hi=point.new_tensor([30.,25.])
        for axis in range(2):
            positive=torch.where(valid&(face==axis),limit,torch.full_like(limit,.6)).amin(-1)
            negative=torch.where(valid&(face==axis+2),limit,torch.full_like(limit,.6)).amin(-1)
            upper.append(torch.minimum(positive,allowed(world_hi[axis]-point[:,axis])))
            lower.append(-torch.minimum(negative,allowed(point[:,axis]+world_hi[axis])))
        return torch.stack(lower,-1),torch.stack(upper,-1)
    def constrained_ground_step(self,position,speed,yaw,heading,preferred_speed,physical):
        """Forward-only ground motion with face, yaw-rate and vector-acceleration bounds."""
        lower,upper=self.ground_velocity_bounds(position,physical)
        preferred=.6*torch.stack([torch.cos(heading),-torch.sin(heading)],-1)
        tangent=torch.maximum(torch.minimum(preferred,upper),lower)
        valid=tangent.square().sum(-1)>1e-10
        tx=torch.where(valid,tangent[:,0],torch.full_like(speed,1e-5))
        safe_heading=torch.where(valid,-torch.atan2(tangent[:,1],tx),yaw)
        error=torch.atan2(torch.sin(safe_heading-yaw),torch.cos(safe_heading-yaw))
        # Leave radial acceleration room when rotating while moving. This only
        # strengthens the old speed/yaw constraints; it never permits strafing.
        lateral_angle=torch.asin((.9*.5*DT/(speed+1e-6)).clamp(max=.9))
        max_angle=torch.minimum(lateral_angle,torch.full_like(speed,torch.pi/2*DT))
        angle=torch.maximum(torch.minimum(error,max_angle),-max_angle)
        def interval(theta):
            direction=torch.stack([torch.cos(yaw+theta),-torch.sin(yaw+theta)],-1)
            component_cap=torch.where(direction>=0,upper/direction.clamp_min(1e-8),lower/direction.clamp_max(-1e-8))
            component_cap=torch.where(direction.abs()>1e-6,component_cap,torch.full_like(component_cap,.6))
            cap=component_cap.amin(-1).clamp(0,.6)
            centre=speed*torch.cos(theta)
            radius=torch.sqrt(((.5*DT)**2-(speed*torch.sin(theta)).square()).clamp_min(1e-10))
            return (centre-radius).clamp_min(0),torch.minimum(centre+radius,cap)
        low,high=interval(angle)
        angle=torch.where(high<low,torch.zeros_like(angle),angle)
        low,high=interval(angle);infeasible=high<low-1e-7
        wanted=preferred_speed*(1-error.abs()/.25).clamp(0,1)
        new_speed=torch.maximum(torch.minimum(wanted,high),low)
        new_speed=torch.where(infeasible,(speed-.5*DT).clamp_min(0),new_speed)
        angle=torch.where(infeasible,torch.zeros_like(angle),angle)
        return new_speed,yaw+angle,safe_heading,infeasible
    def decode_goal(self,context,state,goals,boxes=None):
        b=len(context);h=context;last=torch.zeros(b,11,device=context.device,dtype=context.dtype)
        pos=state[:,:,:3].float();gv=state[:,0,3:6].norm(dim=-1);av=state[:,1,3:6].float()
        yaw=torch.atan2(state[:,0,7],state[:,0,6]);positions=[];velocities=[];looks=[];controls=[];yaws=[];turns=[];headings=[];infeasible=[];ground_infeasible=[]
        for i in range(self.horizon):
            t=torch.full((b,1),(i+1)/self.horizon,device=context.device,dtype=context.dtype)
            temporal=torch.cat([t,t*t,torch.sin(t*torch.pi),torch.cos(t*torch.pi)],-1)
            delta_goal=goals-pos
            if self.feedback_version>=2:
                # Explicit goal bearing in the ground body's frame preserves a
                # useful signal near the goal; v1 divided metre-scale errors by 20.
                gx,gz=delta_goal[:,0,0],delta_goal[:,0,2]
                gx=torch.where(gx.square()+gz.square()<1e-10,torch.full_like(gx,1e-5),gx)
                bearing=-torch.atan2(gz,gx)-yaw
                feedback=torch.cat([delta_goal.flatten(1)/5,gv[:,None],av,torch.cos(bearing)[:,None],torch.sin(bearing)[:,None]],-1)
            else:
                feedback=torch.cat([delta_goal.flatten(1)/20,gv[:,None],av,torch.cos(yaw)[:,None],torch.sin(yaw)[:,None]],-1)
            local_context=context
            if self.feedback_version>=4:
                local_context=context+self.geometry_project(self.local_geometry(pos,goals,boxes).to(context.dtype))
            h=self.plan_cell(torch.cat([local_context,temporal,last,feedback],-1).to(context.dtype),h);raw=self.plan_head(h).float()
            if self.feedback_version>=3:
                distance=delta_goal[:,0,[0,2]].norm(dim=-1)
                reference=-torch.atan2(gz,gx)
                reference=torch.where(distance>.20,reference,yaw)
                desired_heading=reference+torch.pi*torch.tanh(raw[:,1])
                error=torch.atan2(torch.sin(desired_heading-yaw),torch.cos(desired_heading-yaw))
                omega=(error/DT).clamp(-torch.pi/2,torch.pi/2)
                alignment=(1-error.abs()/.25).clamp(0,1)
                nominal=.6*(distance/.8).clamp(max=1)
                preferred_g=(nominal+.3*torch.tanh(raw[:,0])).clamp(0,.6)
                desired_g=preferred_g*alignment
            else:
                desired_g=.6*torch.sigmoid(raw[:,0]);omega=torch.tanh(raw[:,1])*torch.pi/2
                desired_heading=yaw+omega*DT
            if self.feedback_version>=7:
                gv,new_yaw,desired_heading,invalid_ground=self.constrained_ground_step(pos[:,0],gv,yaw,desired_heading,preferred_g,boxes)
                omega=(new_yaw-yaw)/DT;yaw=new_yaw;ground_infeasible.append(invalid_ground)
            else:
                gv=gv+(desired_g-gv).clamp(-.5*DT,.5*DT);yaw=yaw+omega*DT
            desired_a=.8*torch.tanh(raw[:,2:5])
            if self.feedback_version>=5:
                desired_a=desired_a+.8*torch.tanh(self.air_correction(h).float())
            if self.feedback_version>=3:
                nominal_air=delta_goal[:,1]/torch.maximum(delta_goal[:,1].norm(dim=-1,keepdim=True)/.8,torch.ones_like(delta_goal[:,1,:1]))
                desired_a=desired_a+nominal_air
            desired_a=desired_a/torch.maximum(desired_a.norm(dim=-1,keepdim=True)/.8,torch.ones_like(desired_a[:,:1]))
            if self.feedback_version>=6:
                av,invalid=self.constrained_air_velocity(pos[:,1],av,desired_a,boxes)
                infeasible.append(invalid)
            else:
                delta=desired_a-av;av=av+delta/torch.maximum(delta.norm(dim=-1,keepdim=True)/(.8*DT),torch.ones_like(delta[:,:1]))
            ground_v=torch.stack([gv*torch.cos(yaw),torch.zeros_like(gv),-gv*torch.sin(yaw)],-1)
            velocity=torch.stack([ground_v,av],1);pos=pos+velocity*DT
            look=F.normalize(state[:,:,8:11]+raw[:,5:].reshape(b,2,3),dim=-1)
            positions.append(pos);velocities.append(velocity);looks.append(look);controls.append(raw[:,:5]);yaws.append(yaw);turns.append(omega);headings.append(desired_heading)
            last=raw.to(context.dtype)
        result=dict(trajectory=torch.stack(positions,1),velocity=torch.stack(velocities,1),look=torch.stack(looks,1),
            controls=torch.stack(controls,1),yaw=torch.stack(yaws,1),turn_rate=torch.stack(turns,1),desired_heading=torch.stack(headings,1))
        if infeasible:result['air_constraint_infeasible']=torch.stack(infeasible,1)
        if ground_infeasible:result['ground_constraint_infeasible']=torch.stack(ground_infeasible,1)
        return result

def loss_fn(pred,y,x):
    base,metrics=base_loss(pred,y,x)
    turn=F.smooth_l1_loss(pred['turn_rate'][:,:4],y['turn_rate'][:,:4])
    first=F.smooth_l1_loss(pred['velocity'][:,0],y['velocity'][:,0])
    # Relative motion emphasizes executable local motion rather than absolute scene coordinates.
    initial=x['state'][:,:,:3][:,None]
    local=F.smooth_l1_loss((pred['trajectory']-initial)[:,:4],(y['trajectory']-initial)[:,:4])
    loss=base+1.5*turn+4*first+2*local
    heading=(1-torch.cos(pred['desired_heading'][:,:4]-y['yaw'][:,:4])).mean()
    loss=loss+heading
    metrics.update(loss=loss.detach(),turn=turn.detach(),first=first.detach());return loss,metrics
