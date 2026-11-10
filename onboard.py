"""NumPy-only airborne tracker. No torch, simulator, scene mesh or neural model.

Ground sends a mesh-checked path with an 8 cm tracking corridor. The airborne
node checks its own segment against that corridor and the current peer pose.
This is a kinematic interface, not a replacement for a vehicle flight controller.
"""
import numpy as np


def look_rotation(position,target):
    f=np.asarray(target)-position;f=f/max(np.linalg.norm(f),1e-9)
    right=np.cross(f,[0.,1.,0.])
    if np.linalg.norm(right)<1e-6:right=np.array([1.,0.,0.])
    right/=np.linalg.norm(right)
    return np.column_stack([right,np.cross(right,f),-f])


def turn(rotation,target,limit):
    delta=rotation.T@target
    angle=float(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))
    if angle<=limit:return target,angle
    axis=np.array([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])
    if np.linalg.norm(axis)<1e-7:
        vals,vecs=np.linalg.eigh((delta+delta.T)/2);axis=vecs[:,np.argmax(vals)]
    axis/=max(np.linalg.norm(axis),1e-9)
    x,y,z=axis;k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return rotation@(np.eye(3)+np.sin(limit)*k+(1-np.cos(limit))*(k@k)),angle


def corridor_segment(a,b,path,radius=.08):
    length=np.linalg.norm(b-a);count=max(2,int(np.ceil(length/.02))+1)
    points=np.linspace(a,b,count);segments=path[1:]-path[:-1]
    fractions=np.clip(((points[:,None]-path[None,:-1])*segments[None]).sum(-1)/np.maximum((segments*segments).sum(-1)[None],1e-9),0,1)
    closest=path[None,:-1]+fractions[...,None]*segments[None]
    distance=np.linalg.norm(points[:,None]-closest,axis=-1).min(1)
    return bool(np.all(distance+length/(count-1)/2<=radius))


def track(state,command,step,peer_position,dt=.2,static_safety=None):
    valid=(command['issued_step']<=step<=command['expires_step'] and command['frame']=='world_xyz_y_up')
    path=np.asarray(command['path'],float);look=np.asarray(command['look_at'],float)
    valid=valid and path.ndim==2 and path.shape[1]==3 and len(path)>=2 and np.isfinite(path).all() and np.isfinite(look).all()
    if not valid:
        state.velocity[:]=0.
        return True,True,True
    target=path[-1]
    if len(path)>2:
        segments=path[1:]-path[:-1]
        fractions=np.clip(((state.position-path[:-1])*segments).sum(-1)/np.maximum((segments*segments).sum(-1),1e-9),0,1)
        projection=path[:-1]+fractions[:,None]*segments
        index=int(np.argmin(np.linalg.norm(projection-state.position,axis=-1)))
        if fractions[index]>.9 and index+2<len(path):index+=1
        target=path[index+1]
    delta=target-state.position;distance=np.linalg.norm(delta)
    desired=delta/max(distance,1e-9)*min(command['speed_limit'],1.8*distance,distance/dt)
    change=desired-state.velocity
    velocity=state.velocity+change*min(1.,command['acceleration_limit']*dt/max(np.linalg.norm(change),1e-9))
    end=state.position+velocity*dt
    peer_safe=np.linalg.norm((end-peer_position)[[0,2]])>=.55 or end[1]-peer_position[1]>=1.9
    safe=corridor_segment(state.position,end,path,command.get('corridor_radius',.08)) and peer_safe
    if static_safety is not None:safe=safe and static_safety(state.position,end)
    if not safe:end=state.position.copy();velocity=np.zeros(3);state.blocked+=1
    state.distance+=float(np.linalg.norm(end-state.position));state.energy+=dt*(1+.2*np.linalg.norm(velocity)**2)
    state.position=end;state.velocity=velocity
    state.rotation,angle=turn(state.rotation,look_rotation(end,look),np.deg2rad(60)*dt)
    stable=bool(np.linalg.norm(velocity)<.08 and angle<np.deg2rad(3))
    return stable,safe,False
