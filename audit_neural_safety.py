"""Continuous segment-to-box clearance for executed cylindrical/spherical bodies."""
import argparse,json
import numpy as np
from scene_runtime import ROOT,CollisionWorld

def segment_box_distance(start,end,lo,hi):
    a=start[:,None,None,:];v=(end-start)[:,None,None,:]
    low=lo[None,:,None,:];high=hi[None,:,None,:]
    times=np.concatenate([np.clip(np.divide(low-a,v,out=np.zeros(np.broadcast_shapes(low.shape,a.shape,v.shape)),where=np.abs(v)>1e-12),0,1),
        np.clip(np.divide(high-a,v,out=np.zeros(np.broadcast_shapes(high.shape,a.shape,v.shape)),where=np.abs(v)>1e-12),0,1)],-1)[:,:,0]
    times=np.sort(np.concatenate([np.zeros(times.shape[:2]+(1,)),times,np.ones(times.shape[:2]+(1,))],-1),-1)
    left,right=times[:,:,:-1],times[:,:,1:];mid=(left+right)/2
    at=a+mid[:,:,:,None]*v;outside=(at<low)|(at>high)
    bound=np.where(at<low,low,high);c=np.where(outside,a-bound,0);dv=np.where(outside,v,0)
    opt=-np.sum(c*dv,-1)/np.maximum(np.sum(dv*dv,-1),1e-20);opt=np.clip(opt,left,right)
    point=a+opt[:,:,:,None]*v;delta=np.maximum(np.maximum(low-point,point-high),0)
    return np.sqrt((delta*delta).sum(-1)).min(-1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args();out=ROOT/'evaluation'/a.name
    trace=json.loads((out/'trace.json').read_text());world=CollisionWorld();boxes=np.array([m.bounds for n,m in world.parts.items() if n!='apron'])
    gp=np.array([r['ground'] for r in trace]);ap=np.array([r['air'] for r in trace])
    horizontal=segment_box_distance(gp[:-1,[0,2]],gp[1:,[0,2]],boxes[:,0][:,[0,2]],boxes[:,1][:,[0,2]])
    vertical=np.maximum(np.maximum(boxes[:,0,1]-1.4,-boxes[:,1,1]),0)
    ground=float(np.sqrt(np.maximum(horizontal-.55,0)**2+vertical[None]**2).min())
    air=float(segment_box_distance(ap[:-1],ap[1:],boxes[:,0],boxes[:,1]).min()-.35)
    r=ap-gp-[0,.7,0];dr=np.diff(r,axis=0);t=np.clip(-(r[:-1]*dr).sum(-1)/np.maximum((dr*dr).sum(-1),1e-20),0,1)
    peer=float(np.linalg.norm(r[:-1]+t[:,None]*dr,axis=-1).min())
    result=dict(status='passed' if min(ground,air)>=2.-1e-5 and peer>2 else 'failed',
        ground_continuous_body_clearance_lower_m=ground,air_continuous_body_clearance_lower_m=air,minimum_peer_centres_m=peer,
        method='exact segment-to-component AABB distance; UGV vertical cylinder radius .55 height 1.4, UAV sphere radius .35; bounds conservative for CAD meshes',
        max_ground_speed_mps=float(np.linalg.norm(np.array([r['ground_velocity'] for r in trace]),axis=-1).max()),
        max_air_speed_mps=float(np.linalg.norm(np.array([r['air_velocity'] for r in trace]),axis=-1).max()),
        scope='executed path safety; completion is reported separately; static CAD and kinematic bodies')
    (out/'safety_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    assert result['status']=='passed',result
if __name__=='__main__':main()
