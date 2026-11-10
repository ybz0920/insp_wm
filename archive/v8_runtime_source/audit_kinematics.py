"""Audit actual execution against the declared kinematic limits."""
import argparse,json
import numpy as np
from scene_runtime import ROOT

p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
out=ROOT/'evaluation'/a.name;trace=json.loads((out/'trace.json').read_text())
dt=np.diff([r['time_s'] for r in trace]);assert np.allclose(dt,.2)
stats={};checks={}
for key,speed_limit,accel_limit in [('ground',.6,.5),('air',.8,.8)]:
    position=np.array([r[key] for r in trace]);velocity=np.array([r[key+'_velocity'] for r in trace])
    speed=float(np.linalg.norm(velocity,axis=-1).max())
    accel=float(np.linalg.norm(np.diff(velocity,axis=0)/dt[:,None],axis=-1).max())
    integration=float(np.linalg.norm(np.diff(position,axis=0)-velocity[1:]*dt[:,None],axis=-1).max())
    stats[key]=dict(max_speed_mps=speed,max_vector_acceleration_mps2=accel,max_position_integration_error_m=integration)
    checks[key+'_speed']=speed<=speed_limit+1e-5;checks[key+'_acceleration']=accel<=accel_limit+1e-5
    checks[key+'_integration']=integration<1e-5
yaw=np.array([r['ground_yaw'] for r in trace]);turn=(np.diff(yaw)+np.pi)%(2*np.pi)-np.pi
max_turn=float(np.max(np.abs(turn/dt)));checks['yaw_rate']=max_turn<=np.pi/2+1e-5
velocity=np.array([r['ground_velocity'] for r in trace]);direction=np.stack([np.cos(yaw),-np.sin(yaw)],-1)
planar=velocity[:,[0,2]];cross=planar[:,0]*direction[:,1]-planar[:,1]*direction[:,0]
max_lateral=float(np.abs(cross).max());minimum_forward=float((planar*direction).sum(-1).min())
checks['forward_nonholonomic']=max_lateral<1e-5 and minimum_forward>=-1e-6
result=dict(status='passed' if all(checks.values()) else 'failed',checks=checks,platforms=stats,max_yaw_rate_radps=max_turn,
    max_lateral_velocity_mps=max_lateral,minimum_forward_velocity_mps=minimum_forward,
    scope='kinematic simulation consistency; not flight dynamics, actuator or real deployment validation')
(out/'kinematic_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
