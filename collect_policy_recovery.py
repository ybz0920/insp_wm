"""On-policy stopped-state recovery interventions, TRAIN seeds only; not full DAgger."""
import argparse,json,time,hashlib,traceback
import numpy as np
import torch
from scene_runtime import ROOT,AircraftRenderer
from whole_env import WholeEnv
from model_whole import WholePlanner
from evaluate_whole import model_input

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--policy-run',default='whole_mainline_v4');p.add_argument('--out',default='data_whole_interventions_v4');p.add_argument('--seed-base',type=int,default=600000);a=p.parse_args();torch.set_num_threads(2)
    ckpath=ROOT/'training'/a.policy_run/'best.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    model=WholePlanner(feedback_version=ck['config'].get('feedback_version',1)).cuda().eval();model.load_state_dict(ck['model'],strict=True)
    parents=json.loads((ROOT/'data_whole_v1/manifest.json').read_text())['splits']['train'][:16]
    out=ROOT/a.out;out.mkdir(exist_ok=True);renderer=AircraftRenderer((128,128));env=WholeEnv(renderer);failures=[]
    try:
        for index in range(a.worker,len(parents),8):
            parent=parents[index];env.reset(parent['seed'],expert=False,recovery=False)
            try:
                while env.stage<10:
                    original_stage=env.stage;start=time.time();policy_steps=0;consecutive_rejections=0
                    # Let the actual learned policy generate its own state distribution.
                    for _ in range(250):
                        row=env.observe();env.advance_stage()
                        if env.success or env.stage!=original_stage:break
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):pred=model(model_input(env,row))
                        before_rejections=sum(env.rejections)
                        env.step({k:pred[k][0].float().cpu().numpy() for k in ['trajectory','velocity','yaw']});policy_steps+=1
                        consecutive_rejections=consecutive_rejections+1 if sum(env.rejections)>before_rejections else 0
                        if consecutive_rejections>=5:break
                    if env.success:break
                    if env.stage!=original_stage:continue
                    # Bounded physical braking before the expert route is queried.
                    for _ in range(10):
                        if all(np.linalg.norm(p.velocity)<1e-7 for p in env.actors):break
                        env.observe();pos=[];vel=[]
                        for j,actor in enumerate(env.actors):
                            speed=np.linalg.norm(actor.velocity);v=actor.velocity*max(0,1-(.5 if j==0 else .8)*.2/max(speed,1e-9))
                            pos.append(actor.position+v*.2);vel.append(v)
                        env.step(dict(trajectory=np.repeat(np.array(pos)[None],3,0),velocity=np.repeat(np.array(vel)[None],3,0),yaw=np.repeat(env.g.yaw,3)))
                    stopped=[p.position.tolist() for p in env.actors];env.expert=True;env.assign();rows=[]
                    for _ in range(700):
                        rows.append(env.observe())
                        arrived=all(not p.queue and np.linalg.norm(p.velocity)<1e-7 for p in env.actors)
                        if arrived and (env.stage==9 or env.done[env.stage]):break
                        env.step()
                    assert arrived and (env.stage==9 or env.done[env.stage]),('failed intervention',parent['seed'],env.stage)
                    if len(rows)>24:
                        seed=a.seed_base+index*10+original_stage;file=out/f'episode_{seed}.npz'
                        arrays={k:np.asarray([r[k] for r in rows],dtype=np.uint16 if k=='depth' else np.float32) for k in rows[0]}
                        arrays['boxes']=env.boxes;arrays['seed']=np.array(seed);np.savez_compressed(file,**arrays)
                        receipt=dict(seed=seed,file=file.name,steps=len(rows),success=True,parent_seed=parent['seed'],stage=original_stage,
                            policy_steps=policy_steps,consecutive_rejections=consecutive_rejections,policy_run=a.policy_run,stopped_positions=stopped,source_checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),
                            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),kind='on-policy stopped-state expert intervention; no held-out parents')
                        (out/f'episode_{seed}.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(dict(seed=seed,parent=parent['seed'],stage=original_stage,steps=len(rows),wall_s=time.time()-start)),flush=True)
                    env.expert=False;env.advance_stage()
                    if env.success:break
            except Exception:failures.append(dict(parent=parent['seed'],stage=env.stage,error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        (out/f'worker_{a.worker}.json').write_text(json.dumps(dict(failures=failures),indent=2))
    finally:env.close();renderer.close()
    if failures:print(json.dumps(dict(failed_parents=len(failures))),flush=True)
if __name__=='__main__':main()
