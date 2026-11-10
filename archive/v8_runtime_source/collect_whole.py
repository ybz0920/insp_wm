import argparse,json,hashlib,time,traceback
import numpy as np
from scene_runtime import ROOT,AircraftRenderer
from whole_env import WholeEnv
from whole_aircraft_tasks import TASK_VERSION

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    out=ROOT/'data_whole_v1';out.mkdir(exist_ok=True);renderer=AircraftRenderer((128,128));env=WholeEnv(renderer);failures=[]
    try:
        for i in range(a.worker,128,a.workers):
            seed=40000+i;receipt=out/f'episode_{seed}.json'
            if receipt.exists():continue
            start=time.time()
            try:
                env.reset(seed,expert=True,recovery=i>=64);initial_stage=env.stage;rows=[]
                for tick in range(3500):
                    rows.append(env.observe());env.advance_stage()
                    if env.success:break
                    env.step()
                assert env.success,('teacher incomplete',seed,env.stage)
                arrays={k:np.asarray([r[k] for r in rows],dtype=np.uint16 if k=='depth' else np.float32) for k in rows[0]}
                arrays['boxes']=env.boxes;arrays['seed']=np.array(seed)
                file=out/f'episode_{seed}.npz';np.savez_compressed(file,**arrays)
                result=dict(seed=seed,file=file.name,steps=len(rows),success=True,initial_stage=initial_stage,recovery=i>=64,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),wall_s=time.time()-start)
                receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
            except Exception:
                failures.append(dict(seed=seed,error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        (out/f'worker_{a.worker}.json').write_text(json.dumps(dict(failures=failures),indent=2))
    finally:env.close();renderer.close()
    if failures:raise RuntimeError(failures)

if __name__=='__main__':main()
