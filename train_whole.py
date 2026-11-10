"""Eight-GPU whole-aircraft imitation + action-conditioned inspection prediction."""
import argparse,json,os,time,random,hashlib,shutil
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from dataset_whole import WholeDataset,ROOT
from model_whole import WholePlanner,loss_fn
from train import move,validate
from whole_aircraft_tasks import TASK_VERSION

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=6000);parser.add_argument('--name',default='whole_mainline_v1')
    parser.add_argument('--data-folder',default='data_whole_v1');parser.add_argument('--init-from');parser.add_argument('--hold-task-boundary',action='store_true')
    parser.add_argument('--feedback-version',type=int,default=2);parser.add_argument('--lr',type=float,default=3e-4);parser.add_argument('--reset-motion-head',action='store_true');parser.add_argument('--balance-stages',action='store_true');a=parser.parse_args()
    manifest=json.loads((ROOT/a.data_folder/'manifest.json').read_text())
    assert manifest['task_version']==TASK_VERSION and manifest['safety_contract']==dict(ground_margin=2.,air_margin=2.)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl');torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(919+rank);np.random.seed(919+rank);random.seed(919+rank)
    out=ROOT/'training'/a.name
    if rank==0:out.mkdir(parents=True,exist_ok=False)
    dist.barrier();started=time.time();net=WholePlanner(feedback_version=a.feedback_version).to(device);warm=net.initialize_sos();copied=[]
    if a.init_from:
        state=torch.load(a.init_from,map_location='cpu',weights_only=False)['model'];own=net.state_dict()
        for key,value in state.items():
            whole_checkpoint='mission_project.0.weight' in state
            if key in own and value.shape==own[key].shape and (whole_checkpoint or not key.startswith(('plan_cell.','plan_head.'))):own[key]=value;copied.append(key)
        net.load_state_dict(own,strict=True)
    if a.reset_motion_head:
        torch.nn.init.normal_(net.plan_head.weight,std=.001);torch.nn.init.zeros_(net.plan_head.bias)
    train=WholeDataset(a.data_folder,hold_task_boundary=a.hold_task_boundary)
    stage_counts=None
    if a.balance_stages:
        buckets={i:[] for i in range(10)}
        for eid,i in train.index:buckets[int(round(float(train.episodes[eid]['state'][i,0,13])*9))].append((eid,i))
        target=int(np.median([len(v) for v in buckets.values()]));train.index=[];stage_counts={}
        for stage,items in buckets.items():
            repeats=min(6,max(1,int(np.ceil(target/max(len(items),1)))));train.index.extend(items*repeats)
            stage_counts[stage]=dict(unique_windows=len(items),sampling_repeats=repeats)
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,seed=919)
    loader=DataLoader(train,batch_size=64,sampler=sampler,num_workers=0,pin_memory=True,drop_last=True)
    val=DataLoader(WholeDataset(a.data_folder,'validation',stride=8,hold_task_boundary=a.hold_task_boundary),batch_size=128,pin_memory=True) if rank==0 else None
    model=DDP(net,device_ids=[local]);optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/150)*(.1+.9*.5*(1+np.cos(np.pi*min(s,a.steps)/a.steps))))
    step=0;epoch=0;best=float('inf');validations=[]
    if rank==0:
        source=out/'source';source.mkdir()
        for f in ROOT.glob('*.py'):shutil.copy2(f,source/f.name)
        shutil.copy2(ROOT/a.data_folder/'manifest.json',out/'data_manifest.json')
        protocol=dict(task_version=TASK_VERSION,safety_contract=manifest['safety_contract'],world_size=world,global_batch=512,
            parameters=sum(p.numel() for p in net.parameters()),training_windows=len(train),steps=a.steps,precision='BF16',feedback_version=net.feedback_version,
            hold_task_boundary=a.hold_task_boundary,offline_metric_contract='current-goal future with terminal hold' if a.hold_task_boundary else 'recorded future including mission changes',
            stage_sampling=stage_counts,motion_head_reset=a.reset_motion_head,learning_rate=a.lr,
            air_geometric_projection=net.feedback_version>=6,
            ground_geometric_projection=net.feedback_version>=7,
            device_names=[torch.cuda.get_device_name(i) for i in range(8)],sos_warm_start=warm,initial_checkpoint=a.init_from,
            reused_tensor_count=len(copied),new_decoder=True,optimizer='fresh AdamW and warmup/cosine; not exact resume',
            inputs=['past received paired depth and capture pose/age','current telemetry','nine targets and progress','active target','two safe terminal observation goals','known CAD boxes'],
            exclusions=['no expert route at inference','no trajectory library','no future observation','no A* path in policy input'],
            scope='goal-conditioned direct joint short-horizon trajectories; task ordering and camera control remain shared rules')
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol),flush=True)
    def save(name):
        if rank:return
        ck=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,epoch=epoch,best=best,
            task_version=TASK_VERSION,safety_contract=manifest['safety_contract'],hold_task_boundary=a.hold_task_boundary,config=dict(width=256,horizon=24,feedback_version=net.feedback_version),rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(),
            note='rank-zero RNG only; no bit-exact multi-rank resume claim')
        tmp=out/(name+'.tmp');torch.save(ck,tmp);os.replace(tmp,out/name)
    while step<a.steps:
        sampler.set_epoch(epoch)
        for x,y in loader:
            x,y=move(x,device),move(y,device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(x,teacher_trajectory=y['trajectory'],teacher_look=y['look']);loss,metrics=loss_fn(pred,y,x)
            if not torch.isfinite(loss):raise FloatingPointError((rank,step))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();step+=1
            if step%100==0:
                values=torch.stack(list(metrics.values()));dist.reduce(values,0)
                if rank==0:
                    row=dict(step=step,epoch=epoch,elapsed_s=time.time()-started,**dict(zip(metrics,(values/world).cpu().tolist())))
                    with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    print(json.dumps(row),flush=True)
            if step%500==0 or step==a.steps:
                dist.barrier()
                if rank==0:
                    scores=validate(net,val,device);validations.append(dict(step=step,**scores));print(json.dumps(dict(validation=validations[-1])),flush=True)
                    if scores['ADE_m']<best:best=scores['ADE_m'];save('best.pt')
                    save('latest.pt');(out/'validation.json').write_text(json.dumps(validations,indent=2))
                dist.barrier()
            if step>=a.steps:break
        epoch+=1
    if rank==0:
        save('final.pt');receipt=dict(status='complete',steps=step,epochs_started=epoch,world_size=world,elapsed_s=time.time()-started,
            best_validation_ADE_m=best,checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),task_version=TASK_VERSION)
        (out/'complete.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
    dist.destroy_process_group()
if __name__=='__main__':main()
