"""Eight-GPU mainline: SOS warm start -> imitation + inspection-consequence learning.

DDP, BF16, whole-episode validation, atomic complete checkpoints and run receipts.
This is supervised imitation/auxiliary learning, not PPO on offline data.
"""
import argparse,json,os,time,random,hashlib,socket
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from dataset import PairedDataset,ROOT
from model import InspectionPlanner,loss_fn

def move(batch,device):return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

@torch.no_grad()
def validate(model,loader,device):
    model.eval();sums=torch.zeros(5,device=device);count=0
    for x,y in loader:
        x,y=move(x,device),move(y,device)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x,teacher_trajectory=y['trajectory'],teacher_look=y['look'])
        ade=(p['trajectory']-y['trajectory']).norm(dim=-1).mean();fde=(p['trajectory'][:,-1]-y['trajectory'][:,-1]).norm(dim=-1).mean()
        q=torch.nn.functional.binary_cross_entropy_with_logits(p['quality_logits'],y['qualified'])
        one=(p['trajectory'][:,0]-y['trajectory'][:,0]).norm(dim=-1).mean()
        vel=(p['velocity'][:,0]-y['velocity'][:,0]).norm(dim=-1).mean()
        sums+=torch.stack([ade,fde,q,one,vel])*len(x['state']);count+=len(x['state'])
    model.train();return dict(zip(['ADE_m','FDE_m','quality_BCE','first_step_error_m','first_velocity_error_mps'],(sums/count).cpu().tolist()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2400);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--name',default='train_mainline_v1');p.add_argument('--resume');p.add_argument('--init-from')
    p.add_argument('--data-folder',default='data_v1');a=p.parse_args()
    # Earlier datasets were recorded with 1.0 m ground / 1.5 m air clearance.
    # A changed safety contract requires new demonstrations, not relabeling them.
    from safety import GROUND_MARGIN,AIR_MARGIN
    data_protocol=json.loads((ROOT/a.data_folder/'manifest.json').read_text())
    recorded=data_protocol.get('safety_contract',dict(ground_margin=1.,air_margin=1.5))
    if recorded!=dict(ground_margin=GROUND_MARGIN,air_margin=AIR_MARGIN):
        raise ValueError('Dataset safety contract differs from runtime. Collect and freeze matching demonstrations before training.')
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    assert world==8,'This authorized training recipe expects eight GPUs'
    torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    seed=919+rank;torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    out=ROOT/'training'/a.name
    if rank==0:
        if out.exists() and not a.resume:raise FileExistsError(out)
        out.mkdir(parents=True,exist_ok=True)
    dist.barrier();start=time.time();model=InspectionPlanner().to(device);warm=model.initialize_sos()
    if a.init_from:model.load_state_dict(torch.load(a.init_from,map_location='cpu',weights_only=False)['model'],strict=True)
    trainset=PairedDataset(folder=a.data_folder,split='train');sampler=DistributedSampler(trainset,num_replicas=world,rank=rank,shuffle=True,seed=919)
    loader=DataLoader(trainset,batch_size=a.batch,sampler=sampler,num_workers=0,pin_memory=True,drop_last=True)
    validation=DataLoader(PairedDataset(folder=a.data_folder,split='validation',stride=8),batch_size=96,num_workers=0,pin_memory=True) if rank==0 else None
    model=DDP(model,device_ids=[local]);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min(1.,(step+1)/100)*(.1+.9*.5*(1+np.cos(np.pi*min(step,a.steps)/a.steps))))
    step=0;epoch=0;best=float('inf');history=[]
    if a.resume:
        ck=torch.load(a.resume,map_location=device,weights_only=False);model.module.load_state_dict(ck['model'],strict=True)
        scheduler.load_state_dict(ck['scheduler']);optimizer.load_state_dict(ck['optimizer']);step=ck['step'];epoch=ck['epoch'];best=ck['best']
        torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state(ck['rng_cuda'],device)
    if rank==0:
        source=out/'source';source.mkdir(exist_ok=True)
        import shutil
        for f in ROOT.glob('*.py'):shutil.copy2(f,source/f.name)
        shutil.copy2(ROOT/a.data_folder/'manifest.json',out/'data_manifest.json')
        protocol=dict(world_size=world,global_batch=a.batch*world,steps=a.steps,seed=919,parameters=sum(p.numel() for p in model.parameters()),
            warm_start=warm,train_samples=len(trainset),precision='BF16',device_names=[torch.cuda.get_device_name(i) for i in range(8)],
            scope='mainline prototype, one approximate C919, no held-out-aircraft claim',init_from=a.init_from,data_folder=a.data_folder,
            inference_inputs=['received depth history','capture poses/age/validity','current vehicle telemetry','inspection targets/progress','known CAD boxes'],
            forbidden_inference_inputs=['future images','expert route','trajectory library','candidate index'])
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol),flush=True)
    def checkpoint(name):
        if rank!=0:return
        data=dict(model=model.module.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,epoch=epoch,best=best,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device),config=dict(width=256,horizon=24),
            note='BF16 has no GradScaler; stored rank-0 RNG only, resume is continuation not bit-exact multi-rank replay')
        tmp=out/(name+'.tmp');torch.save(data,tmp);os.replace(tmp,out/name)
    while step<a.steps:
        sampler.set_epoch(epoch)
        for x,y in loader:
            x,y=move(x,device),move(y,device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                prediction=model(x,teacher_trajectory=y['trajectory'],teacher_look=y['look']);loss,metrics=loss_fn(prediction,y,x)
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at rank {rank} step {step}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();step+=1
            if step%50==0:
                values=torch.stack(list(metrics.values()));dist.reduce(values,dst=0)
                if rank==0:
                    row=dict(step=step,epoch=epoch,elapsed_s=time.time()-start,lr=scheduler.get_last_lr()[0],**dict(zip(metrics.keys(),(values/world).cpu().tolist())))
                    with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    print(json.dumps(row),flush=True)
            if step%400==0 or step==a.steps:
                dist.barrier()
                if rank==0:
                    score=validate(model.module,validation,device);row=dict(step=step,**score);history.append(row)
                    print(json.dumps(dict(validation=row)),flush=True)
                    if score['ADE_m']<best:best=score['ADE_m'];checkpoint('best.pt')
                    checkpoint('latest.pt');(out/'validation.json').write_text(json.dumps(history,indent=2))
                dist.barrier()
            if step>=a.steps:break
        epoch+=1
    if rank==0:
        checkpoint('final.pt');receipt=dict(status='complete',steps=step,epochs_started=epoch,world_size=8,
            elapsed_s=time.time()-start,best_validation_ADE_m=best,final_checkpoint_sha256=hashlib.sha256((out/'final.pt').read_bytes()).hexdigest())
        (out/'complete.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
    dist.destroy_process_group()

if __name__=='__main__':main()
