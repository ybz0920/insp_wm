"""Whole-episode split; current/past received images only; future labels separate."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from safety import GROUND_MARGIN,AIR_MARGIN
from model import HORIZON

ROOT=Path(__file__).resolve().parent

def freeze_manifest(folder='data_v1'):
    folder=ROOT/folder;entries=[]
    for path in sorted(folder.glob('episode_*.json')):
        row=json.loads(path.read_text());actual=folder/row['file']
        assert hashlib.sha256(actual.read_bytes()).hexdigest()==row['sha256']
        entries.append(row)
    assert len(entries)==128,f'Expected 128 complete collection receipts, found {len(entries)}'
    rng=np.random.default_rng(919);order=rng.permutation(len(entries));split={}
    for name,ids in [('train',order[:96]),('validation',order[96:112]),('test',order[112:])]:
        split[name]=[entries[i] for i in ids]
    result=dict(seed=919,split_unit='whole simulated episode',scene='one approximate C919 with left/right sectors',
        total_episodes=len(entries),episodes_with_all_targets=sum(e['success'] for e in entries),
        training_domain='random starts, local target shifts, task order, packet delay/drop; not new aircraft generalization',splits=split)
    path=folder/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2))
    return result

class PairedDataset(Dataset):
    def __init__(self,folder='data_v1',split='train',stride=2):
        folder=ROOT/folder;manifest=json.loads((folder/'manifest.json').read_text())
        self.episodes=[];self.index=[]
        for row in manifest['splits'][split]:
            data=dict(np.load(folder/row['file']))
            n=len(data['state']);eid=len(self.episodes);self.episodes.append(data)
            self.index.extend((eid,i) for i in range(0,n-HORIZON,stride))
        self.split=split
    def __len__(self):return len(self.index)
    def __getitem__(self,idx):
        eid,i=self.index[idx];d=self.episodes[eid];hist=np.maximum(0,i-np.array([6,4,2,0]));future=np.arange(i+1,i+1+HORIZON)
        state=d['state'][i];physical=d['boxes'].copy();n=len(physical)
        safe=np.tile(physical[None],(2,1,1));valid=np.ones((2,n),np.float32)
        valid[0]=physical[:,1]<=1.4+GROUND_MARGIN
        safe[0,:,0]-=.55+GROUND_MARGIN;safe[0,:,2]-=.55+GROUND_MARGIN
        safe[0,:,3]+=.55+GROUND_MARGIN;safe[0,:,5]+=.55+GROUND_MARGIN;safe[0,:,1]=-100;safe[0,:,4]=100
        safe[1,:,:3]-=.35+AIR_MARGIN;safe[1,:,3:]+=.35+AIR_MARGIN
        x=dict(depth=d['depth'][hist].astype(np.int32),image_pose=d['image_pose'][hist],
            packet=d['state'][hist][:,:,[12,11]],state=state,task=d['task'][i],boxes=physical,
            safe_boxes=safe,safe_box_valid=valid)
        y=dict(trajectory=d['state'][future,:,:3],velocity=d['state'][future,:,3:6],
            yaw=np.arctan2(d['state'][future,0,7],d['state'][future,0,6]),look=d['look'][future],
            qualified=d['qualified'][future],stable=d['stable'][future],done=d['done'][future],los=d['los'][future])
        return {k:torch.from_numpy(np.asarray(v).copy()) for k,v in x.items()},{k:torch.from_numpy(np.asarray(v).copy()) for k,v in y.items()}

if __name__=='__main__':
    m=freeze_manifest();print(json.dumps({k:len(v) for k,v in m['splits'].items()}))
    for split in ['train','validation','test']:
        d=PairedDataset(split=split);print(split,len(d),{k:tuple(v.shape) for k,v in d[0][0].items()})
