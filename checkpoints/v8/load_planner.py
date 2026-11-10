from pathlib import Path
import torch
from model_whole import WholePlanner

def load(device='cpu'):
    checkpoint=torch.load(Path(__file__).with_name('planner.pt'),map_location='cpu',weights_only=True)
    model=WholePlanner(**checkpoint['config']).to(device).eval()
    model.load_state_dict(checkpoint['model'],strict=True)
    return model

if __name__=='__main__':
    model=load()
    print('Strict load OK:',sum(p.numel() for p in model.parameters()),'parameters')
