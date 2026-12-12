"""Fixed-budget adapted neural-generator check; not the upstream architecture."""
import math
import numpy as np
import torch
from torch import nn
from core import frequencies,GRID,metrics,population

class Generator(nn.Module):
    def __init__(self):
        super().__init__();self.network=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,4))
    def forward(self,z):
        raw=self.network(z)
        return torch.sigmoid(raw[:,:2]),torch.softmax(raw[:,2:],dim=1)

def phi(num,cat,seed,method):
    w,v=frequencies(seed);w=torch.tensor(w,dtype=num.dtype);v=torch.tensor(v,dtype=num.dtype)
    def rff(d,freq):
        a=num@freq[:d//2].T
        return torch.cat([a.cos(),a.sin()],dim=1)*math.sqrt(2/d)
    def add(d):return torch.cat([math.sqrt(2/3)*rff(d-2,w),math.sqrt(1/3)*cat],dim=1)
    def prod(d,freq):return (rff(d//2,freq)[:,:,None]*cat[:,None,:]).reshape(-1,d)
    if method=='additive':return add(128)
    if method=='product':return prod(128,w)
    return torch.cat([add(64),prod(64,v)],dim=1)/math.sqrt(2)

def train(seed,method,target):
    torch.manual_seed(1100000+seed);model=Generator();opt=torch.optim.Adam(model.parameters(),lr=.01)
    rng=torch.Generator().manual_seed(1200000+seed);target=torch.tensor(target,dtype=torch.float32);curve=[]
    for step in range(600):
        z=torch.randn(256,8,generator=rng);num,cat=model(z);mean=phi(num,cat,seed,method).mean(0);loss=((mean-target)**2).sum()
        if not torch.isfinite(loss):raise ValueError(f'Nonfinite loss at{step}')
        opt.zero_grad();loss.backward();opt.step()
        if step%25==0 or step==599:curve.append({'step':step+1,'loss':float(loss.detach())})
    model.eval()
    with torch.no_grad():
        z=torch.randn(8192,8,generator=torch.Generator().manual_seed(1300000+seed));num,cat=model(z)
        numeric=num.numpy();categorical=cat.numpy();nearest=np.argmin((numeric[:,:,None]-GRID[None,None,:])**2,axis=2)
        c=categorical.argmax(1);bins=(nearest[:,0]*4+nearest[:,1])*2+c;q=np.bincount(bins,minlength=32)/8192
        distance=float(np.mean((numeric-GRID[nearest])**2));entropy=float(np.mean(-np.sum(categorical*np.log(np.maximum(categorical,1e-30)),axis=1)))
    weights={k:v.detach().numpy() for k,v in model.state_dict().items()}
    return {'seed':seed,'method':method,'steps':600,'samples':8192,'curve':curve,'q':q.tolist(),'metrics':metrics(q,population(.8)),'mean_numeric_snap_squared_distance':distance,'mean_soft_category_entropy':entropy},weights,{'numeric':numeric,'category_soft':categorical,'bins':bins}
