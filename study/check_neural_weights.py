"""Post-run independent NumPy forward check of saved generator weights and samples."""
import json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
worst=0.;count=0
for seed in range(8):
    z=torch.randn(8192,8,generator=torch.Generator().manual_seed(1300000+seed)).numpy().astype(float)
    for method in ['additive','product','mixed']:
        w=np.load(ROOT/f'results/neural/{seed}-{method}-weights.npz',allow_pickle=False)
        h=z
        for layer in [0,2]:
            h=h@w[f'network.{layer}.weight'].astype(float).T+w[f'network.{layer}.bias'];h=h/(1+np.exp(-h))
        raw=h@w['network.4.weight'].astype(float).T+w['network.4.bias'];numeric=1/(1+np.exp(-raw[:,:2]));logits=raw[:,2:]-raw[:,2:].max(axis=1,keepdims=True);soft=np.exp(logits);soft/=soft.sum(axis=1,keepdims=True)
        s=np.load(ROOT/f'results/neural/{seed}-{method}-samples.npz',allow_pickle=False)
        error=max(float(abs(numeric-s['numeric']).max()),float(abs(soft-s['category_soft']).max()));assert error<2e-5,(seed,method,error)
        worst=max(worst,error);count+=1
print(json.dumps({'status':'pass','saved_models':count,'sample_predictions':count*8192,'max_numpy_float64_vs_saved_torch_float32_error':worst,'scope':'Independent NumPy dense/SiLU/sigmoid/softmax forward check; latent draws recreated with frozen Torch seeds. No independent training or privacy certification.'}))
