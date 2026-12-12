"""Run only the inspected original RFF function, without its CLI/training script."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
import torch
from core import SUPPORT,frequencies,rff
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'sources/upstream/code_tab/single_generator_priv_all.py';tree=ast.parse(p.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='RFF_Gauss')
namespace={'torch':torch,'device':torch.device('cpu')};exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),namespace)
w,_=frequencies(0);source=namespace['RFF_Gauss'](126,torch.tensor(SUPPORT[:,:2],dtype=torch.float32),w[:63]).numpy();ours=rff(SUPPORT[:,:2],w,126)
error=float(np.max(abs(source-ours)));assert error<1e-6
print(json.dumps({'status':'pass','source_file_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_commit':'e4ae72dfba3941dec2ae3ffa7025afedeeb858cd','max_float32_vs_float64_error':error,'scope':'Original inspected RFF_Gauss function only; no upstream training, classifier or privacy-accountant reproduction.'},indent=2))
