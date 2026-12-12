"""One-shot prospective reconstruction and generator run, preserving first records."""
import hashlib,itertools,json,os,time,traceback,platform
from pathlib import Path
import numpy as np
import scipy
import torch
from core import NS,RHOS,EPS,METHODS,SUPPORT,population,features,cohort,multiplier,simplex,reconstruct,metrics
from neural import train
ROOT=Path(__file__).resolve().parents[1]

def write(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def main():
    for path,digest in json.loads((ROOT/'FREEZE.json').read_text())['sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    results=ROOT/'results';results.mkdir(exist_ok=True)
    assert not (results/'first-fits.jsonl').exists() and not (results/'first-neural.jsonl').exists(),'First outputs already exist; do not overwrite'
    begin=time.monotonic();exact=[]
    for seed in range(8):
      for method in METHODS:
        F=features(SUPPORT,seed,method);assert np.max(abs(np.linalg.norm(F,axis=1)-1))<1e-12
        means=[population(r)@F for r in RHOS]
        for a,b in itertools.combinations(range(3),2):exact.append({'seed':seed,'method':method,'rho_a':RHOS[a],'rho_b':RHOS[b],'squared_mean_distance':float(np.sum((means[a]-means[b])**2))})
    write(results/'exact-population-means.json',exact)
    targets={};count=0;solver_failures=0
    with (results/'first-fits.jsonl').open('x') as file:
      for n in NS:
       for ri,rho in enumerate(RHOS):
        for seed in range(8):
         ids,empirical,z,zh=cohort(n,ri,seed);p=population(rho)
         for eps in EPS:
          methods={}
          for method in METHODS:
           F=features(SUPPORT,seed,method);raw=empirical@F;noise=2*multiplier(eps)/n*z;target=raw+noise;q,solver=reconstruct(F,target);solver_failures+=int(not solver['success'])
           methods[method]={'raw_mean':raw.tolist(),'released_mean':target.tolist(),'noise_std':2*multiplier(eps)/n,'q':q.tolist(),'solver':solver,'metrics':metrics(q,p)}
           if n==512 and rho==.8 and eps==1:targets[(seed,method)]=target
          hist_raw=empirical+np.sqrt(2)*multiplier(eps)/n*zh;qh=simplex(hist_raw)
          methods['histogram']={'released_mean':hist_raw.tolist(),'noise_std':np.sqrt(2)*multiplier(eps)/n,'q':qh.tolist(),'metrics':metrics(qh,p),'scope':'32knownpublicbins and tighter sensitivity; different dimension from128RFF controls'}
          row={'n':n,'rho':rho,'rho_index':ri,'seed':seed,'epsilon':eps,'delta':1e-6,'population':p.tolist(),'empirical':empirical.tolist(),'controls':{'empirical':metrics(empirical,p),'independent':metrics(np.full(32,1/32),p)},'methods':methods}
          file.write(json.dumps(row,allow_nan=False)+'\n');file.flush();count+=1
          if count%12==0:print(f'{count}/216 reconstruction groups',flush=True)
    (results/'neural').mkdir(exist_ok=True);torch.set_num_threads(1);neural_done=0
    with (results/'first-neural.jsonl').open('x') as file:
      for seed in range(8):
       for method in METHODS:
        try:
            row,weights,samples=train(seed,method,targets[(seed,method)]);row['status']='complete'
            np.savez_compressed(results/f'neural/{seed}-{method}-weights.npz',**weights)
            np.savez_compressed(results/f'neural/{seed}-{method}-samples.npz',**samples)
        except Exception as error:
            row={'seed':seed,'method':method,'status':'failed','error':str(error),'traceback':traceback.format_exc()}
        file.write(json.dumps(row,allow_nan=False)+'\n');file.flush();neural_done+=1;print(f'{neural_done}/24 neural fits',flush=True)
    write(results/'terminal.json',{'state':'complete','finite_groups':count,'finite_rff_optimizations':count*3,'finite_solver_failures':solver_failures,'neural_attempts':neural_done,'elapsed_seconds':time.monotonic()-begin,'environment':{'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'neural_device':'cpu_float32_one_thread'},'scope':'Public authored simulations; not a confidential-data release or full paper benchmark.'})
    print('Terminal complete',flush=True)
if __name__=='__main__':main()
