"""Frozen primary and all-group descriptive analysis."""
import itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    rows=[json.loads(s) for s in (ROOT/'results/first-fits.jsonl').read_text().splitlines()]
    primary=sorted([r for r in rows if r['n']==512 and r['rho']==.8 and r['epsilon']==1],key=lambda r:r['seed']);assert len(primary)==8
    delta=np.array([r['methods']['product']['metrics']['tv']-r['methods']['additive']['metrics']['tv'] for r in primary]);boot=np.random.default_rng(20261213).choice(delta,size=(10000,8)).mean(1)
    mean=float(delta.mean());sign=[abs(float(np.mean(delta*np.array(s)))) for s in itertools.product([-1,1],repeat=8)]
    summary={'primary':{'comparison':'product minus additive total variation; lower is better','n':512,'rho':.8,'epsilon':1,'delta':1e-6,'paired_seed_differences':delta.tolist(),'mean':mean,'median':float(np.median(delta)),'bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),'signflip_p':sum(v>=abs(mean)-1e-14 for v in sign)/256,'lower_tv':int(sum(delta< -1e-12)),'higher_tv':int(sum(delta>1e-12)),'ties':int(sum(abs(delta)<=1e-12)),'scope':'Eight simulation seeds of one authored distribution, not independent real datasets.'},'secondary':[]}
    for n in [128,512,2048]:
      for rho in [-.8,0,.8]:
       for eps in [.3,1,None]:
        group=[r for r in rows if (r['n'],r['rho'],r['epsilon'])==(n,rho,eps)]
        for method in ['additive','product','mixed','histogram']:
            keys=list(group[0]['methods'][method]['metrics']);summary['secondary'].append({'n':n,'rho':rho,'epsilon':eps,'method':method,'seeds':len(group),'mean_metrics':{k:float(np.mean([r['methods'][method]['metrics'][k] for r in group])) for k in keys}})
    neural=[json.loads(s) for s in (ROOT/'results/first-neural.jsonl').read_text().splitlines()]
    summary['neural']={m:{'complete':sum(r['method']==m and r['status']=='complete' for r in neural),'failed':sum(r['method']==m and r['status']!='complete' for r in neural),'mean_tv':float(np.mean([r['metrics']['tv'] for r in neural if r['method']==m and r['status']=='complete'])) if any(r['method']==m and r['status']=='complete' for r in neural) else None} for m in ['additive','product','mixed']}
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary['primary'],indent=2))
if __name__=='__main__':main()
