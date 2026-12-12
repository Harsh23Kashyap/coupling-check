"""Independent descriptive report check, separate from the frozen analyzer."""
import itertools,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
rows=[json.loads(s) for s in (ROOT/'results/first-fits.jsonl').read_text().splitlines()];report=json.loads((ROOT/'results/summary.json').read_text())
group=sorted([r for r in rows if (r['n'],r['rho'],r['epsilon'])==(512,.8,1)],key=lambda r:r['seed'])
d=[r['methods']['product']['metrics']['tv']-r['methods']['additive']['metrics']['tv'] for r in group];p=report['primary'];assert d==p['paired_seed_differences']
mean=sum(d)/8;assert abs(mean-p['mean'])<1e-14
rng=np.random.default_rng(20261213);samples=rng.integers(0,8,size=(10000,8));boots=sorted(sum(d[i] for i in indices)/8 for indices in samples)
def quantile(p):
 x=9999*p;i=math.floor(x);return boots[i]*(1-(x-i))+boots[min(i+1,9999)]*(x-i)
assert max(abs(a-b) for a,b in zip([quantile(.025),quantile(.975)],p['bootstrap_ci95']))<1e-14
count=sum(abs(sum(a*b for a,b in zip(d,sign))/8)>=abs(mean)-1e-14 for sign in itertools.product([-1,1],repeat=8));assert count/256==p['signflip_p']
assert len(report['secondary'])==108
for s in report['secondary']:
 g=[r['methods'][s['method']]['metrics'] for r in rows if (r['n'],r['rho'],r['epsilon'])==(s['n'],s['rho'],s['epsilon'])];assert len(g)==8
 for key,val in s['mean_metrics'].items():assert abs(val-sum(r[key] for r in g)/8)<1e-14
print(json.dumps({'status':'pass','primary_mean':mean,'bootstrap_interval':[quantile(.025),quantile(.975)],'signflip_assignments':256,'secondary_rows':108,'scope':'Independent aggregation of saved first outputs; no new experiment.'}))
