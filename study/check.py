"""Independent scalar-feature, mechanism, metrics and convex optimality checks."""
import hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
GRID=[.125,.375,.625,.875]
DOMAIN=[(x,y,c) for x in GRID for y in GRID for c in [0,1]]
RHOS=[-.8,0,.8]

def pop(rho):return np.array([(1+rho*(1 if (x-.5)*(y-.5)>0 else -1)*(2*c-1))/32 for x,y,c in DOMAIN])
def scalar_features(seed,method):
    w=np.random.default_rng(700000+seed).normal(size=(64,2))/.25
    v=np.random.default_rng(800000+seed).normal(size=(16,2))/.25
    rows=[]
    for x,y,c in DOMAIN:
        cat=[float(c==0),float(c==1)]
        def rf(dim,weights):
            angles=[x*a+y*b for a,b in weights[:dim//2]]
            return np.array([math.cos(a) for a in angles]+[math.sin(a) for a in angles])*math.sqrt(2/dim)
        def add(dim):return np.r_[math.sqrt(2/3)*rf(dim-2,w),math.sqrt(1/3)*np.array(cat)]
        def prod(dim,weights):return np.array([r*b for r in rf(dim//2,weights) for b in cat])
        rows.append(add(128) if method=='additive' else prod(128,w) if method=='product' else np.r_[add(64),prod(64,v)]/math.sqrt(2))
    return np.array(rows)

def score(q,p):
    tv=sum(abs(float(a-b)) for a,b in zip(q,p))/2
    num_q=[sum(q[2*i:2*i+2]) for i in range(16)];num_p=[sum(p[2*i:2*i+2]) for i in range(16)]
    cat_q=[sum(q[c::2]) for c in range(2)];cat_p=[sum(p[c::2]) for c in range(2)]
    weights=[(1 if (x-.5)*(y-.5)>0 else -1)*(2*c-1) for x,y,c in DOMAIN]
    coupling=sum(float(v)*s for v,s in zip(q,weights));truth=sum(float(v)*s for v,s in zip(p,weights))
    accuracy=0
    for i in range(16):accuracy+=p[2*i+int(q[2*i+1]>q[2*i])]
    return {'tv':tv,'numeric_marginal_tv':sum(abs(a-b) for a,b in zip(num_q,num_p))/2,'categorical_marginal_tv':sum(abs(a-b) for a,b in zip(cat_q,cat_p))/2,'coupling':coupling,'coupling_abs_error':abs(coupling-truth),'population_rule_accuracy':float(accuracy)}

def compare(a,b):
    assert a.keys()==b.keys()
    for k in a:assert abs(a[k]-b[k])<1e-10,(k,a[k],b[k])

def main():
    terminal=json.loads((ROOT/'results/terminal.json').read_text());assert terminal['state']=='complete'
    rows=[json.loads(s) for s in (ROOT/'results/first-fits.jsonl').read_text().splitlines()];assert len(rows)==216
    manifest=json.loads((ROOT/'inputs/cohort-manifest.json').read_text());manifest={(c['n'],c['rho_index'],c['seed']):c for c in manifest}
    matrices={(s,m):scalar_features(s,m) for s in range(8) for m in ['additive','product','mixed']}
    for f in matrices.values():assert f.shape==(32,128) and np.max(abs(np.linalg.norm(f,axis=1)-1))<1e-12
    checked=0;max_gap=0;flags=[]
    for row in rows:
        n,ri,seed,eps=row['n'],row['rho_index'],row['seed'],row['epsilon'];p=pop(RHOS[ri]);assert np.max(abs(p-row['population']))<1e-14
        ids=np.random.default_rng(20261212+10000*seed+100*n+ri).choice(32,size=n,p=p);emp=np.bincount(ids,minlength=32)/n
        assert hashlib.sha256(ids.tobytes()).hexdigest()==manifest[(n,ri,seed)]['ids_sha256'];assert np.max(abs(emp-row['empirical']))<1e-14
        normal=np.random.default_rng(900000+10000*seed+100*n+ri).normal(size=128)
        sigma=math.sqrt(2*math.log(1.25/1e-6))/eps if eps is not None else 0
        for method,item in row['methods'].items():
            q=np.array(item['q']);assert len(q)==32 and min(q)>-1e-10 and abs(sum(q)-1)<1e-9
            compare(item['metrics'],score(q,p));checked+=1
            if method=='histogram':
                z=np.random.default_rng(950000+10000*seed+100*n+ri).normal(size=32);target=emp+math.sqrt(2)*sigma/n*z
                assert np.max(abs(target-item['released_mean']))<1e-12
                lo=min(target)-1;hi=max(target)
                for _ in range(120):
                    mid=(lo+hi)/2
                    if sum(max(v-mid,0) for v in target)>1:lo=mid
                    else:hi=mid
                assert np.max(abs(q-np.maximum(target-(lo+hi)/2,0)))<1e-10
            else:
                F=matrices[(seed,method)];raw=emp@F;target=raw+2*sigma/n*normal
                assert np.max(abs(raw-item['raw_mean']))<1e-12 and np.max(abs(target-item['released_mean']))<1e-12
                assert abs(item['noise_std']-2*sigma/n)<1e-14
                grad=2*(F@(F.T@q-target)+1e-6*q);gap=float(grad@q-min(grad));max_gap=max(gap,max_gap)
                objective=float(np.sum((F.T@q-target)**2)+1e-6*(q@q));assert abs(objective-item['solver']['objective'])<1e-10
                assert gap<1e-5,(n,ri,seed,eps,method,gap)
                if not item['solver']['success']:flags.append([n,ri,seed,eps,method,item['solver']['status']])
        compare(row['controls']['empirical'],score(emp,p));compare(row['controls']['independent'],score(np.full(32,1/32),p))
    exact=json.loads((ROOT/'results/exact-population-means.json').read_text());assert len(exact)==72
    for r in exact:
        F=matrices[(r['seed'],r['method'])];diff=(pop(r['rho_a'])-pop(r['rho_b']))@F
        assert abs(float(diff@diff)-r['squared_mean_distance'])<1e-12
        if r['method']=='additive':assert diff@diff<1e-25
    neural=[json.loads(s) for s in (ROOT/'results/first-neural.jsonl').read_text().splitlines()];assert len(neural)==24
    complete=0;failed=[]
    for r in neural:
        if r['status']!='complete':failed.append(r);continue
        z=np.load(ROOT/f"results/neural/{r['seed']}-{r['method']}-samples.npz",allow_pickle=False)
        numeric=z['numeric'];cat=z['category_soft'];assert numeric.shape==(8192,2) and cat.shape==(8192,2)
        assert np.isfinite(numeric).all() and np.isfinite(cat).all();indices=np.argmin((numeric[:,:,None]-np.array(GRID)[None,None,:])**2,axis=2)
        bins=(indices[:,0]*4+indices[:,1])*2+cat.argmax(1);assert np.array_equal(bins,z['bins'])
        q=np.bincount(bins,minlength=32)/8192;assert np.max(abs(q-r['q']))<1e-14;compare(r['metrics'],score(q,pop(.8)))
        assert r['steps']==600 and len(r['curve'])==25 and r['curve'][-1]['step']==600
        complete+=1
    report={'status':'pass','finite_group_count':216,'finite_method_metric_records':checked,'exact_population_pairs':72,'max_convex_frank_wolfe_gap':max_gap,'solver_failure_flags':flags,'neural_complete':complete,'neural_failed':failed,'scope':'Independent feature arithmetic, sampled cohorts, mechanisms, simplex/convex optimality and saved-sample metrics; no independent neural retraining.'}
    (ROOT/'results/independent-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
