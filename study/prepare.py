"""Prepare public sampled inputs and representation hashes before any fit."""
import hashlib,json
from pathlib import Path
import numpy as np
from core import NS,RHOS,METHODS,cohort,features,SUPPORT
ROOT=Path(__file__).resolve().parents[1]
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def main():
    rows=[]
    for n in NS:
      for i,rho in enumerate(RHOS):
       for seed in range(8):
        ids,empirical,z,zh=cohort(n,i,seed)
        rows.append({'n':n,'rho':rho,'rho_index':i,'seed':seed,'ids_sha256':sha(ids),'empirical_sha256':sha(empirical),'paired_noise_sha256':sha(z),'histogram_noise_sha256':sha(zh),'feature_sha256':{m:sha(features(SUPPORT,seed,m)) for m in METHODS}})
    (ROOT/'inputs/cohort-manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(ROOT/'inputs/public-domain.npz',support=SUPPORT)
    print('Prepared72public sampled cohorts, no optimization or neural outcomes')
if __name__=='__main__':main()
