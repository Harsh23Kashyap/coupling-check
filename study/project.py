"""Compact saved-output projection for the interactive application."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=ROOT/'results/first-fits.jsonl';cells=[json.loads(s) for s in p.read_text().splitlines()]
    for c in cells:
        for m in c['methods'].values():
            m.pop('raw_mean',None);m.pop('released_mean',None)
            if 'solver' in m:m['solver'].pop('gradient',None)
    d={'schema':1,'protocol_commit':'6ce8f0a','first_results_commit':'2795f9c','fits_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'cells':cells,'summary':json.loads((ROOT/'results/summary.json').read_text()),'neural':[json.loads(s) for s in (ROOT/'results/first-neural.jsonl').read_text().splitlines()]}
    raw=(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n').encode();(ROOT/'website/evidence.json').write_bytes(raw);(ROOT/'website/evidence.json.gz').write_bytes(gzip.compress(raw,mtime=0));print(len(raw),'JSON bytes',len(gzip.compress(raw,mtime=0)),'gzip bytes')
if __name__=='__main__':main()
