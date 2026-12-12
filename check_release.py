"""Exact prospective/first-output and explicit-runtime publication gate."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for manifest in ['FREEZE.json','FIRST_RESULTS_SEAL.json']:
    records=json.loads((ROOT/manifest).read_text());records=records.get('sha256',records)
    for p,h in records.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,(manifest,p)
assert gzip.decompress((ROOT/'website/evidence.json.gz').read_bytes())==(ROOT/'website/evidence.json').read_bytes()
if (ROOT/'runtime-manifest.json').exists():
    records=json.loads((ROOT/'runtime-manifest.json').read_text())
    for p,h in records.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    actual={str(p.relative_to(ROOT)) for p in (ROOT/'website').rglob('*') if p.is_file()};assert actual==set(records),(actual-set(records),set(records)-actual)
print('Frozen protocol, first outputs and runtime bytes pass')
