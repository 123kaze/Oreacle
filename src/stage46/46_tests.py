"""Deterministic CPU checks for Stage 46, without selecting on any formal scores."""
from pathlib import Path
import hashlib, importlib.util, math, random
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')
SRC=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('checks46',SRC/'46_checks.py')
checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
s=checks.sel
for f in SRC.glob('46_*.py'):
    compile(f.read_text(),str(f),'exec')
assert len(list(SRC.glob('46_*')))==7
assert len(list(SRC.glob('*.py')))+len(list(SRC.glob('*.sh')))==47
assert len(list((SRC.parent/'inputs').glob('*/*.png')))==60
assert checks.sha(SRC.parent/'inputs/sources.json')==checks.parent['source_manifest_sha256']
for src in checks.gates:
    checks.reference(src,'1.8',True)

# Ties, count-boundaries, and out-of-band keys. No candidate images or metrics.
keys=[(0,q) for q in range(-105,105)]
metric=s.distances((0,),None)
for n in (1,2,13,14,15,209,210):
    err={key:(8 if i%2 else -8) if i<n else 9 for i,key in enumerate(keys)}
    a=s.nearest(err);b=s.diverse(err,metric)
    assert len(set(b))==len(b)==14 and b[0]==a[0]
    assert sum(abs(err[k])<=8 for k in b)==min(n,14)
    assert (n>14 or b==a)
    assert s.diverse(dict(reversed(list(err.items()))),metric)==b
    assert s.coverage(err,b,metric)['feasible_pool']==n
try:s.diverse({key:-9 for key in keys},metric)
except AssertionError:pass
else:raise AssertionError('No valid pool must fail closed')
all_ok={k:0 for k in keys};seq=s.diverse(all_ok,metric)
assert seq[:3]==[(0,0),(0,-105),(0,104)]
assert s.coverage(all_ok,seq,metric)['cover_radius']<s.coverage(all_ok,s.nearest(all_ok),metric)['cover_radius']
# Direct FP64 map check against the decomposed distance and an independent greedy oracle.
rng=np.random.default_rng(46000)
fields=rng.standard_normal((14,5,7)).astype(np.float32);fields[0]=0
keys=[(slot,q) for slot in s.SLOTS for q in range(-7,8)]
explicit={(slot,q):fields[i].astype(np.float64)+q/16384 for i,slot in enumerate(s.SLOTS) for q in range(-7,8)}
metric=s.distances(s.SLOTS,fields)
direct=lambda x,y:float(np.mean((explicit[x]-explicit[y])**2))
for x,y in zip(keys,keys[::-1]):
    assert math.isclose(metric(x,y),direct(x,y),abs_tol=1e-14,rel_tol=1e-14)
err={k:int(rng.integers(-12,13)) for k in keys}
ordered=sorted((k for k in keys if abs(err[k])<=8),key=lambda k:(abs(err[k]),k[0],abs(k[1]),k[1]))
want=[ordered[0]]
while len(want)<14:
    want.append(max((k for k in ordered if k not in want),key=lambda k:min(direct(k,j) for j in want)))
assert s.diverse(err,metric)==want
assert len({k[0] for k in want})==14
assert all(k[0]==0 for k in s.nearest({k:0 if k[0]==0 else 8 for k in keys}))
print('PASS: isolated sources, parent locks and gates, budget/feasibility/ties, global span, exact field-distance oracle and deterministic FPS')
