"""Pure archive validation for the frozen 210-probe, 14-candidate Q14 experiment."""
from pathlib import Path
import hashlib, json, importlib.util, math
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')
SRC=Path(__file__).resolve().parent
RUN=SRC.parent
ROOT=RUN.parent
OLD=ROOT/'stage45-equal-budget-v1-0e9eDXBk/results'
SMOKE=ROOT/'stage45-budget-smoke-BnKI16fF'
L45='5765c5ca852051d9a472318bbf016120799787c687a5a40819720c5043253304'
C45='d10d5e5eea026f0c0e8d0a41ce1e345791216d85b087fbe426f566e8e44909df'
J='rd_stream_total'
read=lambda p: json.loads(p.read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(OLD/'locked.json')==L45 and sha(OLD/'complete.json')==C45
parent=read(OLD/'locked.json')
marks=read(OLD/'complete.json')
assert marks['lock']==L45 and sha(OLD/'summary.json')==marks['summary']
assert all(sha(SRC/name)==h for name,h in parent['code'].items())
assert sha(SMOKE/'complete.json')==parent['diagnostic41']
smokemarks=read(SMOKE/'complete.json')
assert sha(SMOKE/'plan.json')==smokemarks['plan']
gates=read(SMOKE/'plan.json')['sources']
assert len(gates)==2 and not ({im['rgb_sha256'] for im in gates}&{im['rgb_sha256'] for im in parent['images']})
links={}
for rate in parent['rates']:
    f=OLD/rate/'complete.json'
    assert sha(f)==marks['rates'][rate]
    st=read(f)
    assert st['lock']==L45 and st['rate']==rate and len(st['records'])==60
    links[rate]=st['records']
spec=importlib.util.spec_from_file_location('sel46',SRC/'46_selection.py')
sel=importlib.util.module_from_spec(spec);spec.loader.exec_module(sel)


def reference(im,rate,gate):
    stem=Path(im['name']).stem
    path=SMOKE/stem if gate else OLD/rate/im['dataset']/stem
    assert sha(path/'record.json')==(smokemarks['records'][stem] if gate else links[rate][stem])
    ref=read(path/'record.json')
    assert ref['source']==im
    if gate:
        assert im in gates and rate=='1.8' and ref['plan']==smokemarks['plan']
    else:
        assert ref['lock']==L45 and ref['rate']==rate and im in parent['images']
    return ref,path


def compatible(c,d):
    for key in ('slot','q','body_sha','stream_sha','rgb8','actual_bytes','byte_error','feasible'):
        assert c[key]==d[key], (key,c[key],d[key])
    for key in ('lpips','dists','bpp',J,'psnr_db','ms_ssim'):
        assert math.isclose(c[key],d[key],rel_tol=0,abs_tol=1e-10), (key,c[key],d[key])


def verify_family(rows,family,ref,folder,target):
    nearest=rows[family+'-Nearest']; diverse=rows[family+'-Diverse']
    prior=ref['methods'][family+'-Q14']
    assert nearest['probes']==diverse['probes']==prior['probes']
    for c,d in zip(nearest['candidates'],prior['candidates'],strict=True):
        compatible(c,d)
    compatible(nearest['winner'],prior['winner'])
    slots=(0,) if family=='Global' else sel.SLOTS
    fields=None
    if family=='Spatial':
        path=folder/'spatial_offsets.npy'
        assert sha(path)==diverse['info']['offsets_sha']
        fields=np.load(path,allow_pickle=False)
    squared=sel.distances(slots,fields)
    errors={(p['slot'],p['q']):p['size']-target for p in nearest['probes']}
    chosen=[];diagnostics={}
    for mode,arm in [('Nearest',nearest),('Diverse',diverse)]:
        keys=[(p['slot'],p['q']) for p in arm['candidates']]
        expected=sel.nearest(errors) if mode=='Nearest' else sel.diverse(errors,squared)
        assert keys==expected
        chosen.append(set(keys))
        diagnostics[mode]=sel.coverage(errors,keys,squared)
    common=chosen[0]&chosen[1]
    assert common and (len(common)==14 or diagnostics['Nearest']['feasible_pool']>14)
    left={(c['slot'],c['q']):c for c in nearest['candidates']}
    for c in diverse['candidates']:
        k=c['slot'],c['q']
        if k in common:compatible(c,left[k])
    if len(common)==14:compatible(nearest['winner'],diverse['winner'])
    diagnostics['overlap']=len(common)
    return diagnostics
