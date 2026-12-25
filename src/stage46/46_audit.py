"""Read the complete locked Stage 46 archive. No model loads, no partial estimates."""
from pathlib import Path
import hashlib, json, math, sys, struct, random, statistics, importlib.util, collections
import numpy as np
if not __debug__:raise RuntimeError('Assertions required')
SRC=Path(__file__).resolve().parent; RUN=SRC.parent; OUT=RUN/'results'
read=lambda f:json.loads(f.read_text()); sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
lock=read(OUT/'locked.json');ident=sha(OUT/'locked.json');assert lock['protocol']=='46-q14-screen-v1'
assert all(sha(SRC/name)==h for name,h in lock['code'].items());assert sha(RUN/'inputs/sources.json')==lock['source_manifest_sha256']
rates=lock['rates'];arms=lock['arms'];names=[row[0] for row in arms];ds=['BSDS500','CLICMobile'];J='rd_stream_total'
assert rates==['1.8','2.9','4.6'] and names==['Global-Nearest','Spatial-Nearest','Global-Diverse','Spatial-Diverse']
images=lock['images'];assert images==read(RUN/'inputs/sources.json')['images'] and len(images)==60
units={d:sorted(s['name'] for s in images if s['dataset']==d) for d in ds};assert all(len(u)==30 for u in units.values())

spec=importlib.util.spec_from_file_location('checks46',SRC/'46_checks.py')
checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
assert lock['parent45']==checks.L45 and lock['parent45_complete']==checks.C45
assert images==checks.parent['images'] and lock['gate_sources']==checks.gates
assert arms==[[name,bits,list(slots)] for name,bits,slots in checks.sel.ARMS]

def check_score(a,total,n,t,extra,rate):
    assert total==a['actual_bytes']==a['header_bytes']+a['y_bytes']+a['z_bytes']
    assert a['byte_error']==total-t and a['allocation_header_bytes']==extra and a['header_bytes']==extra+a['native_header_bytes']
    assert a['width']*a['height']==n==a['valid_pixels'] and math.isclose(a['bpp'],8*total/n,rel_tol=1e-12,abs_tol=1e-12)
    assert math.isclose(a[J],a['lpips']+a['dists']+float(rate)*a['bpp'],abs_tol=1e-12,rel_tol=1e-12)

def verify(folder,r,s,rate,index,gate=False):
    assert r['source']==s and r['lock']==ident and r['rate']==rate
    a=r['native'];f=folder/'native.bin';n=s['width']*s['height'];t=f.stat().st_size
    assert sha(f)==a['stream_sha'];check_score(a,t,n,t,0,rate)
    rot=(index+rates.index(rate))%4;assert r['order']==names[rot:]+names[:rot] and set(r['methods'])==set(names)
    ref,reference_dir=checks.reference(s,rate,gate)
    assert f.read_bytes()==(reference_dir/'native.bin').read_bytes()
    if not gate:assert ref['native']['stream_sha']==a['stream_sha'] and ref['native']['rgb8']==a['rgb8']
    details={k:checks.verify_family(r['methods'],k,ref,folder,t) for k in ('Global','Spatial')}
    assert details==r['screening']
    row={'Native':a}
    for name,bits,slots in arms:
        m=r['methods'][name];w=m['winner'];info=m['info'];p=m['probes'];c=m['candidates'];f=folder/(name+'.bin')
        assert len(p)==len({(u['slot'],u['q']) for u in p})==info['probes']==210
        assert all(abs(u['q'])<=1<<bits and u['slot'] in slots for u in p)
        assert all(sum(u['slot']==k for u in p)==210//len(slots) for k in slots)
        assert len(c)==info['decodes']==info['replays']==14 and info['saved_tensor_audit'] and info['saved_rgb_audit']
        assert info['distinct_steps']==len({u['step_map'] for u in p}) and info['distinct_bodies']==len({u['body'] for u in p})
        assert info['feasible_probes']==sum(abs(u['size']-t)<=8 for u in p)
        family,mode=name.split('-')
        assert info['method']==name and 0<=info['screen_sec']<=info['search_sec']
        by_key={(u['slot'],u['q']):u for u in p}
        short=[by_key[v['slot'],v['q']] for v in c]
        if mode=='Nearest':assert short==sorted(p,key=lambda u:(abs(u['size']-t),u['slot'],abs(u['q']),u['q']))[:14]
        assert len({(u['slot'],u['q']) for u in short})==14
        for u,v in zip(short,c,strict=True):
            assert (u['slot'],u['q'],u['body'])==(v['slot'],v['q'],v['body_sha']) and v['roundtrip'] and v['feasible']==(abs(v['byte_error'])<=8)
            check_score(v,u['size'],n,t,3,rate)
        good=[v for v in c if v['feasible']];assert len(good)==info['feasible_decodes']>0 and info['distinct_feasible_rgb']==len({v['rgb8'] for v in good})
        assert min(good,key=lambda v:(v[J],abs(v['byte_error']),v['slot'],abs(v['q']),v['q']))==w
        raw=f.read_bytes();assert sha(f)==w['stream_sha'] and hashlib.sha256(raw[3:]).hexdigest()==w['body_sha'] and len(raw)==w['actual_bytes']
        assert struct.unpack_from('<hB',raw)==(w['q'],w['slot']+64+(128 if bits==14 else 0))
        assert info['encode_sec']==info['search_sec']+a['encode_sec']
        assert len(good)==min(14,info['feasible_probes'])
        assert details[family][mode]['feasible_pool']==info['feasible_probes']
        row[name]=dict(w,**info,**details[family][mode],overlap=details[family]['overlap'],probe_feasible_fraction=info['feasible_probes']/210,decoded_feasible_fraction=info['feasible_decodes']/14)
    return row

def gate_check():
    root=RUN/'gate';marker=read(root/'complete.json')
    assert marker['lock']==ident and marker['smoke']==checks.parent['diagnostic41'] and len(marker['records'])==2
    for i,im in enumerate(checks.gates):
        folder=root/Path(im['name']).stem;f=folder/'record.json'
        assert sha(f)==marker['records'][folder.name] and len(list(folder.glob('*.bin')))==5
        verify(folder,read(f),im,'1.8',i,gate=True)
    print('OFFLINE GATE PASS: two Stage41 sources, 8 arms, 112 candidate decodes, 10 files',flush=True)

def load(rate):
    folder=OUT/rate;marker=read(folder/'complete.json');assert marker['lock']==ident and marker['rate']==rate and len(marker['records'])==60
    assert len(list(folder.glob('*/*/record.json')))==60 and len(list(folder.glob('*/*/*.bin')))==300
    rows={}
    for index,s in enumerate(images):
        stem=Path(s['name']).stem;d=folder/s['dataset']/stem;f=d/'record.json'
        assert sha(f)==marker['records'][stem];rows[s['dataset'],s['name']]=verify(d,read(f),s,rate,index)
    assert len(rows)==60;print('OFFLINE AUDIT PASS',rate,'60 records, 300 winner streams, 3360 decoded candidates',flush=True);return rows
gate_check()
if len(sys.argv)==2 and sys.argv[1]=='gate':sys.exit(0)
if len(sys.argv)==2:
    assert sys.argv[1] in rates;load(sys.argv[1]);sys.exit(0)
assert len(sys.argv)==1
R={rate:load(rate) for rate in rates};keys=['bpp','lpips','dists',J,'psnr_db','ms_ssim','encode_sec'];methods=['Native']+names
x=np.array([[[[[R[rate][d,n][m][k] for k in keys] for m in methods] for rate in rates] for n in units[d]] for d in ds],dtype=np.float64)
assert x.shape==(2,30,3,5,7) and np.isfinite(x).all()
result=dict(lock=ident,verified_counts={'records':180,'searches':720,'probe_encodes':151200,'replay_encodes':10080,'candidate_decodes':10080,'winner_files_including_native':900},rate_markers={r:sha(OUT/r/'complete.json') for r in rates},points=[],comparisons={},bd_rate=[])
for rate in rates:
    for d in ds:
        for m in methods:
            vals=[R[rate][d,n][m] for n in units[d]]
            additional=[] if m=='Native' else ['search_sec','decoder_audit_sec','distinct_steps','distinct_bodies','feasible_probes','probe_feasible_fraction','feasible_decodes','decoded_feasible_fraction','distinct_feasible_rgb','byte_error','peak_search_mib','screen_sec','field_span','selected_slots','q_span','overlap','cover_radius','mean_gap']
            result['points'].append(dict(rate=rate,dataset=d,method=m,means={k:statistics.mean(v[k] for v in vals) for k in keys+additional}))
result['screening']=[]
for family in ('Global','Spatial'):
    for subset in ds+['macro']:
        part=[v for t in rates for (d,n),v in R[t].items() if subset in (d,'macro')]
        gn,gd=family+'-Nearest',family+'-Diverse'
        def count(test):return sum(int(test(v[gn],v[gd])) for v in part)
        result['screening'].append(dict(family=family,dataset=subset,n=len(part),
            at_most_14=count(lambda a,b:a['feasible_probes']<=14),
            changed_set=count(lambda a,b:a['overlap']!=14),
            smaller_radius=count(lambda a,b:b['cover_radius']<a['cover_radius']),
            larger_span=count(lambda a,b:b['field_span']>a['field_span']),
            improved=count(lambda a,b:b[J]<a[J]),tied=count(lambda a,b:b[J]==a[J]),
            mean_selected_overlap=statistics.mean(v[gd]['overlap'] for v in part)))
rng=random.Random(42000);weights=np.zeros((10000,2,30),dtype=np.int32)
for draw in range(10000):
    for i in range(2):
        for _ in range(30):weights[draw,i,rng.randrange(30)]+=1

def summary(y,values):
    valid=np.sort(values[np.isfinite(values)]);n=len(valid)
    return dict(mean=float(y) if math.isfinite(y) else None,valid=n,invalid=len(values)-n,ci95=[float(valid[int(.025*n)]),float(valid[int(.975*n)])] if n else None)
# Axis order: Native, GN, SN, GD, SD. Negative primary favors original Spatial.
for key,contrast in [('primary_SN_GD',[0,0,1,-1,0]), ('SD_GD',[0,0,0,-1,1]),
                     ('SN_GN',[0,-1,1,0,0]), ('GD_GN',[0,-1,0,1,0]), ('SD_SN',[0,0,-1,0,1]),
                     ('interaction',[0,1,-1,-1,1]), ('spatial_main',[0,-0.5,0.5,-0.5,0.5]),
                     ('diverse_main',[0,-0.5,-0.5,0.5,0.5])]:
    diff=x[:,:,:,:,3]@np.array(contrast);per=diff.mean(axis=2);boot=np.einsum('bdn,dn->bd',weights,per)/30
    stats={}
    for i,d in enumerate(ds+['macro']):
        vals,work,draws=(per[i],diff[i],boot[:,i]) if i<2 else (per,diff,boot.mean(1))
        stats[d]=dict(summary(vals.mean(),draws),source_wins=int((vals<0).sum()),ties=int((vals==0).sum()),workpoint_wins=int((work<0).sum()))
    result['comparisons'][key]=stats
spec=importlib.util.spec_from_file_location('bd',SRC/'38_onedc_protocol.py');bd=importlib.util.module_from_spec(spec);spec.loader.exec_module(bd)
means=x.mean(axis=1);boot=np.einsum('bdn,dnrmk->bdrmk',weights,x[:,:,:,:,:3])/30
for test,ref in [(2,3),(4,3),(2,1),(3,1),(4,2),(4,0),(3,0),(2,0),(1,0)]:
    for k in (1,2):
        def estimate(a):
            refcurve,testcurve=[[(r[j,0],r[j,k]) for r in a] for j in (ref,test)]
            z=bd.bd_rate(refcurve,testcurve);return [z['pchip_pct'],z['log_linear_pct']] if z['valid'] else [np.nan,np.nan]
        point=np.array([estimate(a) for a in means]);draws=np.array([[estimate(a) for a in draw] for draw in boot]);
        for i,d in enumerate(ds+['macro']):
            v,sample=(point[i],draws[:,i]) if i<2 else (point.mean(0),draws.mean(1))
            result['bd_rate'].append(dict(method=methods[test],reference=methods[ref],metric=keys[k],dataset=d,pchip=summary(v[0],sample[:,0]),log_linear=summary(v[1],sample[:,1])))
assert sha(OUT/'locked.json')==ident and all(sha(SRC/name)==h for name,h in lock['code'].items())
old=read(checks.OLD/'summary.json')['comparisons']['primary_S14_G14']
for part in ds+['macro']:
    current=result['comparisons']['SN_GN'][part]
    for k in ('source_wins','ties','workpoint_wins','valid','invalid'):assert current[k]==old[part][k]
    assert np.allclose([current['mean'],*current['ci95']],[old[part]['mean'],*old[part]['ci95']],rtol=0,atol=1e-10)
assert len(result['points'])==30 and len(result['bd_rate'])==54 and len(result['comparisons'])==8
with (OUT/'summary.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
with (OUT/'complete.json').open('x') as f:json.dump(dict(lock=ident,summary=sha(OUT/'summary.json'),rates=result['rate_markers'],verified=result['verified_counts']),f,indent=2)
print('FINAL VERIFIED',sha(OUT/'complete.json'),result['comparisons']['primary_SN_GD'],flush=True)
