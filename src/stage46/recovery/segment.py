"""One fixed, externally locked tail segment. Never write into the original failed run."""
from pathlib import Path
import hashlib,json,os,sys,datetime,shutil,subprocess
if not __debug__:raise RuntimeError('Assertions required')
D=Path(__file__).resolve().parent
P=D.parent/'stage46-q14-screen-v1-TbYEGnQn'
R=D/'results';S=D/'src';L=D/'segment.lock.json'
H='15d61dec237df059d963b0f183a659a9a356c2b9bba14df82caa3cd7cee777cd'
LOG='ffd15f72889af5a2e455887a06060f8c6d335e7cb83e5ecfd78e5360633365b2'
clock=lambda:datetime.datetime.now().astimezone().isoformat()
read=lambda f:json.loads(f.read_bytes())
def sha(f):
    assert f.is_file() and not f.is_symlink()
    with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def save(f,obj):
    with f.open('x') as out:json.dump(obj,out,indent=2,allow_nan=False)
    return sha(f)
def listing(root):
    return {str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file()}
assert P!=D and not R.is_symlink() and sha(R/'locked.json')==sha(P/'results/locked.json')==H
assert sha(P/'queue.log')==LOG and (P/'queue.exit').read_text().strip()=='1'
l=read(R/'locked.json');assert len(l['code'])==47 and all(sha(S/k)==v==sha(P/'src'/k) for k,v in l['code'].items());images=l['images'];rate='4.6'
assert l['rates']==['1.8','2.9',rate] and len(images)==60
assert [(x['name'],x['seed'],x['dataset']) for x in images[51:]]==[(f'CLICMobile_{i:02d}.png',42030+i,'CLICMobile') for i in range(21,30)]
folder=lambda i:R/rate/images[i]['dataset']/Path(images[i]['name']).stem
aborted=P/folder(51).relative_to(D)
assert not (aborted/'record.json').exists() and len(list(aborted.glob('*.bin')))==5
assert not (P/'results/complete.json').exists() and not (P/'results/4.6/complete.json').exists()
assert not any((P/folder(i).relative_to(D)).exists() for i in range(52,60))
assert len(list((P/'results').glob('*/*/*/record.json')))==171
assert sha(D.parent/'stage46-q113-diagnostic-3LKxq9IY/diagnostic.json')=='1140ff0db415e65da1f0571f07927f056a4799d591813385855e332dfe849b3d'
state='\nif mode==\'gate\':\n';runner=S/'46_run.py';audit=S/'46_audit.py';source=runner.read_text();assert source.count(state)==1
prefix=source.split(state)[0]+'\n';assert prefix.count('def measure(')==1 and 'row=measure(' not in prefix
assert prefix.rstrip().endswith('screening=screening,wall_sec=codec.sync()-started)')
def audit_api():
    text=audit.read_text();cut='\ngate_check()\nif len(sys.argv)==2';assert text.count(cut)==1
    scope={'__file__':str(audit)};exec(compile(text.split(cut)[0],str(audit),'exec'),scope);return scope

def audit_prior():
    mod=audit_api();mod['gate_check']()
    for t in l['rates'][:2]:mod['load'](t)
    for i,im in enumerate(images[:51]):
        d=folder(i);mod['verify'](d,read(d/'record.json'),im,rate,i)
    print('PRIOR AUDIT PASS: two gates, 60 + 60 + 51 retained; 855 final streams',flush=True)

def lock_data():
    partial=listing(aborted);assert len(partial)==6
    kept={}
    for key in ['src','inputs','gate','results']:
        for k,v in listing(P/key).items():
            p=Path(key)/k
            if (P/p).parent==aborted:continue
            kept[str(p)]=v
    kept['parent42.json']=sha(P/'parent42.json')
    assert all(sha(D/k)==v for k,v in kept.items())
    assert sum(k.startswith('results/') and k.endswith('/record.json') for k in kept)==171
    assert sum(k.startswith('results/') and k.endswith('.bin') for k in kept)==855
    return dict(protocol='46-tail9-recovery-v1',status='segmented recovery, not an uninterrupted Stage 46 run',
        scientific_lock=H,failed_run=P.name,original_exit=1,failed_log=LOG,original_failure='4.6 CLICMobile_21 GN q=113 RGB8 mismatch on nonwinner; no record written',
        historical_diagnosis_only='1140ff0db415e65da1f0571f07927f056a4799d591813385855e332dfe849b3d',
        retained=kept,retained_counts={'1.8':60,'2.9':60,'4.6':51},aborted_files_not_imported=partial,
        rule='Exactly one attempt in a new GPU process for 4.6 zero-based indices 51..59, preserving original global indices, seeds, method rotations, all four arms, scoring, timing, complete byte/rgb checks and all controls. No adaptive exclusions, fallback, tolerance change or repeated attempts. Require first recovered image to reproduce all 5 previously saved streams and the original offset array. Abort on any error. Different process may affect timings. Never use single-candidate diagnostics as results.',
        rate=rate,pending=[dict(index=i,source=images[i]) for i in range(51,60)],
        analysis='Exact frozen audit and inference on combined 60 x 3 only; final authoritative marker is segment.complete.json. Report failure and provenance. Original run remains failed.',
        driver={k:sha(D/k) for k in ['segment.py','segment.sh']},runner_setup_and_measure_sha=hashlib.sha256(prefix.encode()).hexdigest())

def clean_tail():
    assert all(not folder(i).exists() for i in range(51,60))
    assert not any(p.exists() for p in (R/rate/'complete.json',R/'complete.json',R/'summary.json',D/'segment.started.json',D/'segment.complete.json'))
    assert shutil.disk_usage(D).free>200*2**20

mode=sys.argv[1];assert mode in ('freeze','execute','finish')
if mode=='freeze':
    clean_tail();assert not L.exists();audit_prior();cfg=lock_data();cfg['frozen_at']=clock();digest=save(L,cfg)
    print('SEGMENT LOCK',digest,flush=True);sys.exit(0)
identity=sha(L);assert sys.argv[2]==identity
cfg=read(L);stamp=cfg.pop('frozen_at');assert cfg==lock_data()
started=D/'segment.started.json'
if mode=='execute':
    clean_tail();audit_prior();save(started,dict(segment_lock=identity,start=clock(),pid=os.getpid(),attempt=1))
    print('SEGMENT START',clock(),identity,'only 4.6 #52..60',flush=True)
    # The unmodified frozen runner prefix checks the model, images, historical gates,
    # code and environment, defines measure(), but never enters its full-run loop.
    sys.argv=[str(runner),rate];scope={'__file__':str(runner),'__name__':'__main__'}
    exec(compile(prefix,str(runner),'exec'),scope)
    assert scope['identity']==H and scope['protocol']==l and scope['RUN']==D and scope['rate']==rate
    verify=audit_api()['verify']
    for i in range(51,60):
        assert sha(L)==identity and sha(R/'locked.json')==H and shutil.disk_usage(D).free>150*2**20
        dest=folder(i);im=images[i];dest.mkdir(exist_ok=False)
        print('START',rate,i+1,im['name'],clock(),flush=True)
        row=scope['measure'](im,D/'inputs',dest,i)
        assert row['lock']==H and row['source']==im and row['rate']==rate
        row['recovery_segment']=identity
        verify(dest,row,im,rate,i)
        if i==51:
            assert listing(dest)==cfg['aborted_files_not_imported']
            bad=row['methods']['Global-Nearest']['candidates'][11]
            assert bad['q']==113 and bad['rgb8']=='37689d1fbb32397dd0fd27c6987e5fc31703a8781a333bbd3039ccff887fd55c'
            print('REPLAY PASS: failed image, q113 RGB8, all 5 old stream hashes and offsets exact',flush=True)
        save(dest/'record.json',row);print('SAVED',rate,f'{i+1}/60',im['name'],round(row['wall_sec'],2),clock(),flush=True)
    assert sha(L)==identity and cfg==lock_data()
    records={folder(i).name:sha(folder(i)/'record.json') for i in range(60)}
    assert len(records)==60
    save(R/rate/'complete.json',dict(lock=H,rate=rate,records=records,recovery_segment=identity,retained=51,recomputed=9))
    print('TAIL PASS: 9 new, 171 retained; combined analysis pending',flush=True)
else:
    assert read(started)['segment_lock']==identity and read(R/rate/'complete.json')['recovery_segment']==identity
    for i in range(60):
        row=read(folder(i)/'record.json');assert row.get('recovery_segment')==(identity if i>=51 else None)
    c=read(R/'complete.json');a=read(R/'summary.json');assert c['lock']==a['lock']==H and c['summary']==sha(R/'summary.json')
    assert c['rates']==a['rate_markers']=={t:sha(R/t/'complete.json') for t in l['rates']}
    assert c['verified']==a['verified_counts']==dict(records=180,searches=720,probe_encodes=151200,replay_encodes=10080,candidate_decodes=10080,winner_files_including_native=900)
    assert len(a['bd_rate'])==54 and len(a['comparisons'])==8
    out=dict(protocol=cfg['protocol'],status='segmented recovery, original queue exit 1',segment_lock=identity,scientific_lock=H,original_failure_log=LOG,retained=171,recomputed=9,attempt=1,start_marker=sha(started),combined_summary=c['summary'],combined_manifest=sha(R/'complete.json'),rate_markers=c['rates'],finished=clock())
    print('SEGMENT VERIFIED',save(D/'segment.complete.json',out),out,flush=True)
