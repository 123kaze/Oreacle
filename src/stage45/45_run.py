"""OneDC Stage 45, locked equal-budget Q8/Q14 x global/spatial, on Stage 42 sources."""
from pathlib import Path
import hashlib, importlib.util, json, os, shutil, sys, time, math, subprocess
from importlib.metadata import version
import torch
from PIL import Image
if not __debug__ or not torch.cuda.is_available():
    raise RuntimeError('Assertions and CUDA required')
torch.set_num_threads(1)
SRC=Path(__file__).resolve().parent
RUN=SRC.parent
ROOT=RUN.parent
OUT=RUN/'results'
PARENT=ROOT/'stage42-budget-v1-20261219'
SMOKE=ROOT/'stage45-budget-smoke-BnKI16fF'
prior='ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0'
smoke_sha='e9ef509e29c7820d6ed6dcabc1a2ff910b14cfcb30a6a3fa7c9338908e563998'
read=lambda path:json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path, obj):
    raw=(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    with path.open('xb') as f:f.write(raw)
    assert sha(path)==hashlib.sha256(raw).hexdigest()
    return sha(path)
lock=read(RUN/'parent42.json')
assert hashlib.sha256(json.dumps(lock,sort_keys=True,allow_nan=False).encode()).hexdigest()==prior
assert all(sha(SRC/name)==h for name,h in lock['code'].items())
assert sha(SRC/'45_codec.py')=='98c5cd722533b015f4c213dff0ec73ab606a66cd9a25fdd14296c6c967e3a21c'
assert sha(SMOKE/'complete.json')==smoke_sha
assert sha(SMOKE/'plan.json')==read(SMOKE/'complete.json')['plan']
assert sha(SRC/'smoke_reference.py')==read(SMOKE/'plan.json')['script_sha']
for name,h in read(SMOKE/'complete.json')['records'].items():assert sha(SMOKE/name/'record.json')==h
spec=importlib.util.spec_from_file_location('codec45',SRC/'45_codec.py');codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
b=codec.b
args=b.c.options(ROOT,OUT)
dirs={'1.8':args.checkpoint_dir,'2.9':ROOT/'lambda29-verified','4.6':ROOT/'lambda46-verified-gyE0Sy'}
assert list(dirs)==lock['rates']
assert b.lock_protocol(ROOT,RUN/'inputs',args,dirs)==lock
assert read(PARENT/'results/locked.json')==lock
assert codec.header.size==3 and len(b.SLOTS)==14 and len(lock['images'])==60
assert len({s['rgb_sha256'] for s in lock['images']})==60
assert len([p for p in (RUN/'inputs').glob('*/*.png') if not p.name.startswith('.')])==60
markers=['66f60ecb9b58dbcfc886535df51f24def8cedb3c21890b2f9ef98f529e292b42','81512ae4e06c7574df82e538c45c932401a9b600d5b2c94d9fd6000604034f37','5a5f2dd1edfabdf9cc3548694badc9b0449aa5655cec81897965e7d91d20218c']
for rate,h in zip(dirs,markers):
    folder=PARENT/'results'/rate
    assert sha(folder/'complete.json')==h
    assert read(folder/'complete.json')==dict(lock=prior,n=60,records=sorted(sha(f) for f in folder.glob('*/*/record.json')))
metrics=Path(os.environ['TORCH_HOME'])/'hub/checkpoints'
metric_hashes={k:sha(metrics/k) for k in ['LPIPS_v0.1_alex-df73285e.pth','alexnet-owt-7be5be79.pth','DISTS_weights-f5e65c96.pth','vgg16-397923af.pth']}
for name,digest in metric_hashes.items():assert digest.startswith(name.rsplit('-',1)[1][:8])
def tree_sha(directory):
    paths=sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.py','.so','.yaml'))
    assert paths
    return b.json_sha({str(p.relative_to(directory)):sha(p) for p in paths})
metric_tree=tree_sha(Path(args.iqa_packages)/'pyiqa')
source_tree=tree_sha(Path(args.repo)/'src')
programs={f.name:sha(f) for f in sorted(SRC.glob('*.py'))};programs['queue.sh']=sha(SRC/'queue.sh')
assert {'45_run.py','45_codec.py','45_audit.py','queue.sh'}<=set(programs)
protocol=dict(protocol='45-fp32-step-equal-budget-v1',parent42=prior,parent_marker_sha=markers,diagnostic41=smoke_sha,
    source_manifest_sha256=lock['source_manifest_sha256'],images=lock['images'],geometry='Original RGB8, no crop or resize; model padding only; bpp uses valid source pixels',rates=list(dirs),weights=lock['weights'],vae=lock['vae'],configs=lock['configs'],code=programs,upstream_source_tree=source_tree,metric_implementation_tree=metric_tree,metric_weights=metric_hashes,
    gpu=torch.cuda.get_device_name(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),cuda=torch.version.cuda,torch=str(torch.__version__),python=sys.version,versions={k:version(k) for k in ('torchvision','numpy','pillow','diffusers','accelerate')},pyiqa='0.1.7',cudnn=torch.backends.cudnn.version(),tf32=True,
    seed=231,template_sha256=lock['templates']['231'],bank_R=lock['bank_R'],sigma=lock['sigma'],arms=[[n,bits,list(slots)] for n,bits,slots in codec.arms],
    header='Native 0 allocation bytes; little-endian <hB; q signed [-2^bits,2^bits]; tag bits0..3 slot, bits4..5 zero, bit6 FP32-step protocol, bit7 Q14. Pre-shared bank and modified decoder.',
    precision='All four arms use FP32 exp2(offset+q/2^bits), normalized residual after native BF16 subtraction, FP32 division and dequantization multiply/add. Return to BF16 at entropy scales and recurrent prior boundaries; unchanged frozen BF16 network context. Not the historical Stage42 Q8.',
    order='Rotate G8,S8,G14,S14 left by (zero-based source index + rate index) modulo 4',
    budgets=dict(probes=210,replay_encodes=14,candidate_decodes=14,candidate_scores=14,extra_winner_audit=1),
    search='Global: 210 keys at slot 0. Spatial: 15 keys each at 0,3..15. Binary locate up to 15 probes within each slot; stop at exact target, fill center-out as smoke. Nearest 14 by (abs byte error,slot,abs q,q) without deduplication.',
    target='Native complete file. Keep all probes; only decoded candidates within inclusive +/-8B qualify. Minimize (LPIPS+DISTS+lambda*total_bpp,abs byte error,slot,abs q,q). Abort on missing feasible, no fallback.',
    timing='Native synchronized target encode + synchronized search (probes, step tensor copies, replay verification, candidate decode, scoring, selection, winner write); saved-stream independent decode audit, offline probe hashing and shared setup excluded.',
    primary='Spatial-Q14 minus Global-Q14 J. Average all 3 paired rates within source, then 30 per dataset, then equal-weight dataset mean. Negative favors spatial.',
    secondary='Spatial-Q8 minus Global-Q8, G14-G8, S14-S8, interaction (S14-G14)-(S8-G8); distinct FP32 maps, bodies, feasible probes and RGB8, time. BD-rate PCHIP and log-linear on shared distortion support only; mean of stratum percentages; resample all methods and rates jointly. Report invalid draws.',
    bootstrap='random.Random(42000), 10000 paired draws, sorted source names, BSDS500 then CLICMobile, 30 within each with replacement, two-sided 95% percentile, sorted zero-based floor(.025*n), floor(.975*n) valid draws.',
    scope='Same 60 sources as Stage42; a matched mechanism ablation, not a new held-out population. Two Stage41 smoke images excluded. No adaptive stopping or cherry-picking.')
lockfile=OUT/'locked.json'
mode=sys.argv[1]
if mode=='freeze':
    assert not list(OUT.iterdir()) and shutil.disk_usage(OUT).free>450*2**20
    print('LOCK',write(lockfile,protocol),'60 full RGB sources x 3 rates; 4 search arms; GPU',protocol['gpu'],flush=True)
    sys.exit(0)
assert mode in ['gate',*dirs] and read(lockfile)==protocol
identity=sha(lockfile)
assert sha(SRC/'45_run.py')==protocol['code']['45_run.py']
rate='1.8' if mode=='gate' else mode
if mode!='gate':
    gate=read(RUN/'gate/complete.json');assert gate['lock']==identity and gate['smoke']==smoke_sha
    assert sha(RUN/'gate/record.json')==gate['record']
    for previous in lock['rates'][:lock['rates'].index(rate)]:
        marker=read(OUT/previous/'complete.json');assert marker['lock']==identity and len(marker['records'])==60
print('LOAD',mode,'lambda',rate,'lock',identity,flush=True)
args.checkpoint_dir=dirs[rate]
prepared=b.prepare_model(args,lock,rate)
assert str(sys.modules['pyiqa'].__version__)==protocol['pyiqa']
assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32 and prepared[2].type=='cuda'
grid=b.templates(231,lock['sigma']);assert b.b.tensor_sha256(grid)==protocol['template_sha256'];codec.bank=grid.to(prepared[2]);del grid
assert args.checkpoint_lambda==args.rate_weight==float(rate)
@torch.no_grad()
def measure(s,inputs,folder,i,gate=False):
    started=codec.sync();path=inputs/s['dataset']/s['name']
    with Image.open(path) as im:assert im.mode=='RGB' and im.size==(s['width'],s['height']) and b.source_identity(im)==s['rgb_sha256']
    exp=b.bench.experiment(args,prepared,dict(s,path=str(path)),folder)
    native=b.bench.native_timing(exp,s['seed']);native.update(rgb8=b.rgb8_hash(exp.native_rgb),stream_sha=sha(folder/'native.bin'))
    stem=path.stem
    if gate:
        ref=read(SMOKE/stem/'record.json');assert s==ref['source'] and exp.native==(SMOKE/stem/'native.bin').read_bytes()
    else:
        old=PARENT/'results'/rate/s['dataset']/stem
        ref=read(old/'record.json');assert ref['source']==s and ref['lock']==prior
        historical=ref['methods']['Native'];assert historical['stream_sha256']==native['stream_sha'] and historical['rgb8_sha256']==native['rgb8']
    ix=0 if gate else (i+lock['rates'].index(rate))%4
    order=codec.arms[ix:]+codec.arms[:ix];rows={}
    for name,bits,slots in order:
        row=codec.search(exp,name,bits,slots);rows[name]=row
        row['info']['encode_sec']=native['encode_sec']+row['info']['search_sec']
        if gate:
            baseline=ref['methods'][name];assert row['probes']==baseline['probes']
            for k1,k2 in zip(row['candidates'],baseline['candidates'],strict=True):
                assert all(k1[k]==k2[k] for k in ('slot','q','body_sha','stream_sha','rgb8','actual_bytes','feasible'))
            assert row['winner']['stream_sha']==baseline['winner']['stream_sha'] and row['winner']['rgb8']==baseline['winner']['rgb8']
        print('ARM',mode,i+1,stem,name,'210+14/14','saved_decode=OK','%.2fs'%row['info']['search_sec'],flush=True)
    shared={}
    for family in ['Global','Spatial']:
        def points(bits):return {(x['slot'],x['q']*(1<<(14-bits))):(x['step_map'],x['body']) for x in rows[family+'-Q'+str(bits)]['probes']}
        lo,hi=points(8),points(14);keys=set(lo)&set(hi);assert keys and all(lo[k]==hi[k] for k in keys);shared[family]=len(keys)
    return dict(lock=identity,source=s,rate=rate,order=[a[0] for a in order],native=native,methods=rows,common_grid_checks=shared,wall_sec=codec.sync()-started)
if mode=='gate':
    inputs=ROOT/'stage41-confirm-v1-fFaBdL/inputs';assert sha(inputs/'sources.json')==b.STAGE41_SOURCES_SHA
    s=read(inputs/'sources.json')['images'][0];assert s['rgb_sha256'] not in {x['rgb_sha256'] for x in lock['images']}
    folder=RUN/'gate';folder.mkdir();row=measure(s,inputs,folder,0,True)
    record=write(folder/'record.json',row);write(folder/'complete.json',dict(lock=identity,smoke=smoke_sha,record=record));print('GATE OK: all four probe sequences, 56 candidate streams/RGB8 and 4 winners matched',flush=True)
else:
    dest=OUT/rate;dest.mkdir();records={}
    for i,s in enumerate(lock['images']):
        assert sha(lockfile)==identity and shutil.disk_usage(OUT).free>150*2**20
        stem=Path(s['name']).stem;folder=dest/s['dataset']/stem;folder.mkdir(parents=True)
        print('START',rate,f'{i+1}/60',stem,time.strftime('%Y-%m-%dT%H:%M:%S%z'),flush=True)
        row=measure(s,RUN/'inputs',folder,i);records[stem]=write(folder/'record.json',row)
        print('SAVED',rate,f'{i+1}/60',stem,'4/4 arms audited','%.1fs'%row['wall_sec'],time.strftime('%Y-%m-%dT%H:%M:%S%z'),flush=True)
    assert len(records)==60 and sha(lockfile)==identity
    write(dest/'complete.json',dict(lock=identity,rate=rate,records=records));print('RATE COMPLETE',rate,flush=True)
