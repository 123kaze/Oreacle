"""Feasibility only: prior Stage 41 first two sources, no method selection or J comparison."""
from pathlib import Path
import hashlib,importlib.util,json,struct,sys,torch
from PIL import Image
from unittest.mock import patch
from contextlib import contextmanager
out=Path(__file__).resolve().parent;root=out.parent;parent=root/'stage42-budget-v1-20261219';smoke=root/'stage41-confirm-v1-fFaBdL'
read=lambda p:json.loads(p.read_text()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(parent/'results/locked.json');assert hashlib.sha256(json.dumps(lock,sort_keys=True,allow_nan=False).encode()).hexdigest()=='ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0';assert all(sha(parent/'src'/k)==v for k,v in lock['code'].items());torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('budget',parent/'src/42_onedc_budget_matched.py'); b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
args=b.c.options(root,out);dirs={'1.8':args.checkpoint_dir,'2.9':root/'lambda29-verified','4.6':root/'lambda46-verified-gyE0Sy'}
assert b.lock_protocol(root,parent/'inputs',args,dirs)==lock
assert sha(smoke/'inputs/sources.json')==b.STAGE41_SOURCES_SHA
sources=read(smoke/'inputs/sources.json')['images'][::30];assert len(sources)==2 and not ({s['rgb_sha256'] for s in sources}&{s['rgb_sha256'] for s in lock['images']})
sp=b.b.s35.spatial
class StepPrior(sp.SpatialPrior):
 def __init__(self,exp,slot,q,bits):
  super().__init__(exp.codec,sp.Step('uniform',0,0),exp.lut);self.slot=slot;self.q=q;self.bits=bits
 def apply(self,params,adaptors,prior,reduction,*,y=None,write=False):
  assert (y is None) != write
  codec=self.codec;scales,means,context,masks=sp.setup(codec,params,reduction,params.dtype)
  assert scales.dtype==means.dtype==torch.bfloat16
  if self.slot:
   grid=b.b.resize_centered_grid(bank[self.slot-3],self.z.shape[-2:]);offset=b.b.s32.expand8(grid,params.shape[-2:]).float()
  else:offset=torch.zeros((params.shape[0],1,*params.shape[-2:]),device=params.device)
  delta=torch.exp2(offset+self.q/(1<<self.bits));assert delta.dtype==torch.float32
  sy=[];sc=[];recovered=None
  for i,mask in enumerate(masks):
   if i:scales,means=sp.contextual_prediction(prior,adaptors[i-1],recovered,context)
   mean_part=means*mask
   # Preserve the frozen BF16 entropy-model boundary and the Native residual convention.
   packed=codec.combine_for_writing(((scales*mask).float()/delta).to(scales.dtype));sc.append(packed)
   if y is not None:
    quant=codec.quant(((y-mean_part)*mask).float()/delta);vals=codec.combine_for_writing(quant)
   else:
    vals=codec.gaussian_encoder.decode_stream(packed,torch.float32,means.device);quant=torch.cat((vals,)*4,dim=1)*mask
   sy.append(vals);current=(quant.float()*delta+mean_part.float()).to(means.dtype);recovered=current if recovered is None else recovered+current
  self.trace=dict(delta=delta,y_hat=recovered,proxy=offset,symbols=sy,indexes=[codec.gaussian_encoder.build_indexes(a) for a in sc]);return (*sy,*sc,recovered) if write else recovered
 @contextmanager
 def attach(self):
  hook=self.codec.hyper_dec.register_forward_hook(lambda m,inps,z:setattr(self,'z',z[1].detach()))
  try:
   with super().attach():yield self
  finally:hook.remove()
header=struct.Struct('<hB')
# Fixed diagnostic, not Stage 45 confirmation. Stage 41 only, one lambda.
import time, math
J=b.J
arms=[('Global-Q8',8,(0,)),('Spatial-Q8',8,b.SLOTS),('Global-Q14',14,(0,)),('Spatial-Q14',14,b.SLOTS)]
plan=dict(scope='Stage41 diagnostics only, no inferential or generalization claims',rate='1.8',sources=sources,bank_seed=231,script_sha=sha(Path(__file__)),parent_lock=b.json_sha(lock),gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,header='<hB signed q, bits 0..3 slot, bit 6 FP32-step protocol, bit 7 Q14, bits 4..5 zero',arithmetic='FP32 step, promotion after native residual subtraction, FP32 division and multiply-add, BF16 restored for entropy scale and prior update. No change to network weights.',arms=arms,slots='15 probes per spatial slot, global 210; binary then center-out within slot; stop binary after at most 15 probes; global nearest 14 by bytes per method; original winner criterion',tolerance=8)
with (out/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
lock_id=sha(out/'plan.json')
def h(data):return hashlib.sha256(data).hexdigest()
def sync():torch.cuda.synchronize();return time.perf_counter()
def decode(exp,raw):
 q,tag=header.unpack_from(raw);slot=tag&15;bits=14 if tag&128 else 8
 assert tag&112==64 and slot in b.SLOTS and abs(q)<=1<<bits
 a=StepPrior(exp,slot,q,bits)
 with a.attach():rgb=exp.model.decode(stream=raw[3:])
 return rgb,a.trace

def search(exp,method,bits,slots):
 start=sync();target=exp.target;probes={};deltas={};quota=210//len(slots);M=1<<bits
 def encode(slot,q,replay=False):
  assert slot in slots and -M<=q<=M
  if not replay:assert (slot,q) not in probes
  a=StepPrior(exp,slot,q,bits);body=exp.encode_body(a);stream=header.pack(q,slot|64|(128 if bits==14 else 0))+body
  if slot==0 and q==0:assert body==exp.native
  if replay:return stream,a.trace
  probes[slot,q]=stream;deltas[slot,q]=a.trace['delta'].detach().clone();return len(stream)
 for slot in slots:
  low=-M;high=M;seen=[]
  while low<=high and len(seen)<15:
   q=(low+high)//2;size=encode(slot,q);seen.append(q)
   if size==target:break
   if size>target:low=q+1
   else:high=q-1
  center=min(seen,key=lambda k:(abs(len(probes[slot,k])-target),abs(k),k))
  for dist in range(1,2*M+1):
   if len(seen)==quota:break
   for q in sorted((center-dist,center+dist),key=lambda q:(abs(q),q)):
    if len(seen)==quota:break
    if -M<=q<=M and (slot,q) not in probes:encode(slot,q);seen.append(q)
  assert len(seen)==quota
 assert len(probes)==210
 selected=sorted(probes,key=lambda k:(abs(len(probes[k])-target),k[0],abs(k[1]),k[1]))[:14];candidates=[]
 for slot,q in selected:
  raw,t=encode(slot,q,True);assert raw==probes[slot,q]
  rgb,trace=decode(exp,raw);b.b.rate.verify_trace(t,trace);assert torch.isfinite(rgb).all()
  r=exp.score(rgb,raw[3:],3);r.update(b.b.s32.stream_rd(exp.args,r));assert r['actual_bytes']==len(raw) and r['byte_error']==len(raw)-target and r['allocation_header_bytes']==3 and math.isclose(r[J],r['lpips']+r['dists']+1.8*r['bpp'],abs_tol=1e-12)
  r.update(slot=slot,q=q,feasible=abs(r['byte_error'])<=8,rgb8=b.rgb8_hash(rgb),body_sha=h(raw[3:]),stream_sha=h(raw),roundtrip=True);candidates.append(r);del t,trace,rgb
 assert len(candidates)==14
 good=[r for r in candidates if r['feasible']];assert good
 best=min(good,key=lambda r:(r[J],abs(r['byte_error']),r['slot'],abs(r['q']),r['q']));path=exp.out/(method+'.bin')
 with path.open('xb') as f:f.write(probes[best['slot'],best['q']])
 elapsed=sync()-start;raw=path.read_bytes();assert h(raw)==best['stream_sha'];audit,tr=decode(exp,raw);assert b.rgb8_hash(audit)==best['rgb8']
 dm={k:h(t.contiguous().cpu().numpy().tobytes()) for k,t in deltas.items()};probe_rows=[dict(slot=k[0],q=k[1],size=len(v),step_map=dm[k],body=h(v[3:])) for k,v in probes.items()]
 info=dict(method=method,probes=len(probes),replays=len(candidates),decodes=len(candidates),distinct_steps=len(set(dm.values())),distinct_bodies=len({x['body'] for x in probe_rows}),feasible_probes=sum(abs(len(r)-target)<=8 for r in probes.values()),feasible_decodes=len(good),distinct_feasible_rgb=len({r['rgb8'] for r in good}),winner_delta_bytes=best['byte_error'],winner_slot=best['slot'],winner_q=best['q'],search_seconds_with_diagnostics=round(elapsed,3),saved_rgb_audit=True)
 print('CHECK',exp.name,info,flush=True);return dict(info=info,probes=probe_rows,candidates=candidates,winner=best)
with torch.no_grad():
 prepared=b.prepare_model(args,lock,'1.8');bank=b.templates(231,lock['sigma']).to(prepared[2]);checks={}
 for i,s in enumerate(sources):
  stem=Path(s['name']).stem;path=smoke/'inputs'/s['dataset']/s['name'];folder=out/stem;folder.mkdir()
  with Image.open(path) as im:assert b.source_identity(im)==s['rgb_sha256'] and im.size==(s['width'],s['height'])
  exp=b.bench.experiment(args,prepared,dict(s,path=str(path)),folder);assert exp.native==(smoke/'results/1.8'/s['dataset']/stem/'native.bin').read_bytes();print('CHECK',stem,'Native',exp.target,flush=True)
  rows={a[0]:search(exp,*a) for a in (arms if i==0 else arms[::-1])}
  for family in ('Global','Spatial'):
   coarse={(a['slot'],a['q']*64):(a['step_map'],a['body']) for a in rows[family+'-Q8']['probes']};fine={(a['slot'],a['q']):(a['step_map'],a['body']) for a in rows[family+'-Q14']['probes']};keys=set(coarse)&set(fine);assert keys and all(coarse[k]==fine[k] for k in keys);print('CHECK',stem,family,len(keys),'shared points bit-exact')
  dest=folder/'record.json'
  with dest.open('x') as f:json.dump(dict(plan=lock_id,source=s,methods=rows,native=exp.native_row),f,indent=2,allow_nan=False)
  checks[stem]=sha(dest);del exp
 assert len(checks)==2
 with (out/'complete.json').open('x') as f:json.dump(dict(plan=lock_id,records=checks),f,indent=2)
 print('CHECK complete diagnostic only')
