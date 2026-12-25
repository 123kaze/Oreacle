"""OneDC Stage 46. Q14 Nearest vs Diverse. Unchanged Stage 45 StepPrior and probe loops.
Extracted from the passing two-source smoke; no frozen Stage 42 helper modified.
"""
from pathlib import Path
import hashlib,importlib.util,json,struct,sys,torch
from contextlib import contextmanager
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('budget',here/'42_onedc_budget_matched.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
bank=None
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
import time, math
J=b.J
import numpy as np
sel_spec=importlib.util.spec_from_file_location('selection46',here/'46_selection.py')
sel=importlib.util.module_from_spec(sel_spec);sel_spec.loader.exec_module(sel)
assert tuple(b.SLOTS)==sel.SLOTS
arms=sel.ARMS
def h(data):return hashlib.sha256(data).hexdigest()
def sync():torch.cuda.synchronize();return time.perf_counter()
def decode(exp,raw):
 q,tag=header.unpack_from(raw);slot=tag&15;bits=14 if tag&128 else 8
 assert tag&112==64 and slot in b.SLOTS and abs(q)<=1<<bits
 a=StepPrior(exp,slot,q,bits)
 with a.attach():rgb=exp.model.decode(stream=raw[3:])
 return rgb,a.trace

def search(exp,method,bits,slots):
 assert (method,bits,slots) in arms and bits==14
 use_fps=method.endswith('-Diverse')
 offsets={}
 torch.cuda.reset_peak_memory_stats();start=sync();target=exp.target;probes={};deltas={};quota=210//len(slots);M=1<<bits
 def encode(slot,q,replay=False):
  assert slot in slots and -M<=q<=M
  if not replay:assert (slot,q) not in probes
  a=StepPrior(exp,slot,q,bits);body=exp.encode_body(a);stream=header.pack(q,slot|64|(128 if bits==14 else 0))+body
  if slot==0 and q==0:assert body==exp.native
  if replay:
   assert torch.equal(deltas[slot,q], a.trace['delta'])
   return stream,a.trace
  if slot not in offsets and use_fps and len(slots)>1:
   assert q==0 and a.trace['proxy'].dtype==torch.float32
   offsets[slot]=a.trace['proxy'].detach().clone()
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
 screen_start=sync()
 errors={k:len(v)-target for k,v in probes.items()}
 fields=None
 if use_fps:
  if len(slots)>1:
   fields=torch.stack([offsets[k][0,0] for k in slots]).contiguous().cpu().numpy()
  squared=sel.distances(slots,fields)
  selected=sel.diverse(errors,squared)
 else:
  selected=sel.nearest(errors)
 screen_sec=sync()-screen_start
 assert len(set(selected))==14
 candidates=[]
 winning_key=None;winning_tensor=None
 for slot,q in selected:
  raw,t=encode(slot,q,True);assert raw==probes[slot,q]
  rgb,trace=decode(exp,raw);b.b.rate.verify_trace(t,trace);assert torch.isfinite(rgb).all()
  r=exp.score(rgb,raw[3:],3);r.update(b.b.s32.stream_rd(exp.args,r));assert r['actual_bytes']==len(raw) and r['byte_error']==len(raw)-target and r['allocation_header_bytes']==3 and math.isclose(r[J],r['lpips']+r['dists']+exp.args.rate_weight*r['bpp'],abs_tol=1e-12)
  r.update(slot=slot,q=q,feasible=abs(r['byte_error'])<=8,rgb8=b.rgb8_hash(rgb),body_sha=h(raw[3:]),stream_sha=h(raw),roundtrip=True);candidates.append(r)
  key=(r[J],abs(r['byte_error']),slot,abs(q),q)
  if r['feasible'] and (winning_key is None or key<winning_key):
   winning_key=key;winning_tensor=rgb.detach().clone()
  if (slot,q)==(0,0):assert torch.equal(rgb,exp.native_rgb)
  del t,trace,rgb
 assert len(candidates)==14
 good=[r for r in candidates if r['feasible']];assert good
 best=min(good,key=lambda r:(r[J],abs(r['byte_error']),r['slot'],abs(r['q']),r['q']));path=exp.out/(method+'.bin')
 with path.open('xb') as f:f.write(probes[best['slot'],best['q']])
 elapsed=sync()-start;peak=torch.cuda.max_memory_allocated()/2**20
 before=sync();raw=path.read_bytes();audit,tr=decode(exp,raw);audit_sec=sync()-before
 assert raw==probes[best['slot'],best['q']] and h(raw)==best['stream_sha'] and b.rgb8_hash(audit)==best['rgb8'] and torch.equal(audit,winning_tensor)
 assert torch.equal(tr['delta'],deltas[best['slot'],best['q']])
 del audit,tr,winning_tensor
 dm={k:h(t.contiguous().cpu().numpy().tobytes()) for k,t in deltas.items()};probe_rows=[dict(slot=k[0],q=k[1],size=len(v),step_map=dm[k],body=h(v[3:])) for k,v in probes.items()]
 info=dict(method=method,probes=len(probes),replays=len(candidates),decodes=len(candidates),distinct_steps=len(set(dm.values())),distinct_bodies=len({x['body'] for x in probe_rows}),feasible_probes=sum(abs(len(r)-target)<=8 for r in probes.values()),feasible_decodes=len(good),distinct_feasible_rgb=len({r['rgb8'] for r in good}),winner_delta_bytes=best['byte_error'],winner_slot=best['slot'],winner_q=best['q'],search_sec=elapsed,peak_search_mib=peak,decoder_audit_sec=audit_sec,saved_rgb_audit=True,saved_tensor_audit=True)
 info['screen_sec']=screen_sec
 if fields is not None:
  # Audit-only evidence. Neither saving nor the verification below is timed as screening.
  for slot in slots:
   for key in [k for k in probes if k[0]==slot]:
    assert torch.equal(torch.exp2(offsets[slot]+key[1]/16384.0),deltas[key])
  path=exp.out/'spatial_offsets.npy'
  with path.open('xb') as fd:np.save(fd,fields,allow_pickle=False)
  info['offsets_sha']=h(path.read_bytes())
 return dict(info=info,probes=probe_rows,candidates=candidates,winner=best)
