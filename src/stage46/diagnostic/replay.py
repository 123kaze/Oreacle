from pathlib import Path
import hashlib,sys,importlib.util,json,os,collections,datetime
D=Path(__file__).resolve().parent;root=D.parent;P=root/'stage46-q14-screen-v1-TbYEGnQn';S=P/'src';R=P/'results';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rd=lambda p:json.loads(p.read_bytes());H='15d61dec237df059d963b0f183a659a9a356c2b9bba14df82caa3cd7cee777cd';assert sha(R/'locked.json')==H and (P/'queue.exit').read_text().strip()=='1' and sha(P/'queue.log')=='ffd15f72889af5a2e455887a06060f8c6d335e7cb83e5ecfd78e5360633365b2';L=rd(R/'locked.json');assert all(sha(S/k)==v for k,v in L['code'].items());im=L['images'][51];assert im['name']=='CLICMobile_21.png';target='378cf7838e7f6ece58564cb149f8478a3c125e5db258b3767b8c6690f0018fae';baseline='37689d1fbb32397dd0fd27c6987e5fc31703a8781a333bbd3039ccff887fd55c';plan={'scope':'diagnosis only, never formal data','lock':H,'failed_queue':sha(P/'queue.log'),'diagnostic':sha(Path(__file__)),'source':im,'rate':'4.6','q':113,'slot':0,'observed45':baseline,'observed46':target,'fresh_process_decodes':6,'torch_determinism':'same settings as frozen run, no adjustments'}
with (D/'plan.json').open('x') as out:json.dump(plan,out,indent=2)
print('START',datetime.datetime.now().astimezone().isoformat(),sha(D/'plan.json'),flush=True)
import torch
assert torch.cuda.is_available() and torch.cuda.get_device_name()==L['gpu'] and str(torch.__version__)==L['torch'];torch.set_num_threads(1)
def load(name):
 spec=importlib.util.spec_from_file_location(name,S/(name+'.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
codec=load('46_codec');checks=load('46_checks');b=codec.b;ref,old=checks.reference(im,'4.6',False);cand=ref['methods']['Global-Q14']['candidates'][11];assert (cand['slot'],cand['q'],cand['rgb8'])==(0,113,baseline);assert cand!=ref['methods']['Global-Q14']['winner'];lock=rd(P/'parent42.json');args=b.c.options(root,D);dirs={'1.8':args.checkpoint_dir,'2.9':root/'lambda29-verified','4.6':root/'lambda46-verified-gyE0Sy'};assert b.lock_protocol(root,P/'inputs',args,dirs)==lock;args.checkpoint_dir=dirs['4.6'];prepared=b.prepare_model(args,lock,'4.6');assert args.rate_weight==4.6;grid=b.templates(231,lock['sigma']);assert b.b.tensor_sha256(grid)==L['template_sha256'];codec.bank=grid.to(prepared[2]);del grid
with torch.no_grad():
 folder=D/'only-q113';folder.mkdir();path=P/'inputs'/im['dataset']/im['name'];exp=b.bench.experiment(args,prepared,dict(im,path=str(path)),folder);native=b.bench.native_timing(exp,im['seed']);assert exp.native==(old/'native.bin').read_bytes() and b.rgb8_hash(exp.native_rgb)==ref['native']['rgb8'];a=codec.StepPrior(exp,0,113,14);body=exp.encode_body(a);stream=codec.header.pack(113,192)+body;assert len(stream)==cand['actual_bytes']==4516 and codec.h(stream)==cand['stream_sha'] and codec.h(body)==cand['body_sha'];print('Native exact, q=113 full candidate stream exact',codec.h(stream),flush=True)
 with (folder/'diagnostic-q113.bin').open('xb') as f:f.write(stream)
 rows=[];first=None;versions={}
 for i in range(6):
  rgb,trace=codec.decode(exp,stream);b.b.rate.verify_trace(a.trace,trace);sig=b.rgb8_hash(rgb);pixels=(b.c.free.rgb01(rgb)*255+.5).floor().to(torch.uint8).contiguous().cpu();assert codec.h(pixels.numpy().tobytes())==sig
  if first is None:first=pixels
  dx=(pixels.to(torch.int16)-first.to(torch.int16)).abs();report=exp.score(rgb,body,3);report.update(b.b.s32.stream_rd(exp.args,report));row=dict(index=i,rgb8=sig,vs_first_different_channels=int(torch.count_nonzero(dx)),vs_first_max_abs=int(dx.max()),delta_J_vs_stage45=report[b.J]-cand[b.J],matches45=sig==baseline,matches46=sig==target,metrics=report);rows.append(row);versions[sig]=versions.get(sig,0)+1;print(i,sig,'diff channels vs first',row['vs_first_different_channels'],'max',row['vs_first_max_abs'],'delta J vs Stage45',row['delta_J_vs_stage45'],flush=True);del rgb,trace,pixels,dx
 assert sha(R/'locked.json')==H and sha(P/'queue.log')==plan['failed_queue']
 with (D/'diagnostic.json').open('x') as f:json.dump(dict(plan=sha(D/'plan.json'),candidate=cand,rows=rows,versions=versions),f,indent=2,allow_nan=False)
 print('DIAGNOSIS ONLY',versions,sha(D/'diagnostic.json'),flush=True)
