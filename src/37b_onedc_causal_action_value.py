#!/usr/bin/env python3
"""Stage 37B. Fixed DIV2K crops, deployable hard-state probes and audited 3B labels.

Run collect (or smoke) first. Only 37b_onedc_policy.py may open Confirm16.
The proxy does not run synthesis and does not see candidate-specific matching.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch


def sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


banklib = sibling('banklib', '36b_onedc_structured_action_bank.py')
free, fit, base = banklib.free, banklib.fit, banklib.base
s35, s33, prior = banklib.s35, banklib.s33, banklib.s32b
clock, save = banklib._sync_time, banklib.s31.save_atomic
PROTOCOL = '37b-hard4-v2'
FIXED = (0, 6, 15, 8)
SEEDS = (231, 1231, 2231)
SPLIT_SEED = 37231
BANK_S = '0e84701035296592112f6571dbbf02db36c697d4b0d8893cdb1a55cc7c2ad56e'
HARD = ['y_mse', 'y_mae', 'y_rel_mse', 'hat_change', 'hat_energy', 'symbol_change',
        'symbol_abs', 'zero_fraction', 'index_mean', 'index_change', 'delta_rms',
        'delta_active', 'modeled_bpp', 'bits_std', 'escape_per_pixel', 'error_h',
        'error_delta', 'error_bits', 'bits_h', 'bits_delta']
SHARED = ['action_rms', 'action_abs', 'action_cube', 'action_tv'] + [
    f'{kind}_prior_{i}' for kind in ('signed', 'abs') for i in range(10)]


def read(path):
    return json.loads(path.read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def lock(path, spec):
    if path.exists():
        if read(path) != spec:
            raise RuntimeError(f'Frozen protocol changed: {path}')
    else:
        save(path, spec)


def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / '.run.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def options(root, output):
    bank_dir = root / 'stage36b-action-bank-1.8'
    cfg = read(bank_dir / 'config.json')
    paths = {key: Path(cfg[key]) for key in ('repo', 'unet_config', 'scheduler_config', 'vae',
             'checkpoint_dir', 'manifest', 'iqa_packages', 'teacher_bank_dir', 'stage31_plan')}
    if cfg['checkpoint_lambda'] != 1.8 or cfg['seed'] != 231:
        raise ValueError('Expected original Stage 36B config')
    return argparse.Namespace(**paths, bank_dir=bank_dir, output=output,
                              bank_manifest=bank_dir / 'banks/bank_manifest.json', seed=231,
                              rate_weight=1.8, checkpoint_lambda=1.8, byte_tolerance=8,
                              lpips_weight=1.0, dists_weight=1.0)


def assignments(args, splits):
    teacher_path = args.teacher_bank_dir / 'manifest.json'
    teacher = read(teacher_path)
    excluded = {r[0] for r in teacher['plan']}
    if teacher['role'] != 'train_only' or len(excluded) != 64 or teacher['n_samples'] != 64:
        raise ValueError('Invalid Stage 34 training plan')
    cfg = read(args.bank_dir / 'config.json')
    if (base.sha256(args.manifest) != cfg['fingerprints']['manifest_sha256'] or
            base.sha256(args.stage31_plan) != cfg['stage31_plan_sha256'] or
            base.sha256(args.bank_manifest) != cfg['bank_manifest_sha256'] or
            read(args.bank_manifest)['banks']['S']['sha256'] != BANK_S):
        raise ValueError('Unexpected development fingerprints')
    files = [teacher_path, args.stage31_plan, args.manifest, args.bank_manifest, args.bank_dir / 'config.json']
    for phase, n in ((1, 8), (2, 16)):
        path = args.bank_dir / f'phase{phase}_eval/bank_eval_raw.json'
        names = {r['image'] for r in read(path)['rows']}
        if len(names) != n:
            raise ValueError(f'Incomplete Phase {phase}')
        excluded |= names
        files.append(path)
    stage31 = {row[0] for row in read(args.stage31_plan)}
    pool = {r['name']: r for r in splits['train']}
    if set(pool) != stage31 or len(stage31) != 800 or not excluded <= stage31:
        raise ValueError('Inconsistent DIV2K source provenance')
    names = sorted(set(pool) - excluded)
    random.Random(SPLIT_SEED).shuffle(names)
    crops = []
    for idx, name in enumerate(names[:80]):
        seed = SPLIT_SEED + 1 + idx
        _, x, y = fit.choose_crops([pool[name]], 512, 1, seed)[0]
        crops.append(dict(name=name, x=int(x), y=int(y), crop_seed=seed))
    if len({r['name'] for r in crops}) != 80:
        raise ValueError('Need 80 disjoint new value-label assignments')
    return dict(protocol=PROTOCOL, train64=crops[:64], confirm16=crops[64:], seed=SPLIT_SEED,
                source_name_disjoint=True, excluded_names=sorted(excluded), stage31_overlap=80,
                note='Stage 31已经遍历800张DIV2K训练原图，因此只能称为新增价值标签图像，而不是整个模型完全未见图像。',
                bank_S=BANK_S, bank_R=read(args.bank_manifest)['banks']['R']['sha256'],
                inputs=[base.sha256(f) for f in files], shared_schema=SHARED, hard_schema=HARD,
                weights_manifest=cfg['fingerprints']['weights_manifest_sha256'],
                fixed=list(FIXED), seeds=list(SEEDS), weights=[1., 1., 1.8],
                collection_code=base.sha256(Path(__file__)),
                acceptance='CV chooses min mean safe4 J, then seconds. Confirm: paired J vs fixed upper CI < 0, retention >= .80, wall < full16.')


def plan(args, splits):
    spec = assignments(args, splits)
    if base.sha256(args.checkpoint_dir / 'weights_manifest.json') != spec['weights_manifest']:
        raise ValueError('Not the frozen 1.8 checkpoint')
    for key in ('R', 'S'):
        if base.sha256(args.bank_manifest.parent / f'bank_{key}.pt') != spec['bank_' + key]:
            raise ValueError(f'Wrong Bank {key}')
    return spec


def load_bank(args, prepared, key='S'):
    _, model, device, *_ = prepared
    return banklib.StructuredActionBank.load(key, args.bank_manifest, device=device,
        scale_min=float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11)))


def crop_exp(args, prepared, meta, out):
    splits, model, device, metrics, lut, _ = prepared
    row = next(r for r in splits['train'] if r['name'] == meta['name'])
    ref = fit.train_tensor((row, meta['x'], meta['y']), 512, device, set())
    start = clock(device)
    source = free.source_for(model, ref, meta['crop_seed'])
    exp = s33.CropExperiment(args, model, metrics, lut, ref, source, out, meta['name'])
    return exp, clock(device) - start


def analysis_input(exp):
    return getattr(exp, 'padded_ref', exp.ref)


def encode_probe(exp, bank, k, scale):
    # No candidate-specific search, synthesis or RGB metrics. Use the exact entropy path.
    alloc = s35.CausalPriorAllocation(exp.codec, exp.lut, bank.make_control(k), scale)
    h, w = exp.ref.shape[-2:]
    with patch.object(exp.codec.enc, 'forward', return_value=exp.source[1]), \
            alloc.attach(), exp.model.network_context_manager:
        body, _ = exp.codec.encode(analysis_input(exp), exp.source[0], w, h)
    return banklib.pack_3b(scale, k, body), alloc.prior.trace


def shared(exp, bank):
    p = prior.extract_stage33_priors(exp.model, exp.lut, analysis_input(exp), exp.source, verify_causal=True)
    h, z, mu, sigma = (p[key] for key in ('h', 'z', 'mu0', 'sigma0'))
    prob = s35.extract_prob_summary_6ch(mu, sigma, grid_hw=z.shape[-2:], scale_min=bank.scale_min)
    context = banklib.extract_shared_prior_features_10ch(h, z, prob)
    grid = torch.cat([bank.compute_grid8(k, h, z, mu0=mu, sigma0=sigma, prob6=prob)
                      for k in range(16)]).float()
    tv = sum(grid.diff(dim=d).abs().sum((1, 2, 3)) for d in (2, 3)) / grid[0].numel()
    stats = torch.stack([grid.square().mean((1, 2, 3)).sqrt(), grid.abs().mean((1, 2, 3)),
                         grid.pow(3).mean((1, 2, 3)), tv], dim=1)
    x = torch.cat([stats, (grid * context).mean((2, 3)), (grid.abs() * context).mean((2, 3))], 1)
    return x.cpu(), h.float(), sigma.float()


def hard_features(exp, trace, anchor, h, sigma):
    def flat(t, key):
        if len(t[key]) != 4:
            raise ValueError('Expected four causal parts')
        return torch.cat([x.flatten().float() for x in t[key]])
    y = exp.source[1][0].float()
    hat = trace['y_hat'].float()
    error = (hat - y).square()
    spatial_error = error.mean(1, keepdim=True)
    sym, idx = flat(trace, 'symbols'), flat(trace, 'indexes')
    d = trace['delta'].float().log2() - anchor['delta'].float().log2()
    bits, escapes = fit.spatial_symbol_cost(exp.codec.gaussian_encoder, trace)
    bits = torch.as_tensor(bits, dtype=torch.float32, device=y.device)
    n = exp.ref.shape[-2] * exp.ref.shape[-1]
    return torch.stack([error.mean(), (hat-y).abs().mean(), (error / sigma.square()).mean(),
                        (hat-anchor['y_hat'].float()).square().mean(), hat.square().mean(),
                        (sym != flat(anchor, 'symbols')).float().mean(), sym.abs().mean(),
                        (sym == 0).float().mean(), idx.mean(), (idx != flat(anchor, 'indexes')).float().mean(),
                        d.square().mean().sqrt(), (d != 0).float().mean(), bits.sum()/n,
                        bits.std(unbiased=False), bits.new_tensor(escapes/n), (spatial_error*h).mean(),
                        (spatial_error*d).mean(), (spatial_error*bits).mean(), (bits*h).mean(), (bits*d).mean()])


@torch.no_grad()
def features(exp, bank, modes=('s0', 'matched')):
    dev = exp.ref.device
    start = clock(dev)
    xs, h, sigma = shared(exp, bank)
    elapsed = {'shared': clock(dev) - start}
    inputs, scales = {'shared': xs}, {}
    for mode in modes:
        start = clock(dev)
        if mode == 'matched':
            scale, _, trials = banklib.rate.match_bytes(lambda s: encode_probe(exp, bank, 0, s)[:1], exp.target)
        elif mode == 's0':
            scale, trials = 0, 0
        else:
            raise ValueError(mode)
        mid = clock(dev)
        scales[mode] = dict(scale_q8=int(scale), trials=int(trials), baseline_sec=mid-start)
        rows = []
        for k in range(16):
            _, trace = encode_probe(exp, bank, k, scale)
            if k == 0:
                anchor = trace
            rows.append(hard_features(exp, trace, anchor, h, sigma))
        inputs[mode] = torch.stack(rows).cpu()
        elapsed[mode] = clock(dev) - start
    for key, x in inputs.items():
        if x.shape != (16, len(SHARED if key == 'shared' else HARD)) or not torch.isfinite(x).all():
            raise ValueError(f'Invalid {key} features')
    return inputs, scales, elapsed


def best(rows, slots):
    return min(slots, key=lambda k: (rows[k]['rd_stream_total'], k))


@torch.no_grad()
def measure(args, exp, bank, slots, label, independent):
    cache, rows = {}, {}
    for k in slots:
        name = f'{label}_{k:02}'
        row, _, data, _ = banklib.measure_bank_compact_3b(
            args, exp, bank, k, name, uniform_cache=cache, save_bin_path=exp.out / (name + '.bin'),
            run_independent_verify=independent, manifest_path=args.bank_manifest)
        if not row['roundtrip_exact'] or (independent and not row['independent_verified']):
            raise RuntimeError(f'Unverified {name}')
        row['stream_sha256'] = hashlib.sha256(data).hexdigest()
        rows[k] = banklib._attach_action_value_fields(row, rows.get(0, row), exp.native_row, args)
    return rows


def check_cache(folder, meta, fingerprint):
    record = read(folder / 'record.json')
    if record['meta'] != meta or record['lock'] != fingerprint or len(record['rows']) != 16:
        raise ValueError('Incompatible label cache')
    if base.sha256(folder / 'inputs.pt') != record['inputs_sha256']:
        raise ValueError('Changed inputs')
    for k, row in enumerate(record['rows']):
        if row['cand_idx'] != k or not row['independent_verified'] or \
                base.sha256(folder / f'full_{k:02}.bin') != row['stream_sha256']:
            raise ValueError('Changed or unverified stream')
    return record


@torch.no_grad()
def collect(args, prepared, bank, plan_data, smoke):
    out = args.output / 'train64'
    fingerprint = digest(plan_data)
    for i, meta in enumerate(plan_data['train64'][:1 if smoke else 64]):
        folder = out / Path(meta['name']).stem
        if (folder / 'record.json').exists():
            check_cache(folder, meta, fingerprint)
            continue
        start = clock(prepared[2])
        exp, common = crop_exp(args, prepared, meta, folder)
        inputs, scales, elapsed = features(exp, bank)
        banklib.s34.atomic_torch_save(inputs, folder / 'inputs.pt')
        rows = list(measure(args, exp, bank, range(16), 'full', True).values())
        if scales['matched']['scale_q8'] != rows[0]['scale_q8']:
            raise RuntimeError('Baseline scale mismatch')
        wall = clock(prepared[2]) - start
        record = dict(meta=meta, lock=fingerprint, native=exp.native_row, rows=rows,
                      inputs_sha256=base.sha256(folder / 'inputs.pt'), common_sec=common,
                      scales=scales, feature_sec=elapsed, wall_sec=wall)
        save(folder / 'record.json', record)
        print(f"[train {i+1}/64] {meta['name']} independent=16/16 elapsed={wall:.3f}s "
              f"native={exp.native_row['rd_stream_total']:.8f} full={min(r['rd_stream_total'] for r in rows):.8f} "
              f"features={elapsed}", flush=True)
        del exp
    if not smoke:
        lock(args.output / 'train_complete.json', dict(lock=fingerprint, count=64, confirm_read=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('smoke', 'collect'))
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--output', type=Path, required=True)
    cli = p.parse_args()
    args = options(cli.root, cli.output)
    with exclusive(args.output):
        if (args.output / 'frozen_policy.json').exists():
            raise RuntimeError('Training sealed')
        spec = plan(args, fit.read_splits(args.manifest))
        lock(args.output / 'frozen_split.json', spec)
        print(f'[37B] locked {digest(spec)}; train=64, sealed=16', flush=True)
        prepared = free.prepare(args)
        collect(args, prepared, load_bank(args, prepared), spec, cli.action == 'smoke')


if __name__ == '__main__':
    main()
