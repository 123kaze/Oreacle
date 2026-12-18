#!/usr/bin/env python3
"""Stage 37B: train-only OOF selection, immutable ensemble, one confirm pass."""
import argparse
import importlib.util
from pathlib import Path
from statistics import mean
import time

import torch
from torch import nn
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('collector', Path(__file__).with_name('37b_onedc_causal_action_value.py'))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
RD = 'rd_stream_total'
LEARNERS = ('shared', 's0', 'matched')
EPOCHS = 60
FOLDS = 8


def matrix(inputs, mode):
    # This allowlist is also the sole input to deployment. No metadata or label columns.
    x = inputs['shared']
    if mode != 'shared':
        x = torch.cat((x, inputs[mode]), dim=-1)
    return x - x[..., :1, :]


def physical(inputs, mode, rate_weight=1.8):
    x = inputs[mode]
    cost = x[..., c.HARD.index('y_mse')] + rate_weight * x[..., c.HARD.index('modeled_bpp')]
    return cost[..., :1] - cost


def network(d):
    return nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


def fit_one(x, y, seed):
    # A batch is a set of complete source images. No slot lookup, no candidate shuffle.
    torch.manual_seed(seed)
    rms = x.square().mean((0, 1)).sqrt().clamp_min(1e-8)
    norm = (x / rms).clamp(-10, 10)
    scale = y.square().mean().sqrt().clamp_min(1e-8)
    target = y / scale
    net = network(x.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    i, j = torch.triu_indices(16, 16, 1)
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(y)).split(16):
            raw = net(norm[ids]).squeeze(-1)
            pred = raw - raw[:, :1]
            truth = target[ids]
            diff = y[ids, :][:, i] - y[ids, :][:, j]
            mask = diff.abs() > 1e-6
            rank = F.softplus(-diff.sign() * (pred[:, i] - pred[:, j]) / .5)
            loss = F.smooth_l1_loss(pred, truth) + .5 * (rank * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        scheduler.step()
    return {'seed': seed, 'weights': net.state_dict(), 'rms': rms, 'scale': scale}


def restore(states):
    nets = []
    for state in states:
        net = network(len(state['rms']))
        net.load_state_dict(state['weights'], strict=True)
        nets.append((net.eval().requires_grad_(False), state['rms'], state['scale']))
    return nets


@torch.no_grad()
def predict(x, nets):
    scores = []
    for net, rms, scale in nets:
        raw = net((x / rms).clamp(-10, 10)).squeeze(-1)
        scores.append((raw - raw[..., :1]) * scale)
    scores = torch.stack(scores)
    if not torch.isfinite(scores).all() or torch.count_nonzero(scores[..., 0]):
        raise ValueError('Invalid value prediction')
    return scores


def safe(scores):
    return [0] + sorted(range(1, 16), key=lambda k: (-float(scores[k]), k))[:3]


def paired(left, right):
    if len(left) != len(right) or not left:
        raise ValueError('Unpaired records')
    diff = torch.tensor(left, dtype=torch.double) - torch.tensor(right, dtype=torch.double)
    n = len(diff)
    idx = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(37900))
    ci = diff[idx].mean(1).quantile(torch.tensor([.025, .975], dtype=torch.double))
    return dict(delta=float(diff.mean()), ci95=ci.tolist(), n=n, wins=int((diff < -1e-12).sum()),
                losses=int((diff > 1e-12).sum()), paired_resamples=len(idx))


def summary(records):
    native = [r['native'][RD] for r in records]
    def vals(method, key=RD):
        return [r['methods'][method][key] for r in records]
    full, fixed = vals('full'), vals('fixed')
    gain = mean(native) - mean(full)
    result = {}
    for name in records[0]['methods']:
        rd = vals(name)
        result[name] = dict(n=len(records), mean_rd=mean(rd), native_gain=mean(native)-mean(rd),
                            retention=(mean(native)-mean(rd))/gain if gain > 1e-9 else None,
                            regret=mean(rd)-mean(full), vs_full=paired(rd, full),
                            vs_fixed=paired(rd, fixed), vs_native=paired(rd, native),
                            mean_sec=mean(vals(name, 'seconds')),
                            time_vs_fixed=paired(vals(name, 'seconds'), vals('fixed', 'seconds')),
                            time_vs_full=paired(vals(name, 'seconds'), vals('full', 'seconds')))
    return result


def replay(record, scores, mode, predict_sec=0.):
    slots = list(range(16)) if mode == 'full' else list(c.FIXED) if mode == 'fixed' else safe(scores)
    k = c.best(record['rows'], slots)
    proxy = 0.
    if mode not in ('fixed', 'full'):
        proxy = record['feature_sec']['shared']
        if mode != 'shared':
            proxy += record['feature_sec'][mode]
    search = sum(record['rows'][j]['cand_search_wall_sec'] for j in slots)
    return {RD: record['rows'][k][RD], 'slots': slots, 'winner': k,
            'scores': None if scores is None else scores.tolist(),
            'seconds': record['common_sec'] + proxy + predict_sec + search}


def train_cv(records, inputs):
    if len(records) != 64 or len({r['meta']['name'] for r in records}) != 64:
        raise ValueError('Require 64 distinct sources')
    targets = torch.tensor([[r['rows'][0][RD]-row[RD] for row in r['rows']] for r in records])
    outputs = []
    for i, r in enumerate(records):
        methods = {key: replay(r, None, key) for key in ('full', 'fixed')}
        for mode in ('s0', 'matched'):
            methods['physical_'+mode] = replay(r, physical(inputs[i], mode), mode)
        outputs.append(dict(meta=r['meta'], fold=i % FOLDS, native=r['native'], methods=methods))
    matrices = {mode: torch.stack([matrix(item, mode) for item in inputs]) for mode in LEARNERS}
    for mode, x in matrices.items():
        for fold in range(FOLDS):
            train = [i for i in range(64) if i % FOLDS != fold]
            test = [i for i in range(64) if i % FOLDS == fold]
            nets = restore([fit_one(x[train], targets[train], s) for s in c.SEEDS])
            for i in test:
                start = time.perf_counter()
                scores = predict(x[i], nets)
                avg = scores.mean(0)
                sec = time.perf_counter() - start
                methods = outputs[i]['methods']
                methods[mode] = replay(records[i], avg, mode, sec)
                for seed, prediction in zip(c.SEEDS, scores, strict=True):
                    methods[f'{mode}_{seed}'] = replay(records[i], prediction, mode, sec/len(nets))
        print(f'[OOF] {mode} completed {FOLDS} folds x {len(c.SEEDS)} seeds', flush=True)
    stats = summary(outputs)
    chosen = min(LEARNERS, key=lambda m: (stats[m]['mean_rd'], stats[m]['mean_sec'], m))
    states = [fit_one(matrices[chosen], targets, s) for s in c.SEEDS]
    return chosen, states, dict(summary=stats, records=outputs, timing='component replay; not deployment timing')


def freeze(args, split):
    out = args.output
    if (out/'frozen_policy.json').exists() or (out/'confirm16').exists():
        raise RuntimeError('Predictor already sealed or confirmation begun')
    fingerprint = c.digest(split)
    if c.read(out/'train_complete.json') != dict(lock=fingerprint, count=64, confirm_read=False):
        raise RuntimeError('Train collection is incomplete')
    records, inputs = [], []
    for meta in split['train64']:
        path = out/'train64'/Path(meta['name']).stem
        records.append(c.check_cache(path, meta, fingerprint))
        inputs.append(torch.load(path/'inputs.pt', map_location='cpu', weights_only=True))
    mode, states, cv = train_cv(records, inputs)
    c.save(out/'cv.json', cv)
    c.banklib.s34.atomic_torch_save(states, out/'ensemble.pt')
    policy = dict(split=fingerprint, mode=mode, epoch=EPOCHS, folds=FOLDS, seeds=list(c.SEEDS),
                  model=c.base.sha256(out/'ensemble.pt'), cv=c.base.sha256(out/'cv.json'),
                  code=c.base.sha256(Path(__file__)), train_records=c.digest(records),
                  acceptance=split['acceptance'])
    c.lock(out/'frozen_policy.json', policy)
    print(f"[freeze] {mode} OOF={cv['summary'][mode]} hash={c.digest(policy)}", flush=True)


def load_policy(out):
    p = c.read(out/'frozen_policy.json')
    if (p['code'] != c.base.sha256(Path(__file__)) or p['model'] != c.base.sha256(out/'ensemble.pt') or
            p['cv'] != c.base.sha256(out/'cv.json') or p['split'] != c.digest(c.read(out/'frozen_split.json')) or
            p['mode'] not in LEARNERS):
        raise RuntimeError('Predictor lock changed')
    states = torch.load(out/'ensemble.pt', map_location='cpu', weights_only=True)
    return p, restore(states)


def select(exp, bank, policy, nets):
    mode = policy['mode']
    inputs, scales, elapsed = c.features(exp, bank, () if mode == 'shared' else (mode,))
    start = c.clock(exp.ref.device)
    scores = predict(matrix(inputs, mode), nets).mean(0)
    slots = safe(scores)
    return slots, dict(mode=mode, scores=scores.tolist(), scales=scales, feature_sec=elapsed,
                       inference_sec=c.clock(exp.ref.device)-start)


@torch.no_grad()
def confirm_one(args, prepared, bank, policy, nets, meta, path, idx):
    # Pay for each entire deployment separately. Independent stream audits are outside this clock.
    methods, streams = {}, {}
    order = ['learned', 'fixed', 'full']
    for mode in order[idx % 3:] + order[:idx % 3]:
        exp, common = c.crop_exp(args, prepared, meta, path/mode)
        start = c.clock(exp.ref.device)
        diag = {}
        if mode == 'learned':
            slots, diag = select(exp, bank, policy, nets)
        else:
            slots = list(c.FIXED) if mode == 'fixed' else list(range(16))
        rows = c.measure(args, exp, bank, slots, 'cand', False)
        k = c.best(rows, slots)
        seconds = common + c.clock(exp.ref.device) - start
        streams[mode] = rows
        methods[mode] = {RD: rows[k][RD], 'winner': k, 'slots': slots, 'seconds': seconds,
                         'common_sec': common, 'proxy': diag, 'rows': list(rows.values())}
        if len(methods) == 1:
            native, body = exp.native_row, exp.native
        elif body != exp.native:
            raise RuntimeError('Native changed across deployments')
    for method in ('fixed', 'learned'):
        for k, r in streams[method].items():
            full = streams['full'][k]
            if r['stream_sha256'] != full['stream_sha256'] or abs(r[RD]-full[RD]) > 1e-7:
                raise RuntimeError('Inconsistent deployed stream')
    start = c.clock(exp.ref.device)
    # Independent reload checks for all 16 labels, after timings and encoder decisions.
    for k, r in streams['full'].items():
        f = path/'full'/f'cand_{k:02}.bin'
        ind = c.banklib.independent_decode_3b(f, 'S', args.bank_manifest, model=exp.model,
                                             codec=exp.codec, lut=exp.lut, device=exp.ref.device)
        data, trace = c.encode_probe(exp, bank, k, r['scale_q8'])
        c.banklib.rate.verify_trace(trace, ind['trace'])
        if data != f.read_bytes() or ind['cand_idx'] != k or ind['bin_bytes'] != r['actual_bytes']:
            raise RuntimeError('Confirmation audit failed')
        _, _, raw = c.banklib.unpack_3b(data)
        check = exp.score(ind['rgb'], raw, 3)
        if any(abs(check[key]-r[key]) > 1e-6 for key in ('lpips', 'dists', 'psnr_db')):
            raise RuntimeError('Independent reconstruction changed')
        r['independent_verified'] = True
    return dict(meta=meta, policy=c.digest(policy), native=native, methods=methods,
                independent_audit_sec=c.clock(exp.ref.device)-start)


def confirm(args, split):
    out = args.output
    policy, nets = load_policy(out)
    if (out/'decision.json').exists():
        raise RuntimeError('Confirmation already complete; no repeated holdout evaluation')
    folder = out/'confirm16'
    folder.mkdir(exist_ok=True)
    c.lock(folder/'opened.json', dict(policy=c.digest(policy), split=c.digest(split)))
    prepared = c.free.prepare(args)
    bank = c.load_bank(args, prepared)
    records = []
    for i, meta in enumerate(split['confirm16']):
        path = folder/Path(meta['name']).stem
        f = path/'record.json'
        if not f.exists():
            c.save(f, confirm_one(args, prepared, bank, policy, nets, meta, path, i))
        r = c.read(f)
        if r['meta'] != meta or r['policy'] != c.digest(policy):
            raise RuntimeError('Stale confirmation record')
        for key, v in r['methods'].items():
            for row in v['rows']:
                if row['stream_sha256'] != c.base.sha256(path/key/f"cand_{row['cand_idx']:02}.bin"):
                    raise RuntimeError('Corrupt confirmation stream')
        records.append(r)
        print(f'[confirm {i+1}/16] stream audit complete', flush=True)
    stats = summary(records)
    learn = stats['learned']
    accepted = (learn['vs_fixed']['ci95'][1] < 0 and learn['retention'] is not None and
                learn['retention'] >= .8 and learn['mean_sec'] < stats['full']['mean_sec'])
    result = dict(accepted=accepted, policy=c.digest(policy), summary=stats, n=16,
                  records_sha256=c.digest(records), predictor=policy['mode'] if accepted else None)
    c.lock(out/'decision.json', result)
    print(f'[37B] accepted={accepted} learned={learn}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze', 'confirm'])
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--output', type=Path, required=True)
    cli = p.parse_args()
    torch.set_num_threads(1)
    args = c.options(cli.root, cli.output)
    with c.exclusive(args.output):
        split = c.read(args.output/'frozen_split.json')
        if split != c.plan(args, c.fit.read_splits(args.manifest)):
            raise RuntimeError('Frozen split changed')
        if cli.action == 'freeze':
            freeze(args, split)
        else:
            confirm(args, split)


if __name__ == '__main__':
    main()
