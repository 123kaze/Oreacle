#!/usr/bin/env python3
"""Stage 43: post-selection PieAPP on every saved Stage 42 winner (no encoding)."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys


PARENT_LOCK = 'ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0'
WEIGHT_SHA = '0937b01480c7a637ae3018af755faa8ecde4788b52bb246b7ae62cf96fb6baf0'
WEIGHT_NAME = 'PieAPPv0.1-0937b014.pth'
WEIGHT_URL = 'https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/' + WEIGHT_NAME
RATES = ('1.8', '2.9', '4.6')
STRATA = ('BSDS500', 'CLICMobile')
GLOBAL = 'Global14_BM'
SPATIAL = tuple(f'R14_BM_{seed}' for seed in (231, 1231, 2231, 3231))
METHODS = ('Native', GLOBAL, *SPATIAL)
PATCH, STRIDE, BATCH = 64, 27, 64
DRAWS, BOOT_SEED = 10000, 43000


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sibling(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parent_records(parent):
    results = parent / 'results'
    lock = read(results / 'locked.json')
    require(digest(lock) == PARENT_LOCK and tuple(lock['methods']) == METHODS,
            'Wrong Stage 42 lock')
    require(sha(parent / 'inputs/sources.json') == lock['source_manifest_sha256'] and
            read(parent / 'inputs/sources.json')['images'] == lock['images'], 'Wrong source manifest')
    sources = {(s['dataset'], s['name']): s for s in lock['images']}
    groups = {}
    for rate in RATES:
        paths = sorted((results / rate).glob('*/*/record.json'))
        actual = read(results / rate / 'complete.json')
        require(len(paths) == 60 and actual == dict(lock=PARENT_LOCK, n=60,
                    records=sorted(sha(p) for p in paths)), f'Incomplete parent rate {rate}')
        group = {}
        for path in paths:
            row = read(path)
            src = row['source']
            key = src['dataset'], src['name']
            require(key in sources and sources[key] == src and row['rate'] == float(rate) and
                    row['lock'] == PARENT_LOCK and tuple(row['methods']) == METHODS,
                    f'Invalid parent record: {path}')
            require(key not in group, f'Duplicate parent source: {key}')
            group[key] = (path, row)
        require(set(group) == set(sources), f'Missing parent sources: {rate}')
        groups[rate] = group
    return lock, groups


def freeze(parent, run, root, old, metric_class, torch):
    weight = run / 'assets' / WEIGHT_NAME
    require(sha(weight) == WEIGHT_SHA, 'PieAPP checkpoint mismatch')
    return dict(protocol='43-pieapp-stage42-v1', parent_lock=PARENT_LOCK,
                parent_manifest=sha(parent / 'inputs/sources.json'),
                parent_completion={r: sha(parent / 'results' / r / 'complete.json') for r in RATES},
                methods=list(METHODS), rates=list(RATES), seed=BOOT_SEED, draws=DRAWS,
                primary='R14_BM_231 minus Global14_BM PieAPP; source mean across three rates, equal strata',
                secondary='all spatial seeds vs Global14_BM and Native; Global14_BM vs Native; per-stratum and rate, BD-rate if valid',
                metric=dict(name='PieAPP (IQA-PyTorch)', weight_sha256=WEIGHT_SHA, url=WEIGHT_URL,
                            implementation_sha256=sha(Path(inspect.getfile(metric_class))),
                            patch=PATCH, stride=STRIDE, batch=BATCH, padding='none',
                            input='exact audited decoded RGB8, full resolution; RGB [0,1], model BGR x255',
                            aggregation='global sum(weight * score) / sum(weight); float64 accumulation; original patch scores and weights; identical reconstructions share score',
                            precision='float32 with CUDA TF32 enabled'),
                runner_sha256=sha(Path(__file__)), torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                code=old['code'], weights=old['weights'], vae=old['vae'])


def patch_views(metric, image, device):
    # Shape C x rows x columns x patch x patch. Row-major valid patches match
    # pyiqa.extract_2d_patches(..., padding='none') without materializing all.
    image = metric.preprocess(image.to(device=device, dtype=metric.conv1.weight.dtype) / 255.)
    return image[0].unfold(1, PATCH, STRIDE).unfold(2, PATCH, STRIDE)


def measure_pieapp(metric, reference, reconstructions, device, torch):
    ref = patch_views(metric, reference, device)
    views = {key: patch_views(metric, rgb, device) for key, rgb in reconstructions.items()}
    nr, nc = ref.shape[1:3]
    count = nr * nc
    require(count > 0 and all(v.shape == ref.shape for v in views.values()), 'Invalid patch grid')
    totals = {key: torch.zeros(2, device=device, dtype=torch.float64) for key in views}
    relu = torch.nn.functional.relu
    for start in range(0, count, BATCH):
        indices = torch.arange(start, min(start + BATCH, count), device=device)
        rr, cc = indices // nc, indices % nc
        ref_ms, ref_coarse = metric.compute_features(ref[:, rr, cc].permute(1, 0, 2, 3).contiguous())
        for key, view in views.items():
            alt_ms, alt_coarse = metric.compute_features(view[:, rr, cc].permute(1, 0, 2, 3).contiguous())
            scores = metric.ref_score_subtract(.01 * metric.fc2_score(relu(metric.fc1_score(ref_ms - alt_ms))))
            weights = metric.fc2_weight(relu(metric.fc1_weight(ref_coarse - alt_coarse))) + 1e-6
            totals[key][0] += (weights.double() * scores.double()).sum()
            totals[key][1] += weights.double().sum()
    result = {}
    for key, pair in totals.items():
        num, den = pair.tolist()
        require(math.isfinite(num) and math.isfinite(den) and den != 0, 'Invalid PieAPP aggregation')
        score = num / den
        require(math.isfinite(score), 'Invalid PieAPP score')
        result[key] = dict(pieapp=score, patch_count=count, weight_sum=den)
    return result


def run_rate(args):
    import torch
    from PIL import Image
    import numpy as np
    src = Path(__file__).resolve().parent
    stage42 = sibling('stage42', src / '42_onedc_budget_matched.py')
    parent, run, root, rate = args.parent, args.run, args.root, args.rate
    old, groups = parent_records(parent)
    c, b = stage42.c, stage42.b
    options = c.options(root, run / 'results')
    dirs = {'1.8': options.checkpoint_dir, '2.9': root / 'lambda29-verified',
            '4.6': root / 'lambda46-verified-gyE0Sy'}
    require(stage42.lock_protocol(root, parent / 'inputs', options, dirs) == old,
            'Stage 42 decoder or source assets changed')
    sys.path.append(str(options.iqa_packages.resolve()))
    from pyiqa.archs.pieapp_arch import PieAPP
    out = run / 'results'
    with c.exclusive(out):
        frozen = freeze(parent, run, root, old, PieAPP, torch)
        c.lock(out / 'locked.json', frozen)
        identity = digest(frozen)
        print(f'[43 {rate}] lock={identity} loading decoder and PieAPP', flush=True)
        options.checkpoint_dir = dirs[rate]
        options.checkpoint_lambda = options.rate_weight = float(rate)
        torch.set_num_threads(1)
        model, device = c.base.load_model(options)
        model.freeze_codec = model.freeze_codec_encoder = False
        require(not any(p.requires_grad for p in model.parameters()), 'Codec is not frozen')
        lut = c.free.spatial.entropy_lut(model.codec_model.gaussian_encoder)
        banks = {GLOBAL: None}
        for name in SPATIAL:
            seed = int(name.rsplit('_', 1)[1])
            bank = stage42.templates(seed, old['sigma'])
            require(b.tensor_sha256(bank) == old['templates'][str(seed)], 'Template hash changed')
            banks[name] = bank.to(device)
        metric = PieAPP(pretrained=False, patch_size=PATCH, stride=STRIDE)
        state = torch.load(run / 'assets' / WEIGHT_NAME, map_location='cpu', weights_only=True)
        metric.load_state_dict(state, strict=True)
        del state
        metric.pretrained = True
        metric = metric.eval().requires_grad_(False).to(device)
        # Verify the chunked weighted calculation against the installed metric
        # using fixed synthetic RGB8 arrays, before scoring any test image.
        with torch.no_grad():
            x = torch.arange(3 * 118 * 145, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(1, 3, 118, 145)
            y = x.roll(1, dims=-1)
            direct = float(metric(y.to(device).float()/255., x.to(device).float()/255.))
            chunked = measure_pieapp(metric, x, {'y': y}, device, torch)['y']['pieapp']
            require(math.isclose(direct, chunked, abs_tol=1e-5, rel_tol=1e-5),
                    f'PieAPP chunked equivalence failed: {direct} vs {chunked}')
        paths = []
        with torch.no_grad():
            for index, (key, (path, rec)) in enumerate(groups[rate].items(), 1):
                ds, name = key
                result_path = out / rate / ds / Path(name).stem / 'record.json'
                result_path.parent.mkdir(parents=True, exist_ok=True)
                stage42.validate_record(path, rec, old)
                if not result_path.exists():
                    start = c.clock(device)
                    print(f'[43 {rate}] evaluating {index}/60 {name}', flush=True)
                    with Image.open(parent / 'inputs' / ds / name) as im:
                        require(stage42.source_identity(im) == rec['source']['rgb_sha256'], 'Source RGB changed')
                        ref = torch.from_numpy(np.array(im.convert('RGB'))).permute(2, 0, 1)[None].contiguous()
                    decoded, entries = {}, {}
                    for method in METHODS:
                        row = rec['methods'][method]
                        stream = stage42.bench.stream_path(path.parent, method)
                        raw = stream.read_bytes()
                        begin = c.clock(device)
                        if method == 'Native':
                            rgb = model.decode(stream=raw)
                        else:
                            rgb, trace = stage42.decode(model, lut, banks[method], raw)
                            del trace
                        rgb8 = (c.free.rgb01(rgb) * 255 + .5).floor().to(torch.uint8).contiguous().cpu()
                        del rgb
                        rgb_sha = hashlib.sha256(rgb8.numpy().tobytes()).hexdigest()
                        require(rgb8.shape == ref.shape and rgb_sha == row['rgb8_sha256'],
                                f'{name}/{method}: saved-winner RGB8 differs from Stage 42')
                        decoded.setdefault(rgb_sha, rgb8)
                        entries[method] = dict(rgb8_sha256=rgb_sha, stream_sha256=row['stream_sha256'],
                                               actual_bytes=len(raw), bpp=row['bpp'],
                                               decode_sec=c.clock(device)-begin)
                    metric_start = c.clock(device)
                    scores = measure_pieapp(metric, ref, decoded, device, torch)
                    metric_sec = c.clock(device)-metric_start
                    for row in entries.values():
                        row.update(scores[row['rgb8_sha256']])
                    c.save(result_path, dict(lock=identity, parent_record_sha256=sha(path),
                                            source=rec['source'], rate=float(rate), methods=entries,
                                            distinct_rgb8=len(decoded), metric_sec=metric_sec,
                                            wall_sec=c.clock(device)-start))
                    del decoded, ref, rgb8
                verify_row(read(result_path), identity, path, rec)
                paths.append(result_path)
                print(f'[43 {rate}] saved {index}/60 {name}', flush=True)
        c.save(out / rate / 'complete.json', dict(lock=identity, n=60, records=sorted(sha(p) for p in paths)))
        print(f'[43 {rate}] complete', flush=True)


def verify_row(row, identity, path, parent):
    require(row['lock'] == identity and row['parent_record_sha256'] == sha(path) and
            row['source'] == parent['source'] and row['rate'] == parent['rate'] and
            tuple(row['methods']) == METHODS, f'Invalid evaluation row: {path}')
    count = ((row['source']['height']-PATCH)//STRIDE+1) * ((row['source']['width']-PATCH)//STRIDE+1)
    seen = {}
    for method, entry in row['methods'].items():
        expected = parent['methods'][method]
        require(all(entry[k] == expected[k] for k in ('rgb8_sha256', 'stream_sha256', 'bpp', 'actual_bytes')) and
                math.isfinite(entry['pieapp']) and entry['patch_count'] == count and
                math.isfinite(entry['weight_sum']) and entry['weight_sum'] != 0,
                f'Invalid independent score: {path}/{method}')
        prior = seen.setdefault(entry['rgb8_sha256'], entry['pieapp'])
        require(prior == entry['pieapp'], 'Identical reconstruction has different score')
    require(len(seen) == row['distinct_rgb8'], 'Wrong distinct image count')


def report(args):
    _, groups = parent_records(args.parent)
    out = args.run / 'results'
    frozen = read(out / 'locked.json')
    identity = digest(frozen)
    require(frozen['parent_lock'] == PARENT_LOCK and frozen['metric']['weight_sha256'] == WEIGHT_SHA and
            frozen['runner_sha256'] == sha(Path(__file__)) and frozen['seed'] == BOOT_SEED and
            tuple(frozen['methods']) == METHODS and tuple(frozen['rates']) == RATES,
            'Wrong evaluation protocol')
    data = {}
    for rate in RATES:
        paths = sorted((out / rate).glob('*/*/record.json'))
        require(len(paths) == 60 and read(out/rate/'complete.json') == dict(
            lock=identity, n=60, records=sorted(sha(p) for p in paths)), f'Incomplete evaluation: {rate}')
        data[rate] = {}
        for key, (parent_path, parent) in groups[rate].items():
            ds, name = key
            row = read(out / rate / ds / Path(name).stem / 'record.json')
            verify_row(row, identity, parent_path, parent)
            data[rate][key] = row['methods']
    points = {rate: {ds: {m: {k: mean(rows[m][k] for key, rows in group.items() if key[0] == ds)
                              for k in ('bpp', 'pieapp')} for m in METHODS} for ds in STRATA}
              for rate, group in data.items()}
    compare = [(GLOBAL, 'Native'), *((m, ref) for m in SPATIAL for ref in (GLOBAL, 'Native'))]
    integrator = sibling('bd_integrator', args.integrator)
    results = []
    for method, baseline in compare:
        paired = {ds: [mean(data[r][key][method]['pieapp']-data[r][key][baseline]['pieapp'] for r in RATES)
                       for key in sorted(data[RATES[0]]) if key[0] == ds] for ds in STRATA}
        rng = random.Random(BOOT_SEED)
        samples = sorted(mean(mean(values[rng.randrange(len(values))] for _ in values)
                              for values in paired.values()) for _ in range(DRAWS))
        strata = {}
        for ds, values in paired.items():
            entry = dict(mean_delta=mean(values), wins=sum(x < 0 for x in values),
                         ties=sum(x == 0 for x in values), rates={})
            for rate in RATES:
                deltas = [rows[method]['pieapp']-rows[baseline]['pieapp'] for key, rows in data[rate].items()
                          if key[0] == ds]
                entry['rates'][rate] = dict(mean_delta=mean(deltas), wins=sum(x < 0 for x in deltas),
                                            ties=sum(x == 0 for x in deltas))
            curves = [[(points[r][ds][m]['bpp'], points[r][ds][m]['pieapp']) for r in RATES]
                      for m in (baseline, method)]
            entry['bd_rate'] = integrator.bd_rate(*curves)
            strata[ds] = entry
        bd = [s['bd_rate'] for s in strata.values()]
        results.append(dict(method=method, reference=baseline, mean_delta=mean(map(mean, paired.values())),
                            bootstrap95=[samples[250], samples[9750]], strata=strata,
                            macro_bd=({k: mean(v[k] for v in bd) for k in ('pchip_pct','log_linear_pct')}
                                      if all(v['valid'] for v in bd) else None)))
    print(json.dumps(dict(lock=identity, n_sources=60, n_records=180, n_scores=1080,
                          points=points, comparisons=results), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report'))
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--rate', choices=RATES)
    parser.add_argument('--integrator', type=Path, default=Path(__file__).with_name('38_onedc_protocol.py'))
    args = parser.parse_args()
    if args.action == 'run':
        if args.root is None or args.rate is None:
            parser.error('run requires --root and --rate')
        run_rate(args)
    else:
        report(args)


if __name__ == '__main__':
    main()
