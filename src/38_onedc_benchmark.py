#!/usr/bin/env python3
"""OneDC Stage 38. gate -> lock -> run (one process/rate) -> report.

No fitting, no automatic change of geometry. A missing 2.9 installation does not
block the other two rates. Its two exact file digests are locked in advance.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch


spec = importlib.util.spec_from_file_location('policy', Path(__file__).with_name('37b_onedc_policy.py'))
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
c = policy.c
b = c.banklib
protocol = c.sibling('protocol38', '38_onedc_protocol.py')
RATES = ('1.8', '2.9', '4.6')
MODELS_29 = {'model.safetensors': '4e8a83251f97207cf734af91f0ac9618d8fc34cfe0133e04fd31063ab2e34bb0',
             'model_1.safetensors': '2c4275b5b020d76e00eddc277f91ccbfcfa6ff931af524333016319e81657dc1'}
ZIP_29 = '8bf9d54141ae1d081f8a4c6f23118ca12ec362835dc91f1dbf2b032497d2ea55'
DATASET_ID = '3b8ad614607d3d69de1938613555a231885a093ddc61bbfc4376ab5e6b9fb53f'
METHODS = ['Native', 'Antithetic', 'M2', 'R16', 'S16', 'Fixed4']
METRICS = ['bpp', 'lpips', 'dists', 'psnr_db', 'ms_ssim', 'rd_stream_total', 'byte_error',
           'signaling_bpp', 'encode_sec', 'decode_sec', 'search_trials', 'peak_allocated_mib']


def filespec(directory, rate):
    manifest = c.read(directory/'weights_manifest.json')
    if manifest['archive'] != f'lambda{rate}.zip':
        raise RuntimeError(f'Not a lambda{rate} checkpoint')
    return {name: manifest['files'][name]['sha256'] for name in MODELS_29}


def select_rate(args, cli, rate):
    args.checkpoint_lambda = args.rate_weight = float(rate)
    args.checkpoint_dir = cli.dirs[rate]
    if rate == '2.9':
        manifest = c.read(args.checkpoint_dir/'weights_manifest.json')
        if (manifest.get('archive_sha256') != ZIP_29 or manifest.get('archive_bytes') != 4913126219 or
                filespec(args.checkpoint_dir, rate) != MODELS_29):
            raise RuntimeError('Unverified 2.9 archive or model')
    return c.free.prepare(args)  # checks both complete weights, then strict model load


def prelock(args, cli):
    dataset = protocol.freeze(args.manifest, cli.clic)
    ids = sorted([{k: v for k, v in r.items() if k != 'path'} for r in dataset],
                 key=lambda r: (r['dataset'], r['name']))
    if len(dataset) != 95 or c.digest(ids) != DATASET_ID:
        raise RuntimeError('Test images differ from the predeclared 95 RGB fingerprints')
    split = c.plan(args, c.fit.read_splits(args.manifest))
    if split != c.read(cli.train/'frozen_split.json'):
        raise RuntimeError('Stage 37B provenance changed')
    decision = c.read(cli.train/'decision.json')
    predictor, _ = policy.load_policy(cli.train)
    if decision['policy'] != c.digest(predictor) or decision['n'] != 16:
        raise RuntimeError('Incomplete confirmation or changed predictor')
    confirm = [c.read(cli.train/'confirm16'/Path(meta['name']).stem/'record.json') for meta in split['confirm16']]
    if c.digest(confirm) != decision['records_sha256']:
        raise RuntimeError('Confirmation evidence changed')
    learned = decision['summary']['learned']
    usable = (learned['vs_fixed']['ci95'][1] < 0 and learned['retention'] is not None and
              learned['retention'] >= .8 and learned['mean_sec'] < decision['summary']['full']['mean_sec'])
    if usable != decision['accepted'] or policy.summary(confirm) != decision['summary']:
        raise RuntimeError('Decision inconsistent with locked acceptance rule')
    banks = c.read(args.bank_manifest)
    images = []
    for ds in ('Kodak', 'DIV2K', 'CLIC'):
        rows = [r for r in dataset if r['dataset'] == ds]
        for i, r in enumerate(rows):
            h, w = r['height'], r['width']
            if ds != 'Kodak' and cli.geometry == 'center512':
                if min(h, w) < 512:
                    raise ValueError('Cannot use a 512 center crop on all sources')
                x, y = (w-512)//2, (h-512)//2
                area = [x, y, 512, 512]
            else:
                area = [0, 0, w, h]
            images.append(dict(**r, crop_xywh=area, save_png=ds == 'Kodak' or i < 2, seed=38000+len(images)))
    src = Path(__file__).resolve().parent
    scripts = sorted([f for f in src.glob('*_onedc_*.py') if f.name[:2].isdigit() and 17 <= int(f.name[:2]) <= 38
                      and f.name not in ('35f_onedc_scale_value.py', '37a_onedc_joint_action_value.py')])
    configs = [args.repo/'src/config_inference.yaml', args.unet_config, args.scheduler_config, args.vae/'config.json']
    return dict(protocol='38-3B-v1', images=images, identity_sha256=DATASET_ID, geometry=cli.geometry,
                pad='replicate right/bottom; original W,H in header; RGB8 and bpp after unpadding',
                geometry_note='Kodak native; DIV2K and CLIC use the same predeclared rule',
                methods=METHODS + (['Learned4'] if usable else []), fixed=list(c.FIXED),
                rates=list(RATES), source_lambda=1.8, zero_shot_transfer=['2.9', '4.6'],
                weights={r: MODELS_29 if r == '2.9' else filespec(cli.dirs[r], r) for r in RATES},
                archive_29_sha256=ZIP_29, bank_manifest=c.base.sha256(args.bank_manifest),
                banks={k: banks['banks'][k]['sha256'] for k in ('R', 'S')},
                heads={k: banks[k] for k in ('ckpt_m2_sha256', 'ckpt_antithetic_sha256', 'ckpt_m2_json_sha256')},
                predictor=predictor if usable else None, decision_sha256=c.digest(decision),
                code={f.name: c.base.sha256(f) for f in scripts}, configs={str(f): c.base.sha256(f) for f in configs},
                bd='three points, PCHIP and piecewise linear log bpp on common distortion interval only',
                objective='LPIPS + DISTS + checkpoint_lambda * actual_bpp',
                encode_time='synchronized analysis + Native target encode paid once per method; all proxy/search/selection costs included; independent audit and PNG export excluded',
                png='all Kodak and first two locked sources of each other set at every rate, all methods; all selected bitstreams retained')


def tensor(row, device):
    pixels = c.base.read_rgb(row['path'])
    x, y, w, h = row['crop_xywh']
    patch_rgb = pixels[y:y+h, x:x+w].copy()
    if patch_rgb.shape[:2] != (h, w):
        raise ValueError('Invalid source rectangle')
    return c.fit.image_tensor(patch_rgb, device)


def experiment(args, prepared, row, out):
    _, model, dev, metrics, lut, _ = prepared
    ref = tensor(row, dev)
    return c.s33.CropExperiment.from_tensor(args, model, metrics, lut, ref, out, row['name'], seed=row['seed'])


def two_byte(exp, method, bank):
    def alloc(scale):
        if method == 'Antithetic':
            return c.free.Allocation(exp.codec, exp.lut, 'hz', bank.base_net, scale)
        return c.s35.CausalPriorAllocation(exp.codec, exp.lut, bank.m2_head, scale)

    def encode(scale):
        a = alloc(scale)
        data = exp.encode_body(a)
        return b.s31.pack_compact(scale, data, 2), a.prior.trace

    dev = exp.ref.device
    start = c.clock(dev)
    scale, (expected,), trials = b.rate.match_bytes(lambda s: encode(s)[:1], exp.target)
    data, trace = encode(scale)
    if expected != data:
        raise RuntimeError('2B encoding not reproducible')
    file = exp.out/f'{method}.bin'
    file.write_bytes(data)
    enc_sec = c.clock(dev)-start
    start = c.clock(dev)
    parsed, body = b.s31.unpack_compact(file.read_bytes(), 2)
    a = alloc(parsed)
    with a.attach():
        rgb = exp.model.decode(stream=body)
    dec_sec = c.clock(dev)-start
    b.rate.verify_trace(trace, a.prior.trace)
    if scale != parsed:
        raise RuntimeError('2B scale mismatch')
    row = exp.score(rgb, body, 2)
    row.update(b.s32.stream_rd(exp.args, row))
    row.update(scale_q8=scale, search_trials=trials, overhead=2, encode_sec=enc_sec,
               decode_sec=dec_sec, roundtrip_exact=True)
    return row, rgb


def bank_search(args, exp, bank, method, predictor):
    dev = exp.ref.device
    start = c.clock(dev)
    info = {}
    if method == 'Learned4':
        slots, info = policy.select(exp, bank, *predictor)
    else:
        slots = list(c.FIXED) if method == 'Fixed4' else list(range(16))
    rows, selected, chosen, picture = {}, None, None, None
    # Keep only the winning reconstruction and a bounded uniform trace cache.
    for k in slots:
        row, trace, data, rgb = b.measure_bank_compact_3b(
            args, exp, bank, k, f'{method}_k{k:02}', uniform_cache={})
        rows[k] = row
        if selected is None or (row[policy.RD], k) < (rows[selected][policy.RD], selected):
            selected, chosen, picture = k, data, rgb
        del trace, rgb
    path = exp.out/f'{method}.bin'
    path.write_bytes(chosen)
    sec = c.clock(dev)-start
    ind = b.independent_decode_3b(path, bank.bank_type, args.bank_manifest, model=exp.model,
                                 codec=exp.codec, lut=exp.lut, device=dev)
    row = dict(rows[selected])
    if (ind['cand_idx'] != selected or ind['scale_q8'] != row['scale_q8'] or
            not torch.equal(ind['rgb'], picture) or path.read_bytes() != chosen):
        raise RuntimeError('Independent 3B decoder failed')
    row.update(independent_verified=True, independent_decode_sec=ind['independent_decode_sec'],
               verification_wall_sec=ind['independent_decode_sec'], encode_sec=sec,
               decode_sec=row['decode_wall_sec'], slots=slots, proxy=info,
               search_trials=sum(v['trials'] for v in rows.values()), candidates=list(rows.values()))
    return row, picture


def native_timing(exp, seed):
    from modules.entropy.utils import get_padding_size
    dev = exp.ref.device
    h, w = exp.ref.shape[-2:]
    start = c.clock(dev)
    pad = get_padding_size(h, w, p=exp.codec.ds)
    padded = torch.nn.functional.pad(exp.ref, pad, mode='replicate')
    latent, analysis = c.free.source_for(exp.model, padded, seed)
    with patch.object(exp.codec.enc, 'forward', return_value=analysis), exp.model.network_context_manager:
        body, _ = exp.codec.encode(padded, latent, w, h)
    enc = c.clock(dev)-start
    if body != exp.native or body != (exp.out/'native.bin').read_bytes():
        raise RuntimeError('Native target changed on re-encode')
    start = c.clock(dev)
    decoded = exp.model.decode(stream=body)
    dec = c.clock(dev)-start
    if not torch.equal(decoded, exp.native_rgb):
        raise RuntimeError('Native decoded tensor mismatch')
    return dict(exp.native_row, encode_sec=enc, decode_sec=dec, search_trials=1,
                overhead=0, roundtrip_exact=True)


def stream_path(folder, name):
    return folder/('native.bin' if name == 'Native' else name+'.bin')


@torch.no_grad()
def benchmark(args, prepared, banks, predictor, row, folder, methods):
    dev = prepared[2]
    t0 = c.clock(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    exp = experiment(args, prepared, row, folder)
    native = native_timing(exp, row['seed'])
    results = {}
    for method in methods:
        if method != 'Native':
            torch.cuda.reset_peak_memory_stats(dev)
        if method == 'Native':
            score, rgb = native, exp.native_rgb
        elif method in ('Antithetic', 'M2'):
            score, rgb = two_byte(exp, method, banks['S'])
        else:
            bank = banks['R' if method == 'R16' else 'S']
            score, rgb = bank_search(args, exp, bank, method, predictor)
        if method != 'Native':
            score['encode_sec'] += native['encode_sec']
        h, w = exp.ref.shape[-2:]
        stream = stream_path(folder, method)
        if (score['actual_bytes'] != stream.stat().st_size or score['bpp'] != 8 * stream.stat().st_size/(h*w)
                or (score['height'], score['width']) != (h, w) or score['overhead'] != score['allocation_header_bytes']):
            raise RuntimeError(f'Wrong header or bitrate: {method}')
        score.update(stream_sha256=c.base.sha256(stream), signaling_bpp=8*score['overhead']/(h*w),
                     peak_allocated_mib=max(torch.cuda.max_memory_allocated(dev)/2**20, native.get('peak_allocated_mib', 0.)))
        if row['save_png']:
            c.fit.save_prediction(rgb, folder, method+'.png', h, w)
            score['png_sha256'] = c.base.sha256(folder/(method+'.png'))
        results[method] = score
        del rgb
    full = results['S16']['candidates']
    for key in ('Fixed4', 'Learned4'):
        if key in results:
            for cand in results[key]['candidates']:
                b._assert_matches_36a_row(cand, full[cand['cand_idx']], key)
    return dict(source=row, rate=args.checkpoint_lambda, methods=results, wall_sec=c.clock(dev)-t0)


@torch.no_grad()
def historical(args, prepared, banks, gate, identity):
    # Replay 24 complete historical crops, including all 16 slots in both banks.
    for phase in (1, 2):
        raw = c.read(args.bank_dir/f'phase{phase}_eval/bank_eval_raw.json')
        records = raw['bank_eval_rows']
        if len(records) != (8 if phase == 1 else 16):
            raise ValueError('Missing historical images')
        for record in records:
            meta = record['crop_meta']
            folder = gate/'512'/Path(meta['name']).stem
            path = folder/'gate.json'
            expected = dict(lock=identity, ref=c.digest(record), complete=True)
            if path.exists():
                c.lock(path, expected)
                continue
            exp, _ = c.crop_exp(args, prepared, meta, folder)
            b._assert_matches_36a_row(exp.native_row, record['native'], 'Native', check_scale=False)
            ref = next(x for x in raw['rows'] if x['image'] == meta['name'])
            for name, key in (('Antithetic', 'Antithetic_2B'), ('M2', 'M2_s2_2B')):
                score, _ = two_byte(exp, name, banks['S'])
                b._assert_matches_36a_row(score, ref[key], name)
            for key, bank in banks.items():
                old = record['banks'][key]['candidates']
                if [r['cand_idx'] for r in old] != list(range(16)):
                    raise ValueError('Missing historical slots')
                for k, orig in enumerate(old):
                    score, trace, _, rgb = b.measure_bank_compact_3b(
                        args, exp, bank, k, 'gate', uniform_cache={}, manifest_path=args.bank_manifest)
                    b._assert_matches_36a_row(score, orig, f'{key}/{k}')
                    if 'trace_sha256' in orig and (b.trace_sha256(trace) != orig['trace_sha256'] or
                                                  b.tensor_sha256(rgb) != orig['rgb_sha256']):
                        raise RuntimeError('Historical trace or RGB hash mismatch')
            c.lock(path, expected)
            print(f"[gate] {meta['name']} historical 512 pass", flush=True)


@torch.no_grad()
def gates(args, cli, prepared, banks, predictor, frozen):
    identity = c.digest(frozen)
    gate = cli.output/'gates'
    gate.mkdir(exist_ok=True)
    historical(args, prepared, banks, gate, identity)
    kodak = [r for r in frozen['images'] if r['dataset'] == 'Kodak']
    wide = next(r for r in kodak if r['width'] > r['height'])
    tall = next(r for r in kodak if r['width'] < r['height'])
    odd = dict(wide, crop_xywh=[0, 0, 753, 501])
    largest = max(frozen['images'], key=lambda r: ((r['crop_xywh'][2]+63)//64)*((r['crop_xywh'][3]+63)//64))
    checks = {}
    for label, row in [('wide', wide), ('tall', tall), ('odd', odd), ('largest', largest)]:
        path = gate/label
        # Gate outputs record geometry and timing only, not quality for model selection.
        exp = experiment(args, prepared, row, path)
        unit = exp.check_initial('uniform', None)
        del exp
        result = benchmark(args, prepared, banks, predictor, dict(row, save_png=False), path, frozen['methods'])
        checks[label] = dict(name=row['name'], xywh=row['crop_xywh'], native_check=unit,
                             seconds=result['wall_sec'], peak_mib=max(s['peak_allocated_mib'] for s in result['methods'].values()))
        print(f'[gate] {label} {checks[label]}', flush=True)
    c.lock(gate/'passed.json', dict(identity=identity, historical_images=24, checks=checks))


def record_file(out, rate, row):
    return out/rate/row['dataset']/Path(row['name']).stem/'record.json'


def validate_record(file, frozen, rate, row, identity):
    stored = c.read(file)
    if (stored['lock'] != identity or stored['source'] != row or stored['rate'] != float(rate) or
            list(stored['methods']) != frozen['methods']):
        raise RuntimeError(f'Incompatible benchmark record: {file}')
    for method, result in stored['methods'].items():
        if c.base.sha256(stream_path(file.parent, method)) != result['stream_sha256']:
            raise RuntimeError(f'Changed bitstream: {file} {method}')
        if row['save_png'] and c.base.sha256(file.parent/(method+'.png')) != result['png_sha256']:
            raise RuntimeError(f'Changed reconstruction: {file} {method}')
    return stored


def run(args, cli, prepared, banks, predictor, frozen):
    identity = c.digest(frozen)
    rate = cli.rate
    for i, row in enumerate(frozen['images']):
        file = record_file(cli.output, rate, row)
        if not file.is_file():
            record = benchmark(args, prepared, banks, predictor, row, file.parent, frozen['methods'])
            c.save(file, dict(record, lock=identity))
        result = validate_record(file, frozen, rate, row, identity)
        print(f"[38 {rate} {i+1}/95] {row['dataset']}/{row['name']} {result['wall_sec']:.2f}s", flush=True)


def aggregate(records, methods):
    means = {name: {k: mean(r['methods'][name][k] for r in records) for k in METRICS} for name in methods}
    for name in methods:
        means[name]['beyond_8bytes'] = sum(abs(r['methods'][name]['byte_error']) > 8 for r in records)
        means[name]['rd_vs_native'] = policy.paired([r['methods'][name][policy.RD] for r in records],
                                                    [r['methods']['Native'][policy.RD] for r in records])
    return dict(n=len(records), wall_sec=sum(r['wall_sec'] for r in records), methods=means)


def bd_table(curves, methods):
    def pairs(name, metric):
        return [(curves[r]['methods'][name]['bpp'], curves[r]['methods'][name][metric]) for r in RATES]
    return {name: {m: protocol.bd_rate(pairs('Native', m), pairs(name, m)) for m in ('lpips', 'dists')}
            for name in methods if name != 'Native'}


def report(out, frozen):
    identity, methods = c.digest(frozen), frozen['methods']
    records, missing = {}, []
    for row in frozen['images']:
        key = row['dataset']+'/'+row['name']
        records[key] = {}
        for rate in RATES:
            path = record_file(out, rate, row)
            if not path.exists():
                missing.append([key, rate])
            else:
                records[key][rate] = validate_record(path, frozen, rate, row, identity)
    results = dict(lock=identity, missing=missing, complete=not missing, datasets={},
                   rates=RATES, geometry=frozen['geometry'], zero_shot_transfer=frozen['zero_shot_transfer'])
    for ds in ('Kodak', 'DIV2K', 'CLIC'):
        group = {k: v for k, v in records.items() if k.startswith(ds+'/')}
        curves = {}
        for rate in RATES:
            available = [v[rate] for v in group.values() if rate in v]
            if available:
                curves[rate] = aggregate(available, methods)
        stats = dict(rate_points=curves, expected=len(group), bd_vs_native=None)
        if len(curves) == 3 and all(v['n'] == len(group) for v in curves.values()):
            stats['bd_vs_native'] = bd_table(curves, methods)
            stats['per_image_bd'] = {key: bd_table(points, methods) for key, points in group.items()}
        results['datasets'][ds] = stats
    c.save(out/('partial.json' if missing else 'summary.json'), results)
    print(f'[38] complete={not missing} available={285-len(missing)}/285; missing rate points are never interpolated')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('gate', 'lock', 'run', 'report'))
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--geometry', choices=('native', 'center512'), default='native')
    p.add_argument('--rate', choices=RATES, default='1.8')
    p.add_argument('--lambda29', type=Path)
    p.add_argument('--lambda46', type=Path)
    p.add_argument('--clic', type=Path)
    cli = p.parse_args()
    torch.set_num_threads(1)
    with c.exclusive(cli.output):
        locked = cli.output/'locked.json'
        if cli.action == 'report':
            report(cli.output, c.read(locked))
            return
        args = c.options(cli.root, cli.output)
        cli.dirs = {'1.8': args.checkpoint_dir, '2.9': cli.lambda29 or cli.root/'lambda29-verified',
                    '4.6': cli.lambda46 or cli.root/'lambda46-verified-gyE0Sy'}
        cli.clic = cli.clic or cli.root/'data/CLIC_professional_valid_2020'
        frozen = prelock(args, cli)
        identity = c.digest(frozen)
        passed = cli.output/'gates/passed.json'
        if cli.action == 'gate':
            if locked.exists():
                raise RuntimeError('No repeated preflight after formal lock')
            c.lock(cli.output/'gate_protocol.json', frozen)
            if passed.exists() and c.read(passed)['identity'] == identity:
                return
        else:
            if c.read(passed)['identity'] != identity or c.read(cli.output/'gate_protocol.json') != frozen:
                raise RuntimeError('Missing or stale geometry/codec gates')
            if cli.action == 'lock':
                c.lock(locked, frozen)
                print(f'[38] protocol frozen {identity}', flush=True)
                return
            if not locked.exists() or c.read(locked) != frozen:
                raise RuntimeError('Lock required before formal test')
        prepared = select_rate(args, cli, '1.8' if cli.action == 'gate' else cli.rate)
        banks = {k: c.load_bank(args, prepared, k) for k in ('R', 'S')}
        predictor = policy.load_policy(cli.train) if frozen['predictor'] else None
        if cli.action == 'gate':
            gates(args, cli, prepared, banks, predictor, frozen)
        else:
            run(args, cli, prepared, banks, predictor, frozen)


if __name__ == '__main__':
    main()
