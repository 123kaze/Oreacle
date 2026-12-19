"""Stage 35F：固定训练裁块，扫描跨尺度硬量化价值并评估真实联合码流。"""
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


def sibling(filename):
    spec = importlib.util.spec_from_file_location(Path(filename).stem, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e = sibling('35e_onedc_rate_constrained_action_value.py')
s35, s32, free = e.s35, e.s32, e.free
save = e.s31.save_atomic
SCALES = (-4, -2, -1, 0, 1, 2, 4)
E_SHA = '7e761ba98a91259bbfff6af287739f6059e7e9a9af71d21f5f026c75d1e47af0'
LOCK = {
    'stage35e_raw_sha256': E_SHA, 'scale_q8': list(SCALES), 'eps': 0.03, 'eta': 0.5, 'top_k': 8,
    'primary': 'F3 vs F0, 2B mean complete file RD, all 8 paired images',
    'screen': 'F3 vs each of F0, upd0 and own random mean, both 0B and 2B: lower mean, >4 wins and lower mean after dropping any one image. Independent training subset required before expansion.',
    'secondary': 'F1 centered 3, F2 centered 5, F4 full mean minus 0.5 population SD, E2 from 35E. No reselection.',
    'controls': '3 permutations within the 16 coordinates per method; shared seeds per image; mean within image',
    'generalization': 'leave target scale out of each centered window, renormalize equally; compare to F0 only at six nonzero targets',
    'proxy': 'float RGB01 LPIPS + DISTS + 1.8 estimated hard y bpp. V=J(base,q)-J(action,q)',
    'real': 'RGB8 LPIPS + DISTS + 1.8 file bpp. 0B q=0; 2B independent rematch to native. Oracle maps uncharged.',
    'symbols': 'four packed y phases, flattened in phase order. Indices and signed changes vs same-scale base.',
    'order': '35E coordinate order, minus then plus', 'weights': 'uniform', 'beta': 0.5,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def probe(exp, grid, q):
    # 尺度必须由 Allocation 注入。在展开前加常数会被空间去均值消掉。
    model, codec = exp.model, exp.codec
    latent, analysis = exp.source
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=exp.ref.device)
    u = s32.expand8(grid)
    alloc = free.Allocation(codec, exp.lut, 'oracle', u, q)
    with patch.object(codec, 'training', False), patch.object(codec.enc, 'forward', return_value=analysis), \
            alloc.attach(), model.network_context_manager:
        x0, enc = model.forward_codec_unet(exp.ref, latent, t, None)
    rgb, ref = free.rgb01(model.vae_decode_image(x0.float())), free.rgb01(exp.ref)
    lp = float(exp.metrics['lpips'](rgb, ref).mean())
    di = float(exp.metrics['dists'](rgb, ref).mean())
    rate = float(enc['bpp_hard_y'])
    # 直接从同一图、同一尺度的物理编码器读取打包符号，避免把熵索引变化当作符号变化。
    _, trace = exp.encode('oracle', u, q)
    delta = trace['delta']
    expected = torch.exp2(free.centered(u).float() + q / 256).to(delta.dtype)
    if not torch.equal(delta, expected) or len(trace['symbols']) != 4:
        raise RuntimeError('实际步长或四相位编码不符')
    symbols = torch.cat([v.reshape(-1) for v in trace['symbols']]).float()
    if symbols.numel() != 131072 or not torch.equal(symbols, symbols.round()):
        raise RuntimeError('打包 y 符号数量或整数性不符')
    return dict(lpips=lp, dists=di, bpp_hard_y=rate, J=lp + di + 1.8 * rate), symbols.int().cpu().numpy()


def flips(after, before):
    idx = np.flatnonzero(after != before)
    return dict(n_flips=int(idx.size), indices=idx.tolist(), changes=(after[idx] - before[idx]).tolist())


def old_values(rec, name):
    return np.array([[c[f'{name}_{side}'] for side in ('minus', 'plus')] for c in rec['cells']])


def scan(exp, grid, rec):
    scans, bases, values = [], {}, []
    for q in SCALES:
        base, sym = probe(exp, grid, q)
        bases[q] = sym
        actions = []
        for r, c in rec['sampled_coords']:
            for sign in (-1, 1):
                g = grid.clone()
                g[0, 0, r, c] += sign * LOCK['eps']
                row, sy = probe(exp, g, q)
                actions.append(dict(r=r, c=c, sign=sign, **row, V=base['J'] - row['J'], **flips(sy, sym)))
        scans.append(dict(scale_q8=q, base=base, actions=actions))
        values.append([a['V'] for a in actions])
        print(f'  {exp.name} q={q:+d} base={base["J"]:.7f} 32 actions', flush=True)
    for s in scans:
        s['base_vs_zero'] = flips(bases[s['scale_q8']], bases[0])
    v = np.array(values).reshape(7, 16, 2)
    err = float(np.abs(v[3] - old_values(rec, 'E0')).max())
    if not np.isfinite(v).all() or err > 1e-5:
        raise RuntimeError(f'{exp.name}: 尺度零未复现 E0 或数值非法 {err}')
    moments = []
    for a, series in zip(scans[3]['actions'], v.reshape(7, -1).T, strict=True):
        moments.append(dict(r=a['r'], c=a['c'], sign=a['sign'], mean=float(series.mean()),
                            variance=float(series.var()), positive_scales=int((series > 0).sum())))
    return scans, moments, v, err


def check_replay(row, ref):
    for key in ('actual_bytes', 'scale_q8', 'rd_stream_total', 'lpips', 'dists'):
        if abs(row[key] - ref[key]) > 1e-6:
            raise RuntimeError(f'35E 复现失败 {key}: {row[key]} != {ref[key]}')


@torch.no_grad()
def joint(args, exp, grid, net, rec, old, v):
    rows, choices, cache = {}, {}, {}
    coords = rec['sampled_coords']
    for ov in (0, 2):
        name = f'upd0_{ov}'
        row, trace = e.s33.measure_compact_with_trace(args, exp, name, 'hz', net, ov)
        check_replay(row, old[name])
        injected, tr = e.measure_oracle_cached(args, exp, f'base_grid_{ov}', s32.expand8(grid),
                                               overhead=ov, uniform_cache=cache, keep_bin=True)
        e.s33.assert_oracle_hz_equivalence(injected, tr, row, trace, name)
        if (exp.out / f'{name}.bin').read_bytes() != (exp.out / f'base_grid_{ov}.bin').read_bytes():
            raise RuntimeError('Antithetic 码流与缓存底图不一致')
        rows[name] = row
    scores = {'F0': old_values(rec, 'E0'), 'F1': v[2:5].mean(0), 'F2': v[1:6].mean(0),
              'F3': v.mean(0), 'F4': v.mean(0) - LOCK['beta'] * v.std(0), 'E2': old_values(rec, 'E2')}
    for name, pred in scores.items():
        du = e.build_subset_oracle_delta_u(coords, *pred.T, eps=LOCK['eps'], eta=LOCK['eta'],
                                           top_k=LOCK['top_k'], device=grid.device)
        for j in range(4):
            label = name if not j else f'{name}_rand{j}'
            seed = 35600 + args.seed + 10 * rec['img_idx'] + j - 1 if j else None
            change = du if not j else e.matched_random_on_subset(coords, du, seed)
            if not torch.equal(du.flatten().sort().values, change.flatten().sort().values):
                raise RuntimeError('随机对照的动作多重集不一致')
            g = s35.compose_residual_grid8(grid, change, clamp_val=0.5)
            u = s32.expand8(g)
            choices[label] = dict(seed=seed, signs=[int(change[0, 0, r, c].sign()) for r, c in coords],
                                  spread=float((u - s32.expand8(grid)).std(unbiased=False)))
            for ov in (0, 2):
                key = f'{label}_{ov}'
                row, _ = e.measure_oracle_cached(args, exp, key, u, overhead=ov, uniform_cache=cache, keep_bin=True)
                if name in ('F0', 'E2') and not j:
                    src = 'E0' if name == 'F0' else name
                    check_replay(row, old[f'ora_{src}_topk8_eta050_{ov}'])
                rows[key] = row
    return rows, choices


def main():
    parser = e.build_parser()
    parser.add_argument('--stage35e-raw', type=Path, required=True)
    args = parser.parse_args()
    args.teacher_start = 'warm'
    e.validate_args(parser, args)
    if (args.n_images, args.n_coords, args.seed, args.fd_eps, args.checkpoint_lambda, args.rate_weight,
            args.lpips_weight, args.dists_weight, args.byte_tolerance) != (8, 16, 231, 0.03, 1.8, 1.8, 1., 1., 8):
        parser.error('35F 只接受预锁定配置')
    if sha(args.stage35e_raw) != E_SHA:
        raise RuntimeError('35E 原始文件 SHA256 与锁定版本不同')
    data = json.loads(args.stage35e_raw.read_text())
    fp = e.s34.compute_fingerprints(args)
    cfg = dict(lock=LOCK, fingerprints=fp, seed=args.seed, source_sha256=sha(Path(__file__)),
               stage35e_source_sha256=sha(Path(e.__file__)), device=torch.cuda.get_device_name())
    path = args.output / 'config.json'
    if args.resume:
        if json.loads(path.read_text()) != cfg:
            raise RuntimeError('续跑配置不符')
    else:
        args.output.mkdir(parents=True)
        save(path, cfg)
    print('[35F LOCK]', json.dumps(LOCK), flush=True)
    prepared = free.prepare(args)
    items, _ = s35.load_and_verify_action_dataset(args.teacher_bank_dir, args.teacher_bank_dir / 'manifest.json',
                                                  args, fp, prepared[0], expected_role='train_only')
    net = s35.load_base(args, prepared)
    records, seen = [], set()
    for i, (item, rec, old) in enumerate(zip(items[:8], data['per_image_records'], data['oracle_rows'], strict=True)):
        coords = rec['sampled_coords']
        if (rec['img_idx'] != i or rec['image'] != item['name'] or old['image'] != item['name'] or
                any(item['meta'][k] != rec['crop_meta'][k] for k in ('name', 'x', 'y', 'crop_seed')) or
                len(set(map(tuple, coords))) != 16 or coords != [[c['r'], c['c']] for c in rec['cells']]):
            raise RuntimeError('35E 裁块或动作索引不一致')
        folder = args.output / f'img_{i:02d}'
        path = folder / 'record.json'
        if args.resume and path.exists():
            result = json.loads(path.read_text())
            if (result['image'] != rec['image'] or len(result['streams']) != 50 or
                    any(sha(folder / k) != h for k, h in result['bin_sha256'].items())):
                raise RuntimeError('断点记录损坏')
        else:
            exp = s35.crop_experiment(args, prepared, item, folder, seen)
            grid = item['base_grid'].to(prepared[2]).float()
            scans, moments, v, err = scan(exp, grid, rec)
            streams, choices = joint(args, exp, grid, net, rec, old, v)
            result = dict(image=item['name'], crop=rec['crop_meta'], coords=coords, grid=grid.flatten().tolist(),
                          e0_max_error=err, E0=old_values(rec, 'E0').tolist(), E2=old_values(rec, 'E2').tolist(),
                          scales=scans, moments=moments, native=exp.native_row, streams=streams, choices=choices,
                          bin_sha256={p.name: sha(p) for p in sorted(folder.glob('*.bin'))})
            save(path, result)
            del exp
        records.append(result)
        print(f'[35F {i+1}/8] {item["name"]} round trips and replay passed', flush=True)
    save(args.output / 'actions_raw.json', {'records': records})
    print('STAGE 35F MEASUREMENTS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
