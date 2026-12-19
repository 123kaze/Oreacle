#!/usr/bin/env python3
"""Locked full-resolution OneDC confirmation. One process per checkpoint, no fitting."""
import argparse
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import torch


SRC = Path(__file__).resolve().parent
SOURCES = '9e3345fe81c64fa02bc33c2a7a7aea47b5f0172d0f75690f607b41676247c25b'
HISTORY = '19e8d1d34aec5978e98b7b420432449ea28904f58f462bc137fe55cb0abd90e4'
PIEAPP = '0937b01480c7a637ae3018af755faa8ecde4788b52bb246b7ae62cf96fb6baf0'
SEEDS = (231, 1231, 2231, 3231)
RATES = ('1.8', '2.9', '4.6')
SLOTS = (0, *range(3, 16))
SEARCHES = {'Global14': None, **{f'R14_{seed}': seed for seed in SEEDS}}
J = 'rd_stream_total'


def sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, SRC/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = sibling('bench38', '38_onedc_benchmark.py')
sources = sibling('sources40', '40_onedc_sources.py')
c, b = bench.c, bench.b
sha = c.base.sha256


def templates(seed, sigma):
    grids = []
    for k in SLOTS[1:]:
        generator = torch.Generator().manual_seed(seed + 36000 + k)
        raw = torch.randn((1, 1, 8, 8), generator=generator, dtype=torch.float32)
        grid, degenerate, _ = b.safe_normalize_to_std32(raw, sigma)
        if degenerate:
            raise RuntimeError('Degenerate spatial template')
        grids.append(grid)
    return torch.stack(grids)


def protocol(root, inputs, args, dirs):
    old = root/'stage38-v1-native/locked.json'
    if sha(old) != HISTORY:
        raise ValueError('Stage 38 reference changed')
    ref = c.read(old)
    for name, digest in ref['code'].items():
        if sha(SRC/name) != digest:
            raise ValueError(f'Expected the frozen Stage 38 code: {name}')
    for path, digest in ref['configs'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Codec configuration changed')
    # Lock the entire manifest up front. Verify each PNG before use so the second
    # stratum can finish uploading while the first one is already being encoded.
    if sha(inputs/'sources.json') != SOURCES:
        raise ValueError('Confirmation manifest changed')
    images = c.read(inputs/'sources.json')['images']
    if len(images) != 60 or len({im['rgb_sha256'] for im in images}) != 60:
        raise ValueError('Incomplete or duplicate confirmation set')
    if sha(SRC/'40_onedc_sources.py') != c.read(inputs/'sources.json')['source_code_sha256']:
        raise ValueError('Source preparation script changed')
    if any(bench.filespec(dirs[r], r) != ref['weights'][r] for r in RATES):
        raise ValueError('Not the locked official checkpoints')
    path = args.bank_manifest.parent/'bank_R.pt'
    if sha(args.bank_manifest) != ref['bank_manifest'] or sha(path) != ref['banks']['R']:
        raise ValueError('Calibration changed')
    sigma = c.read(args.bank_manifest)['sigma_med_abs_u_star']
    original = torch.load(path, map_location='cpu', weights_only=True)['templates_13']
    if not torch.equal(original, templates(231, sigma)):
        raise ValueError('Seed 231 no longer generates the frozen R templates')
    hashes = {str(seed): b.tensor_sha256(templates(seed, sigma)) for seed in SEEDS}
    code = {name: sha(SRC/name) for name in [*ref['code'], '16_div2k_split.py',
                                             '40_onedc_sources.py', Path(__file__).name]}
    return dict(protocol='41-native-3B-v1', code=code, stage38=HISTORY, sources=SOURCES,
                images=images, rates=list(RATES), weights=ref['weights'],
                vae=sha(args.vae/'diffusion_pytorch_model.safetensors'), torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), geometry=ref['pad'],
                methods=['Native', *SEARCHES], seeds=SEARCHES, slots=list(SLOTS),
                bank_R=ref['banks']['R'], sigma=sigma, templates=hashes,
                header='Native 0B; others int16 Q8 + uint8 slot (Global always 0), shared method/seed',
                objective='LPIPS + DISTS + checkpoint_lambda * complete bpp, RGB8, valid pixels',
                selection='min (J, abs byte error, slot, abs scale, scale) within +/-8 B of Native; no fallback',
                sensitivity='also log winners within max(8,ceil(1% target)) and without band (not deployed)',
                budget='14 reconstructions, <=252 trial encodes incl replay, plus 1 audited final decode per search',
                global_search='uniform Q8 -16..16; retain 0 and 13 other closest by (abs byte error, abs scale, scale)',
                spatial_search='Stage19 match_bytes per slot, including uniform; no heads or per-image seed choice',
                timing='synchronized; charge Native target once per method, all probes/replays, syntheses, metrics, selection and final write; exclude separate decode audit',
                primary='R14_231 minus Global14 J, average three rates per image, equal stratum weights; paired stratified bootstrap 10000 seed 41000; negative favors R14',
                secondary='vs Native, each seed separately, by rate and stratum; PSNR, MS-SSIM, PieAPP post-selection only; common-support PCHIP and log-linear sensitivity',
                pieapp_sha256=PIEAPP)


def prepare(args, frozen, rate):
    # The historical split is not a dependency of inference on the 60 new RGB sources.
    args.checkpoint_lambda = args.rate_weight = float(rate)
    for name, digest in frozen['weights'][rate].items():
        if sha(args.checkpoint_dir/name) != digest:
            raise RuntimeError(f'Changed {rate} weight: {name}')
    model, dev = c.base.load_model(args)
    model.freeze_codec = model.freeze_codec_encoder = False
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('OneDC must be frozen')
    sys.path.append(str(args.iqa_packages.resolve()))
    import pyiqa
    metrics = {key: pyiqa.create_metric(key, as_loss=True, device=dev, **kw).net.eval().requires_grad_(False)
               for key, kw in [('lpips', {}), ('dists', {}), ('ms_ssim', {'test_y_channel': False})]}
    lut = c.free.spatial.entropy_lut(model.codec_model.gaussian_encoder)
    return None, model, dev, metrics, lut, None


def bank_from_lock(frozen, name, device):
    seed = frozen['seeds'][name]
    if seed is None:
        return None
    grids = templates(seed, frozen['sigma'])
    if b.tensor_sha256(grids) != frozen['templates'][str(seed)]:
        raise ValueError('Template digest changed')
    return grids.to(device)


def allocation(codec, lut, bank, k, scale):
    if k not in SLOTS or (k and bank is None):
        raise ValueError('Invalid action in this protocol')

    def control(h, z, mu0=None, sigma0=None):
        if k == 0:
            return torch.zeros_like(h.float())
        grid = b.resize_centered_grid(bank[k-3], z.shape[-2:])
        return b.s32.expand8(grid, h.shape[-2:])

    return b.s35.CausalPriorAllocation(codec, lut, control, scale)


def decode(model, lut, bank, raw):
    scale, k, body = b.unpack_3b(raw)
    alloc = allocation(model.codec_model, lut, bank, k, scale)
    with alloc.attach():
        rgb = model.decode(stream=body)
    return rgb, alloc.prior.trace


def decode_file(model, lut, frozen, name, path, dev):
    # No source, selected grid, latent, trace or cached encoder state is passed here.
    raw = path.read_bytes()
    if name == 'Native':
        return model.decode(stream=raw), None
    return decode(model, lut, bank_from_lock(frozen, name, dev), raw)


def rgb_hash(rgb):
    pixels = (c.free.rgb01(rgb) * 255 + .5).floor().to(torch.uint8)
    return hashlib.sha256(pixels.contiguous().cpu().numpy().tobytes()).hexdigest()


def key(row):
    return (row[J], abs(row['byte_error']), row['cand_idx'], abs(row['scale_q8']), row['scale_q8'])


def search(exp, frozen, name, bank):
    dev = exp.ref.device
    start = c.clock(dev)
    probes = []

    def encode(k, s):
        alloc = allocation(exp.codec, exp.lut, bank, k, s)
        data = b.pack_3b(s, k, exp.encode_body(alloc))
        probes.append([k, s, len(data)])
        return data, alloc.prior.trace

    def choices():
        if bank is None:
            sweep = {s: encode(0, s)[0] for s in range(-16, 17)}
            ranked = sorted((s for s in sweep if s), key=lambda s: (abs(len(sweep[s])-exp.target), abs(s), s))
            for s in [0, *ranked[:13]]:
                yield 0, s, sweep[s]
        else:
            for k in SLOTS:
                s, (data,), _ = b.rate.match_bytes(lambda q: encode(k, q)[:1], exp.target)
                yield k, s, data

    rows, winner, chosen, picture = [], None, None, None
    for k, s, expected in choices():
        raw, trace = encode(k, s)
        if raw != expected or b.unpack_3b(raw)[:2] != (s, k):
            raise RuntimeError('Non-reproducible candidate')
        t0 = c.clock(dev)
        rgb, decoded = decode(exp.model, exp.lut, bank, raw)
        dec = c.clock(dev) - t0
        b.rate.verify_trace(trace, decoded)
        t0 = c.clock(dev)
        row = exp.score(rgb, raw[3:], 3)
        row.update(b.s32.stream_rd(exp.args, row))
        row.update(cand_idx=k, scale_q8=s, decode_wall_sec=dec, metric_wall_sec=c.clock(dev)-t0,
                   rgb8_sha256=rgb_hash(rgb), stream_sha256=hashlib.sha256(raw).hexdigest(),
                   feasible=abs(row['byte_error']) <= 8, roundtrip_exact=True)
        if row['actual_bytes'] != len(raw) or not math.isfinite(row[J]):
            raise RuntimeError('Invalid candidate rate or score')
        rows.append(row)
        if row['feasible'] and (winner is None or key(row) < key(winner)):
            winner, chosen, picture = row, raw, rgb
        del trace, decoded, rgb
    if winner is None or len(rows) != 14 or len(probes) > 252:
        raise RuntimeError(f'{name}: byte band or budget violation')
    path = bench.stream_path(exp.out, name)
    path.write_bytes(chosen)
    elapsed = c.clock(dev) - start
    t0 = c.clock(dev)
    independent, _ = decode_file(exp.model, exp.lut, frozen, name, path, dev)
    audit_sec = c.clock(dev)-t0
    if not torch.equal(independent, picture) or path.read_bytes() != chosen:
        raise RuntimeError('Independent decode mismatch')
    wider = max(8, math.ceil(exp.target * .01))
    eligible = [r for r in rows if r['feasible']]
    return dict(winner, candidates=rows, search_trials=len(probes), trials_k_q8_bytes=probes,
                unique_probes=len({(k, s) for k, s, _ in probes}), reconstructions=len(rows),
                unique_rgb8=len({r['rgb8_sha256'] for r in rows}), feasible_count=len(eligible),
                unique_feasible_rgb8=len({r['rgb8_sha256'] for r in eligible}),
                wider_index=rows.index(min((r for r in rows if abs(r['byte_error']) <= wider), key=key)),
                unbounded_index=rows.index(min(rows, key=key)), overhead=3, search_sec=elapsed,
                decode_sec=winner['decode_wall_sec'], independent_verified=True, independent_decode_sec=audit_sec)


@torch.no_grad()
def measure(args, prepared, frozen, banks, inputs, source, folder, i):
    dev = prepared[2]
    start = c.clock(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    path = inputs/source['dataset']/source['name']
    exp = bench.experiment(args, prepared, dict(source, path=str(path)), folder)
    native = bench.native_timing(exp, source['seed'])
    native.update(rgb8_sha256=rgb_hash(exp.native_rgb), stream_sha256=sha(folder/'native.bin'),
                  peak_allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20, signaling_bpp=0.)
    results = {'Native': native}
    order = list(SEARCHES)
    order = order[i % len(order):] + order[:i % len(order)]
    for name in order:
        torch.cuda.reset_peak_memory_stats(dev)
        row = search(exp, frozen, name, banks[name])
        row.update(encode_sec=native['encode_sec']+row['search_sec'], signaling_bpp=24/row['valid_pixels'],
                   peak_allocated_mib=max(native['peak_allocated_mib'], torch.cuda.max_memory_allocated(dev)/2**20))
        results[name] = row
    return dict(source=source, rate=args.checkpoint_lambda, search_order=order,
                methods={k: results[k] for k in frozen['methods']}, wall_sec=c.clock(dev)-start)


def run(root, run_dir, rate):
    inputs, out = run_dir/'inputs', run_dir/'results'
    args = c.options(root, out)
    dirs = {'1.8': args.checkpoint_dir, '2.9': root/'lambda29-verified', '4.6': root/'lambda46-verified-gyE0Sy'}
    print(f'[41 {rate}] locking 60 sources, protocol and checkpoints', flush=True)
    frozen = protocol(root, inputs, args, dirs)
    c.lock(out/'locked.json', frozen)
    identity = c.digest(frozen)
    print(f'[41 {rate}] lock={identity} loading frozen OneDC', flush=True)
    args.checkpoint_dir = dirs[rate]
    prepared = prepare(args, frozen, rate)
    banks = {name: bank_from_lock(frozen, name, prepared[2]) for name in SEARCHES}
    completed = []
    for i, source in enumerate(frozen['images']):
        with sources.Image.open(inputs/source['dataset']/source['name']) as im:
            if (im.format != 'PNG' or im.mode != 'RGB' or [0, 0, *im.size] != source['crop_xywh']
                    or sources.identity(im) != source['rgb_sha256']):
                raise ValueError(f"Source mismatch: {source['name']}")
        path = bench.record_file(out, rate, source)
        if not path.exists():
            print(f"[41 {rate}] encoding {i+1}/60 {source['name']}", flush=True)
            result = measure(args, prepared, frozen, banks, inputs, source, path.parent, i)
            c.save(path, dict(result, lock=identity))
        record = c.read(path)
        if (record['source'] != source or record['rate'] != float(rate) or record['lock'] != identity or
                list(record['methods']) != frozen['methods']):
            raise RuntimeError(f'Incompatible record: {path}')
        for name, row in record['methods'].items():
            stream = bench.stream_path(path.parent, name)
            n = stream.stat().st_size
            if (sha(stream) != row['stream_sha256'] or n != row['actual_bytes'] or
                    row['bpp'] != 8*n/(source['width']*source['height']) or abs(row['byte_error']) > 8):
                raise RuntimeError(f'Invalid stream: {stream}')
        completed.append(sha(path))
        print(f"[41 {rate}] saved {i+1}/60 {source['name']} {record['wall_sec']:.2f}s", flush=True)
    c.lock(out/rate/'complete.json', dict(lock=identity, records=completed))
    print(f'[41 {rate}] complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--rate', choices=RATES, required=True)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    with c.exclusive(cli.run_dir/'results'):
        run(cli.root, cli.run_dir, cli.rate)
