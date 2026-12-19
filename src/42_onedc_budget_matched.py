#!/usr/bin/env python3
"""Stage 42: equal-encode-budget spatial versus global search.

This is a new hold-out experiment, separate from Stage 41.  Both methods spend
exactly 210 probe encodes and 14 final replay encodes per image/rate.  They then
decode and score exactly 14 rate-nearest candidates each.  The number of
distinct feasible reconstructions and wall time remain measured outcomes.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import random
import statistics
import sys
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # Source preparation does not need the GPU runtime.
    torch = None


SRC = Path(__file__).resolve().parent
STAGE38_LOCK_SHA = '19e8d1d34aec5978e98b7b420432449ea28904f58f462bc137fe55cb0abd90e4'
STAGE41_SOURCES_SHA = '9e3345fe81c64fa02bc33c2a7a7aea47b5f0172d0f75690f607b41676247c25b'
STAGE41_PROTOCOL = 'OneDC-confirm40-v1'
SALT = 'OneDC-budget42-v1'
# The ordered source rows were fixed before any Stage 42 codec run.
STAGE42_IMAGES_SHA = 'b39104fc9c6e29adc8301e17b212640e0b7401fde12bc79750e161650aa83251'
STRATA = ('BSDS500', 'CLICMobile')
SEEDS = (231, 1231, 2231, 3231)
RATES = ('1.8', '2.9', '4.6')
SLOTS = (0, *range(3, 16))
PROBE_BUDGET = 210
DECODE_BUDGET = 14
REPLAY_BUDGET = DECODE_BUDGET
TOTAL_ENCODE_BUDGET = PROBE_BUDGET + REPLAY_BUDGET
Q_MIN, Q_MAX = -256, 256
J = 'rd_stream_total'
METHODS = ['Native', 'Global14_BM', *[f'R14_BM_{seed}' for seed in SEEDS]]


def sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sources40 = sibling('sources40_for_stage42', '40_onedc_sources.py')
if torch is not None:
    bench = sibling('bench38_for_stage42', '38_onedc_benchmark.py')
    c, b = bench.c, bench.b
    sha = c.base.sha256
else:
    bench = c = b = None
    def sha(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()


def file_sha(path):
    return sha(Path(path))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    c.save(Path(path), value)


def templates(seed, sigma):
    grids = []
    for slot in SLOTS[1:]:
        generator = torch.Generator().manual_seed(int(seed) + 36000 + slot)
        raw = torch.randn((1, 1, 8, 8), generator=generator, dtype=torch.float32)
        grid, degenerate, _ = b.safe_normalize_to_std32(raw, sigma)
        if degenerate:
            raise RuntimeError('Degenerate spatial template')
        grids.append(grid)
    return torch.stack(grids)


def source_identity(image):
    return hashlib.sha256(f'{image.width}x{image.height}:'.encode() +
                          image.convert('RGB').tobytes()).hexdigest()


def verify_sources(folder, expected_sha=None):
    folder = Path(folder)
    manifest_path = folder / 'sources.json'
    if expected_sha and file_sha(manifest_path) != expected_sha:
        raise ValueError('Stage 42 source manifest changed')
    plan = read(manifest_path)
    if (plan.get('protocol') != SALT or
            plan.get('stage41_sources_sha256') != STAGE41_SOURCES_SHA or
            plan.get('stage41_manifest_sha256') != STAGE41_SOURCES_SHA or
            plan.get('old_rgb_sha256') != sources40.HISTORY_SHA or
            plan.get('source_helper_sha256') != file_sha(SRC / '40_onedc_sources.py') or
            json_sha(plan.get('images')) != STAGE42_IMAGES_SHA or
            plan.get('source_code_sha256') != file_sha(Path(__file__))):
        raise ValueError('Wrong Stage 42 source protocol, exclusion or source code')
    images = plan.get('images', [])
    if len(images) != 60 or len({row['rgb_sha256'] for row in images}) != 60:
        raise ValueError('Stage 42 requires 60 distinct source identities')
    expected = [('BSDS500', i) for i in range(30)] + [('CLICMobile', i) for i in range(30)]
    from PIL import Image
    for position, (row, (dataset, index)) in enumerate(zip(images, expected, strict=True)):
        expected_name = f'{dataset}_{index:02d}.png'
        if (row['dataset'], row['name'], row['seed']) != (dataset, expected_name, 42000 + position):
            raise ValueError(f'Unexpected Stage 42 source order or seed: {row}')
        path = folder / dataset / row['name']
        with Image.open(path) as image:
            if (image.format != 'PNG' or image.mode != 'RGB' or
                    list(image.size) != [row['width'], row['height']] or
                    [0, 0, *image.size] != row['crop_xywh'] or
                    source_identity(image) != row['rgb_sha256']):
                raise ValueError(f'Changed Stage 42 source: {path}')
    return images


def prepare_sources(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    historical = sources40.history(Path(args.split), Path(args.protocol))
    stage41 = read(args.stage41_manifest)
    if (stage41.get('protocol') != STAGE41_PROTOCOL or
            file_sha(args.stage41_manifest) != STAGE41_SOURCES_SHA or
            stage41.get('old_rgb_sha256') != sources40.HISTORY_SHA or
            len(stage41.get('images', [])) != 60):
        raise ValueError('The Stage 41 manifest is not the locked confirmation set')
    excluded_rgb = {row['rgb_sha256'] for row in stage41['images']}
    seen = set(historical) | excluded_rgb
    selected, excluded, inventory = [], [], {}
    accepted_dhash = []
    archive_paths = {'BSDS500': Path(args.bsds), 'CLICMobile': Path(args.mobile)}
    from PIL import Image
    for dataset in ('BSDS500', 'CLICMobile'):
        entries = list(sources40.members(dataset, archive_paths[dataset]))
        inventory[dataset] = len(entries)
        entries.sort(key=lambda pair: hashlib.sha256(
            f'{SALT}:{dataset}:{pair[0]}'.encode()).digest())
        folder = out / dataset
        folder.mkdir()
        count = 0
        for member, data in entries:
            with Image.open(io.BytesIO(data)) as original:
                if (original.format != ('JPEG' if dataset == 'BSDS500' else 'PNG') or
                        min(original.size) < 64 or max(original.size) > 2048):
                    raise ValueError(f'Unexpected source geometry: {member}')
                image = original.convert('RGB')
            rgb = source_identity(image)
            dh = sources40.dhash(image)
            if rgb in seen or any((dh ^ previous).bit_count() <= 4 for previous in accepted_dhash):
                excluded.append(dict(dataset=dataset, member=member,
                                     why='historical_or_stage41_rgb' if rgb in seen else
                                         'new_set_dhash_le_4'))
                continue
            name = f'{dataset}_{count:02d}.png'
            image.save(folder / name, format='PNG', compress_level=1)
            selected.append(dict(dataset=dataset, name=name, member=member,
                                 source_sha256=hashlib.sha256(data).hexdigest(),
                                 width=image.width, height=image.height,
                                 rgb_sha256=rgb, crop_xywh=[0, 0, image.width, image.height],
                                 seed=42000 + len(selected)))
            seen.add(rgb)
            accepted_dhash.append(dh)
            count += 1
            if count == 30:
                break
        if count != 30:
            raise ValueError(f'Not enough disjoint {dataset} images for Stage 42')
    plan = dict(protocol=SALT, stage41_sources_sha256=STAGE41_SOURCES_SHA,
                stage41_source_protocol=STAGE41_PROTOCOL,
                old_rgb_sha256=sources40.HISTORY_SHA, inventory=inventory,
                archives=sources40.ARCHIVES, excluded=excluded,
                selection='SHA256(salt:dataset:member), ascending; no quality filter',
                screening='exact RGB against historical and Stage 41 identities; dHash <=4 within new set',
                source_code_sha256=file_sha(Path(__file__)),
                source_helper_sha256=file_sha(SRC / '40_onedc_sources.py'),
                stage41_manifest_sha256=file_sha(args.stage41_manifest), images=selected)
    (out / 'sources.json').write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')
    verify_sources(out, file_sha(out / 'sources.json'))
    print(f'Prepared {len(selected)} sources; manifest SHA256 {file_sha(out / "sources.json")}', flush=True)


def lock_protocol(root, inputs, args, dirs):
    if torch is None:
        raise RuntimeError('Stage 42 codec run requires the GPU runtime')
    old_path = Path(root) / 'stage38-v1-native/locked.json'
    if file_sha(old_path) != STAGE38_LOCK_SHA:
        raise ValueError('Stage 38 reference lock changed')
    old = read(old_path)
    for name, digest in old['code'].items():
        if file_sha(SRC / name) != digest:
            raise ValueError(f'Frozen Stage 38 code mismatch: {name}')
    for path, digest in old['configs'].items():
        if file_sha(path) != digest:
            raise ValueError(f'Codec configuration changed: {path}')
    manifest_sha = file_sha(Path(inputs) / 'sources.json')
    images = verify_sources(inputs, manifest_sha)
    if any(bench.filespec(dirs[rate], rate) != old['weights'][rate] for rate in RATES):
        raise ValueError('Official checkpoint hashes do not match the locked Stage 38 assets')
    bank_manifest = args.bank_manifest
    bank_path = bank_manifest.parent / 'bank_R.pt'
    if (file_sha(bank_manifest) != old['bank_manifest'] or
            file_sha(bank_path) != old['banks']['R']):
        raise ValueError('Frozen random-bank assets changed')
    bank_meta = read(bank_manifest)
    sigma = float(bank_meta['sigma_med_abs_u_star'])
    original = torch.load(bank_path, map_location='cpu', weights_only=True)['templates_13']
    if not torch.equal(original, templates(231, sigma)):
        raise ValueError('Frozen seed-231 bank does not match its declared generator')
    seed_hashes = {str(seed): b.tensor_sha256(templates(seed, sigma)) for seed in SEEDS}
    code_names = [*old['code'], '16_div2k_split.py', '40_onedc_sources.py', Path(__file__).name]
    return dict(
        protocol='42-equal-encode-budget-v1',
        stage38_lock_sha256=STAGE38_LOCK_SHA,
        source_manifest_sha256=manifest_sha,
        images=images,
        rates=list(RATES),
        weights=old['weights'],
        code={name: file_sha(SRC / name) for name in code_names},
        configs=old['configs'],
        vae=file_sha(args.vae / 'diffusion_pytorch_model.safetensors'),
        bank_manifest=old['bank_manifest'], bank_R=old['banks']['R'], sigma=sigma,
        seeds=list(SEEDS), templates=seed_hashes, slots=list(SLOTS),
        methods=METHODS,
        byte_match_tolerance=8,
        q8_scale_domain=[Q_MIN, Q_MAX],
        selected_probe_count=DECODE_BUDGET,
        header='Native 0B; search streams use int16 Q8 scale plus uint8 candidate index',
        objective='LPIPS + DISTS + checkpoint_lambda * complete actual bpp, RGB8, valid pixels',
        byte_band='+/-8 actual bytes from Native target; candidate ranking by J then byte error',
        probe_encode_budget=PROBE_BUDGET,
        reconstruction_budget=DECODE_BUDGET,
        replay_encode_budget=REPLAY_BUDGET,
        total_encode_budget=TOTAL_ENCODE_BUDGET,
        global_schedule='adaptive binary locate in [-256,256], then deterministic center-out fill to 210 unique uniform scales',
        spatial_schedule='adaptive binary locate separately for slots 0,3..15, then deterministic center-out fill to 210 unique slot-scale pairs',
        candidate_rule='select the 14 closest-by-byte probe streams for decode/metric; select min J among feasible decoded rows',
        fairness='exactly 210 unique probe encodes + 14 replay encodes + 14 decoded/metric candidates per method; diversity and wall time are measured outcomes',
        timing='Per-method search_sec includes unique probe encodes, replay encodes, candidate decode and metrics, selection, and selected-stream write; one independent saved-stream decode is separately timed and excluded; common Native target encode is recorded separately',
        primary='R14_BM_231 minus Global14_BM, source-level mean over three rates, equal BSDS500/CLICMobile strata, paired bootstrap 10000 seed 42000',
        limitations='Equal encode/decode counts do not equal wall-clock cost; global and spatial operations have different per-encode cost; report wall time and effective unique RGB8 candidates',
    )


def prepare_model(args, frozen, rate):
    args.checkpoint_lambda = args.rate_weight = float(rate)
    for name, digest in frozen['weights'][rate].items():
        if sha(args.checkpoint_dir / name) != digest:
            raise RuntimeError(f'Changed {rate} checkpoint: {name}')
    model, device = c.base.load_model(args)
    model.freeze_codec = model.freeze_codec_encoder = False
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError('The OneDC model must remain frozen')
    sys.path.append(str(args.iqa_packages.resolve()))
    import pyiqa
    metrics = {key: pyiqa.create_metric(key, as_loss=True, device=device, **kw).net.eval().requires_grad_(False)
               for key, kw in [('lpips', {}), ('dists', {}), ('ms_ssim', {'test_y_channel': False})]}
    lut = c.free.spatial.entropy_lut(model.codec_model.gaussian_encoder)
    return None, model, device, metrics, lut, None


def action_allocation(exp, bank, slot, scale):
    if slot not in SLOTS or (slot and bank is None):
        raise ValueError('Invalid budget-matched action')

    @torch.no_grad()
    def control(h, z, mu0=None, sigma0=None):
        if slot == 0:
            return torch.zeros_like(h.float())
        grid = b.resize_centered_grid(bank[slot - 3], z.shape[-2:])
        return b.s32.expand8(grid, h.shape[-2:])

    return b.s35.CausalPriorAllocation(exp.codec, exp.lut, control, scale)


class BudgetLedger:
    def __init__(self, exp, bank, target):
        self.exp = exp
        self.bank = bank
        self.target = target
        self.probes = []
        self.replays = []
        self._probed = set()

    def encode(self, slot, scale, replay=False):
        key = (int(slot), int(scale))
        if not replay:
            if key in self._probed:
                return next(row['raw'] for row in self.probes if (row['slot'], row['scale_q8']) == key)
            if len(self.probes) >= PROBE_BUDGET:
                raise RuntimeError('Probe encode budget exhausted')
            self._probed.add(key)
        allocation = action_allocation(self.exp, self.bank, slot, scale)
        raw = b.pack_3b(scale, slot, self.exp.encode_body(allocation))
        encoded_trace = allocation.prior.trace
        if replay:
            if len(self.replays) >= REPLAY_BUDGET:
                raise RuntimeError('Replay encode budget exhausted')
            self.replays.append(dict(slot=slot, scale_q8=scale, raw=raw,
                                     trace=encoded_trace))
        else:
            self.probes.append(dict(slot=slot, scale_q8=scale, bytes=len(raw), raw=raw))
        return raw

    def binary_locate(self, slot):
        lo, hi = Q_MIN, Q_MAX
        while lo <= hi and len(self.probes) < PROBE_BUDGET:
            scale = (lo + hi) // 2
            raw = self.encode(slot, scale)
            size = len(raw)
            if size == self.target:
                break
            if size > self.target:
                lo = scale + 1
            else:
                hi = scale - 1
        candidates = [row for row in self.probes if row['slot'] == slot]
        if not candidates:
            raise RuntimeError('No scale probe was recorded')
        return min(candidates, key=lambda row: (abs(row['bytes'] - self.target),
                                                 abs(row['scale_q8']), row['scale_q8']))['scale_q8']

    @staticmethod
    def center_order(center):
        return sorted(range(Q_MIN, Q_MAX + 1), key=lambda scale: (
            abs(scale - center), abs(scale), scale))

    def fill(self, centers, slots):
        orders = {slot: iter(self.center_order(centers[slot])) for slot in slots}
        while len(self.probes) < PROBE_BUDGET:
            progressed = False
            for slot in slots:
                for scale in orders[slot]:
                    if (slot, scale) not in self._probed:
                        self.encode(slot, scale)
                        progressed = True
                        break
                if len(self.probes) >= PROBE_BUDGET:
                    break
            if not progressed:
                raise RuntimeError('Could not fill the deterministic probe budget')

    def run_probes(self, global_method):
        slots = (0,) if global_method else SLOTS
        centers = {slot: self.binary_locate(slot) for slot in slots}
        self.fill(centers, slots)
        if len(self.probes) != PROBE_BUDGET:
            raise RuntimeError('Probe budget is not exactly 210')
        return sorted(self.probes, key=lambda row: (
            abs(row['bytes'] - self.target), row['slot'], abs(row['scale_q8']), row['scale_q8']))[:DECODE_BUDGET]


def decode(model, lut, bank, raw):
    scale, slot, body = b.unpack_3b(raw)
    allocation = action_allocation(type('DecodeExperiment', (), {
        'codec': model.codec_model, 'lut': lut})(), bank, slot, scale)
    with allocation.attach():
        rgb = model.decode(stream=body)
    return rgb, allocation.prior.trace


def rgb8_hash(rgb):
    pixels = (c.free.rgb01(rgb) * 255 + .5).floor().to(torch.uint8)
    return hashlib.sha256(pixels.contiguous().cpu().numpy().tobytes()).hexdigest()


def row_key(row):
    return (row[J], abs(row['byte_error']), row['cand_idx'], abs(row['scale_q8']), row['scale_q8'])


def matched_search(exp, frozen, name, bank, global_method):
    device = exp.ref.device
    start = c.clock(device)
    ledger = BudgetLedger(exp, bank, exp.target)
    selected_probes = ledger.run_probes(global_method)
    rows = []
    winner = None
    winner_picture = None
    for probe in selected_probes:
        slot, scale = probe['slot'], probe['scale_q8']
        raw = ledger.encode(slot, scale, replay=True)
        if raw != probe['raw']:
            raise RuntimeError(f'{name}: replay stream changed')
        allocation = action_allocation(exp, bank, slot, scale)
        # Re-decode the replay stream and compare the decoder trace with the
        # trace captured by the replay encoder.
        body = raw[3:]
        t0 = c.clock(device)
        with allocation.attach():
            rgb = exp.model.decode(stream=body)
        decode_sec = c.clock(device) - t0
        encoded_trace = ledger.replays[-1].pop('trace')
        b.rate.verify_trace(encoded_trace, allocation.prior.trace)
        del encoded_trace
        t0 = c.clock(device)
        row = exp.score(rgb, body, 3)
        row.update(b.s32.stream_rd(exp.args, row))
        row.update(cand_idx=slot, scale_q8=scale, decode_wall_sec=decode_sec,
                   metric_wall_sec=c.clock(device) - t0,
                   rgb8_sha256=rgb8_hash(rgb),
                   stream_sha256=hashlib.sha256(raw).hexdigest(),
                   feasible=abs(row['byte_error']) <= 8, roundtrip_exact=True)
        if row['actual_bytes'] != len(raw) or not math.isfinite(row[J]):
            raise RuntimeError(f'{name}: invalid candidate score')
        rows.append(row)
        if row['feasible'] and (winner is None or row_key(row) < row_key(winner)):
            winner = row
            winner_picture = rgb.detach().clone()
        del rgb
    if len(ledger.probes) != PROBE_BUDGET or len(ledger.replays) != REPLAY_BUDGET or len(rows) != DECODE_BUDGET:
        raise RuntimeError(f'{name}: exact budget accounting failed')
    feasible = [row for row in rows if row['feasible']]
    if not feasible or winner is None:
        raise RuntimeError(f'{name}: no decoded candidate in the byte band')
    winner_index = rows.index(winner)
    path = bench.stream_path(exp.out, name)
    selected_raw = ledger.replays[winner_index]['raw']
    path.write_bytes(selected_raw)
    search_sec = c.clock(device) - start
    # One independent decode of the saved winner is audited outside search timing.
    audit_start = c.clock(device)
    audit_rgb, audit_trace = decode(exp.model, exp.lut, bank, path.read_bytes())
    audit_sec = c.clock(device) - audit_start
    if not torch.equal(audit_rgb, winner_picture) or path.read_bytes() != selected_raw:
        raise RuntimeError(f'{name}: final decoder audit was not bit-exact')
    del audit_rgb, audit_trace, winner_picture
    return dict(winner, candidates=rows,
                probe_candidates=[{key: row[key] for key in ('slot', 'scale_q8', 'bytes')}
                                 for row in ledger.probes],
                search_trials=PROBE_BUDGET + REPLAY_BUDGET,
                probe_encodes=len(ledger.probes), replay_encodes=len(ledger.replays),
                total_encode_calls=len(ledger.probes) + len(ledger.replays),
                reconstructions=len(rows),
                feasible_count=len(feasible),
                unique_rgb8=len({row['rgb8_sha256'] for row in rows}),
                unique_feasible_rgb8=len({row['rgb8_sha256'] for row in feasible}),
                unique_probe_streams=len({row['raw'] for row in ledger.probes}),
                unique_probe_bodies=len({row['raw'][3:] for row in ledger.probes}),
                search_sec=search_sec, decoder_audit_verified=True,
                decoder_audit_sec=audit_sec, audit_excluded_from_search_sec=True)


@(torch.no_grad() if torch is not None else (lambda function: function))
def measure(args, prepared, frozen, banks, inputs, source, folder, index):
    device = prepared[2]
    start = c.clock(device)
    torch.cuda.reset_peak_memory_stats(device)
    source_path = Path(inputs) / source['dataset'] / source['name']
    exp = bench.experiment(args, prepared, dict(source, path=str(source_path)), folder)
    native = bench.native_timing(exp, source['seed'])
    native.update(rgb8_sha256=rgb8_hash(exp.native_rgb), stream_sha256=sha(folder / 'native.bin'),
                  peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                  signaling_bpp=0.)
    results = {'Native': native}
    order = METHODS[1:]
    order = order[index % len(order):] + order[:index % len(order)]
    for name in order:
        torch.cuda.reset_peak_memory_stats(device)
        global_method = name == 'Global14_BM'
        bank = None if global_method else banks[name]
        row = matched_search(exp, frozen, name, bank, global_method)
        row.update(encode_sec=native['encode_sec'] + row['search_sec'],
                   signaling_bpp=24 / row['valid_pixels'],
                   peak_allocated_mib=max(native['peak_allocated_mib'],
                                          torch.cuda.max_memory_allocated(device) / 2**20))
        results[name] = row
    return dict(source=source, rate=args.checkpoint_lambda, search_order=order,
                methods={method: results[method] for method in METHODS},
                wall_sec=c.clock(device) - start)


def validate_record(path, record, frozen):
    if record['lock'] != json_sha(frozen) or list(record['methods']) != METHODS:
        raise RuntimeError(f'Incompatible Stage 42 record: {path}')
    for name, row in record['methods'].items():
        stream = bench.stream_path(path.parent, name)
        if sha(stream) != row['stream_sha256'] or stream.stat().st_size != row['actual_bytes']:
            raise RuntimeError(f'Changed Stage 42 stream: {stream}')
        if name != 'Native' and (row['probe_encodes'] != PROBE_BUDGET or
                                 row['replay_encodes'] != REPLAY_BUDGET or
                                 row['total_encode_calls'] != TOTAL_ENCODE_BUDGET or
                                 row['reconstructions'] != DECODE_BUDGET or
                                 len(row['candidates']) != DECODE_BUDGET or
                                 row['feasible_count'] < 1 or abs(row['byte_error']) > 8 or
                                 not row['decoder_audit_verified']):
            raise RuntimeError(f'Budget accounting or byte feasibility mismatch: {stream}')


def run_rate(root, run_dir, rate):
    inputs, output = Path(run_dir) / 'inputs', Path(run_dir) / 'results'
    args = c.options(Path(root), output)
    dirs = {'1.8': args.checkpoint_dir,
            '2.9': Path(root) / 'lambda29-verified',
            '4.6': Path(root) / 'lambda46-verified-gyE0Sy'}
    frozen = lock_protocol(root, inputs, args, dirs)
    c.lock(output / 'locked.json', frozen)
    identity = json_sha(frozen)
    print(f'[42 {rate}] lock={identity} loading frozen model', flush=True)
    args.checkpoint_dir = dirs[rate]
    prepared = prepare_model(args, frozen, rate)
    banks = {}
    for name in METHODS[2:]:
        seed = int(name.rsplit('_', 1)[1])
        grid = templates(seed, frozen['sigma'])
        if b.tensor_sha256(grid) != frozen['templates'][str(seed)]:
            raise RuntimeError(f'Template lock mismatch: {name}')
        banks[name] = grid.to(prepared[2])
    for index, source in enumerate(frozen['images']):
        record_path = bench.record_file(output, rate, source)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        if not record_path.exists():
            print(f'[42 {rate}] encoding {index + 1}/60 {source["name"]}', flush=True)
            result = measure(args, prepared, frozen, banks, inputs, source, record_path.parent, index)
            save(record_path, dict(result, lock=identity))
        record = read(record_path)
        validate_record(record_path, record, frozen)
        print(f'[42 {rate}] saved {index + 1}/60 {source["name"]} {record["wall_sec"]:.2f}s', flush=True)
    record_hashes = sorted(sha(bench.record_file(output, rate, source))
                           for source in frozen['images'])
    if len(record_hashes) != 60:
        raise RuntimeError(f'Stage 42 {rate} completion is missing source records')
    save(output / rate / 'complete.json', dict(lock=identity, n=60, records=record_hashes))
    print(f'[42 {rate}] complete', flush=True)


def bootstrap(values_by_dataset, draws=10000):
    if set(values_by_dataset) != set(STRATA) or any(
            len(values_by_dataset[stratum]) != 30 for stratum in STRATA):
        raise ValueError('The paired bootstrap requires 30 sources in each locked stratum')
    rng = random.Random(42000)
    samples = []
    for _ in range(draws):
        means = []
        for stratum in STRATA:
            values = values_by_dataset[stratum]
            means.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
        samples.append(statistics.mean(means))
    samples.sort()
    return [samples[int(draws * .025)], samples[int(draws * .975)]]


def report(run_dir):
    output = Path(run_dir) / 'results'
    rows_by_rate = {}
    for rate in RATES:
        paths = sorted((output / rate).glob('*/*/record.json'))
        if len(paths) != 60:
            print(f'[42 report] {rate}: {len(paths)}/60 records; waiting', flush=True)
            continue
        rows_by_rate[rate] = [read(path) for path in paths]
    if len(rows_by_rate) != len(RATES):
        return
    summary = dict(protocol=read(output / 'locked.json'), rates={}, primary={})
    expected_sources = {stratum: {f'{stratum}_{i:02d}.png' for i in range(30)}
                        for stratum in STRATA}
    for rate, rows in rows_by_rate.items():
        actual_sources = {stratum: {row['source']['name'] for row in rows
                                    if row['source']['dataset'] == stratum}
                          for stratum in STRATA}
        if (len(rows) != 60 or any(actual_sources[s] != expected_sources[s] for s in STRATA)
                or any(row['rate'] != float(rate) for row in rows)):
            raise RuntimeError(f'Stage 42 report rows are not the locked 60-source set for {rate}')
        locked = read(output / 'locked.json')
        for row in rows:
            if row['lock'] != json_sha(locked):
                raise RuntimeError(f'Stage 42 report found a mismatched lock at {rate}')
            validate_record(bench.record_file(output, rate, row['source']), row, locked)
            for method in METHODS[1:]:
                method_rows = row['methods'][method]
                if (method_rows['probe_encodes'] != PROBE_BUDGET or
                        method_rows['replay_encodes'] != REPLAY_BUDGET or
                        method_rows['total_encode_calls'] != TOTAL_ENCODE_BUDGET or
                        method_rows['reconstructions'] != DECODE_BUDGET or
                        len(method_rows['candidates']) != DECODE_BUDGET or
                        method_rows['feasible_count'] < 1 or abs(method_rows['byte_error']) > 8):
                    raise RuntimeError(f'Stage 42 report found an invalid budget/feasibility row at {rate}')
        marker = read(output / rate / 'complete.json')
        expected_record_hashes = sorted(sha(bench.record_file(output, rate, row['source']))
                                        for row in rows)
        if (marker.get('lock') != json_sha(locked) or marker.get('n') != 60 or
                marker.get('records') != expected_record_hashes):
            raise RuntimeError(f'Stage 42 completion marker does not audit all {rate} records')
        summary['rates'][rate] = {}
        for dataset in (*STRATA, 'macro_equal_stratum'):
            subset = rows if dataset == 'macro_equal_stratum' else [
                row for row in rows if row['source']['dataset'] == dataset]
            if not subset or (dataset == 'macro_equal_stratum' and
                              not all(any(row['source']['dataset'] == d for row in rows)
                                      for d in ('BSDS500', 'CLICMobile'))):
                continue
            values = {}
            for method in METHODS[1:]:
                reference = 'Native' if method == 'Global14_BM' else 'Global14_BM'
                metrics = {}
                for metric in (J, 'lpips', 'dists', 'bpp', 'psnr_db', 'ms_ssim',
                               'search_sec', 'feasible_count', 'unique_feasible_rgb8'):
                    strata = {}
                    for d in ('BSDS500', 'CLICMobile'):
                        current_rows = [row for row in rows if row['source']['dataset'] == d]
                        if dataset != 'macro_equal_stratum':
                            current_rows = [row for row in current_rows if row['source']['dataset'] == dataset]
                        if current_rows:
                            if metric in (J, 'lpips', 'dists', 'bpp', 'psnr_db', 'ms_ssim'):
                                diffs = [row['methods'][method][metric] - row['methods'][reference][metric]
                                         for row in current_rows]
                                strata[d] = statistics.mean(diffs)
                            else:
                                strata[d] = statistics.mean(row['methods'][method][metric] for row in current_rows)
                    metrics[metric] = dict(mean=sum(strata.values()) / len(strata), strata=strata)
                values[method] = metrics
            summary['rates'][rate][dataset] = values
    per_source = {}
    for method in METHODS[2:]:
        grouped = {}
        for dataset in ('BSDS500', 'CLICMobile'):
            by_source = {}
            for rate in RATES:
                for row in rows_by_rate[rate]:
                    if row['source']['dataset'] == dataset:
                        name = row['source']['name']
                        by_source.setdefault(name, []).append(
                            row['methods'][method][J] - row['methods']['Global14_BM'][J])
            grouped[dataset] = [statistics.mean(values) for values in by_source.values()]
        per_source[method] = grouped
        summary['primary'][method] = dict(mean_delta=statistics.mean(
            [statistics.mean(values) for values in grouped.values()]),
            bootstrap95=bootstrap(grouped))
    summary['per_source_three_rate'] = per_source
    save(output / 'summary.json', summary)
    print(f'[42 report] wrote {output / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'report'))
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--rate', choices=RATES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--bsds', type=Path)
    parser.add_argument('--mobile', type=Path)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--stage41-manifest', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        required = ('out', 'bsds', 'mobile', 'split', 'protocol', 'stage41_manifest')
        if any(getattr(args, name) is None for name in required):
            parser.error('prepare requires --out --bsds --mobile --split --protocol --stage41-manifest')
        prepare_sources(args)
        return
    if args.action == 'report':
        if args.run_dir is None:
            parser.error('report requires --run-dir')
        report(args.run_dir)
        return
    if args.run_dir is None:
        parser.error('run requires --run-dir')
    if args.rate is None:
        parser.error('run requires --rate')
    torch.set_num_threads(1)
    with c.exclusive(args.run_dir / 'results'):
        run_rate(args.root, args.run_dir, args.rate)


if __name__ == '__main__':
    main()
