#!/usr/bin/env python3
"""Stage 44 v2: single-release, full-resolution DiffEIC SQ02 pilot, no training."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

SRC = Path(__file__).resolve().parent
PROTOCOL = '44-diffeic-sq02-v2'
COMMIT = '9c21915746d37b144f980bb35e144ec9c0977de9'
TREE = 'aaeb8e83b959adf57891cf2d41e9bf0aa6c30d36a0466410c21e332d9303d0b8'
CONFIG = '4383a38bbf94eeba92cb69c1784cea20bb11de95b11e76d6d7b87fcd60bae2cd'
MANIFEST = 'd5f8a09c821a1424b3b673efdfa9724f8e66f02c81e6b681aa694ed068ea9eb4'
HELPERS = {
    '08_diffeic_baseline_smoke.py': '7697704acb5d0d7ff5ad24b28420af4f7a805795bab23b760db3fa5db6936de5',
    '09_diffeic_entropy_gate.py': 'c2c0db15d738f6c5d64029fea7123efe84f969d56d5b252c0cd7fa2bfa2fdb9d',
    '12_diffeic_spatial_quantization.py': 'a1d933ea02e6262d3c1e14f5c5d207339614ffcd1749bf0c715a545b2c899db2',
    '13_diffeic_rate_matching.py': 'a2aa6cd520623344e52ee48758761b44b33fa1a706c0fcbbf85754a247bb377d',
    '43_onedc_independent_perceptual.py': '395ff5fbebf8b1dafd80ed0ce676c0482c3a573530af55afca904fcc031ca7ee',
    '44_diffeic_cross_model_pilot.py': '43361f7bc8b74685631bf46c64ec7513aef04f0d56897729d65416b53af08add',
}
MERGED = 'diffeic-1_2_4-state.pt'
MERGED_SHA = 'bebcdd27450008a323af1672d3dd506b6fbacf9def60dba58299729aa8d1c479'
SD = 'v2-1_512-ema-pruned.ckpt'
LC = 'lc.ckpt'
IQA = {
    'DISTS_weights-f5e65c96.pth': 'f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218',
    'LPIPS_v0.1_alex-df73285e.pth': 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0',
    'alexnet-owt-7be5be79.pth': '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
    'vgg16-397923af.pth': '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0',
}
PIE_IMPL = '20abd6df7d8f6aa2ec6fba922296971c45d57fafeb25ca1ef6e956a01cb08699'
NATIVE, UNIFORM, ENTROPY = METHODS = ('Native', 'UniformSQ02_control', 'EntropySQ02_fixed')
PROXY, BETA, STEPS, TOLERANCE = 'zero_symbol_rollout', 160, 50, 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sibling(name):
    spec = importlib.util.spec_from_file_location('stage_' + name[:-3], SRC / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    require(path.is_file() and sha(path) == expected, f'missing or mismatched file: {path}')


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')


def check_tree(repo):
    # Clean export of the pinned Git tree, not a mutable Git or pycache directory.
    paths = sorted(repo.rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'symlink in upstream export')
    rows = ''.join(f'{p.relative_to(repo).as_posix()} {sha(p)}\n' for p in paths if p.is_file())
    require(hashlib.sha256(rows.encode()).hexdigest() == TREE, 'DiffEIC export differs from pinned Git tree')
    check(repo / 'configs/model/diffeic.yaml', CONFIG)


def verify_merge(base, root, torch):
    """Run the original restricted merge but compare in memory instead of writing 5 GiB."""
    check(root / MERGED, MERGED_SHA)

    def compare(expected, unused):
        actual = torch.load(root / MERGED, map_location='cpu', weights_only=True, mmap=True)
        require(len(actual) == 2154 and expected.keys() == actual.keys(), 'wrong merged keys')
        for prefix, count in [('control_model.', 349), ('preprocess_model.', 563)]:
            require(sum(k.startswith(prefix) for k in actual) == count, prefix)
        for key, x in expected.items():
            y = actual[key]
            require(x.dtype == y.dtype and x.shape == y.shape and torch.equal(
                x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)), f'merge mismatch: {key}')

    with tempfile.TemporaryDirectory() as tmp, patch.object(torch, 'save', side_effect=compare) as save:
        base.prepare(root / SD, root / LC, Path(tmp) / 'comparison-only')
        save.assert_called_once()


def prepare(args):
    for name, expected in HELPERS.items():
        check(SRC / name, expected)
    v1 = sibling('44_diffeic_cross_model_pilot.py')
    base = sibling('08_diffeic_baseline_smoke.py')
    pie = sibling('43_onedc_independent_perceptual.py')
    check_tree(args.repo)
    check(args.inputs / 'sources.json', MANIFEST)
    errors = []
    sources = v1.verify_pilot_sources(args.inputs / 'sources.json', args.inputs, errors)
    require(not errors and sources['count'] == 8, str(errors))
    images = [{k: v for k, v in row.items() if k != 'path'} for row in sources['images']]
    for name, expected in IQA.items():
        check(args.torch_home / 'hub/checkpoints' / name, expected)
    check(args.pieapp, pie.WEIGHT_SHA)
    os.environ.update(TORCH_HOME=str(args.torch_home.resolve()), HF_HUB_OFFLINE='1',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import torch
    from importlib.metadata import version
    from pyiqa.archs.pieapp_arch import PieAPP
    check(Path(inspect.getfile(PieAPP)), PIE_IMPL)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    # Upstream resets cudnn.deterministic before f_c and the final decoder.
    # Enforce determinism globally, including those transpose convolutions.
    torch.use_deterministic_algorithms(True)
    verify_merge(base, args.weights, torch)
    lock = dict(protocol=PROTOCOL, release='DiffEIC 1_2_4', upstream_commit=COMMIT, export_sha256=TREE,
                config_sha256=CONFIG, manifest_sha256=MANIFEST, images=images, methods=list(METHODS),
                assets={SD: base.SD_SHA256, LC: base.LC_SHA256, MERGED: MERGED_SHA},
                merge='08: SD then lc.ckpt (563 preprocess + 349 control), all 2154 tensors bitwise verified',
                helpers=HELPERS, runner_sha256=sha(Path(__file__)), iqa=IQA, pieapp=pie.WEIGHT_SHA,
                pieapp_impl=PIE_IMPL, metrics=v1.postselection_metric_plan()['hooks'],
                proxy=PROXY, beta_q8=BETA, tolerance=TOLERANCE, header_bytes=14,
                selection='13.match_bytes vs UniformSQ02(scale=0); all pairs retained; no IQA selection',
                geometry='full RGB, bottom/right zeros to 64, valid crop and uint8 truncation',
                sampler='DDPM fixed_small, empty text, guidance 1, reset image seed for every arm', steps=STEPS,
                precision='float32 TF32 enabled, full-context torch SDPA, no xformers',
                deterministic_algorithms=True, cublas_workspace=':4096:8',
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, python=sys.version,
                versions={k: version(k) for k in ['torch', 'pyiqa', 'compressai', 'pytorch-lightning', 'numpy', 'pillow']})
    return lock, v1, base, pie, PieAPP


def full_attention(model, torch):
    """Same softmax attention, without materializing the full CLIC N x N score matrix."""
    from ldm.modules.attention import CrossAttention
    from ldm.modules.diffusionmodules.model import AttnBlock
    from types import MethodType
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def cross(layer, x, context=None, mask=None):
        require(mask is None, 'unexpected attention mask')
        kv = x if context is None else context

        def heads(z):
            return z.reshape(*z.shape[:2], layer.heads, -1).transpose(1, 2)

        out = sdpa(heads(layer.to_q(x)), heads(layer.to_k(kv)), heads(layer.to_v(kv)), scale=layer.scale)
        return layer.to_out(out.transpose(1, 2).flatten(2))

    def vae(layer, x):
        norm = layer.norm(x)
        q, k, v = [op(norm).flatten(2).transpose(1, 2).contiguous()[:, None] for op in (layer.q, layer.k, layer.v)]
        return x + layer.proj_out(sdpa(q, k, v)[:, 0].transpose(1, 2).reshape_as(x))

    checked = set()
    for layer in model.modules():
        kind = type(layer)
        if kind not in (CrossAttention, AttnBlock):
            continue
        forward = MethodType(cross if kind is CrossAttention else vae, layer)
        if kind not in checked:
            shape = (1, 64, layer.to_q.in_features) if kind is CrossAttention else (1, layer.in_channels, 8, 8)
            x = torch.randn(shape, device=model.device)
            context = [torch.randn(1, 32, layer.to_k.in_features, device=model.device)] if kind is CrossAttention else []
            torch.testing.assert_close(forward(x, *context), layer(x, *context), atol=.003, rtol=.003)
            checked.add(kind)
        layer.forward = forward
    require(len(checked) == 2, 'unexpected DiffEIC attention modules')


def select_sq02(rate, codec, pixels, analysis, lut, native, folder):
    """Choose by real framed bytes only. Save every probe size, replay both selected encodes."""
    _, y, z_strings, shape = analysis
    proxy = rate.proxy_from_z(codec, z_strings, shape, PROXY, lut)
    h, w = pixels.shape[:2]

    def encode(mode, scale):
        cfg = rate.sq.Quantization(mode, scale, BETA if mode == 'entropy' else 0)
        state = rate.run_codec(codec, z_strings, shape, cfg, proxy, y=y)
        data = rate.framed_payload(shape, state, z_strings, cfg, PROXY, (w, h))
        return data, state, cfg

    control, uniform, u_cfg = encode('uniform', 0)
    require(control[14:] == native.read_bytes(), 'uniform body is not byte-identical to Native')
    probes = []

    def probe(scale):
        data, _, _ = encode('entropy', scale)
        probes.append([scale, len(data)])
        return len(data), data

    scale, (_, best), count = rate.match_bytes(probe, len(control))
    data, entropy, e_cfg = encode('entropy', scale)
    require(count == len(probes) and data == best, 'SQ02 encoder replay differs')
    states = {}
    for name, payload, state, cfg in [(UNIFORM, control, uniform, u_cfg), (ENTROPY, data, entropy, e_cfg)]:
        path = folder / (name + '.bin')
        with path.open('xb') as f:
            f.write(payload)
        require(path.read_bytes() == payload, 'SQ02 file mismatch')
        states[name] = (state, cfg)
    return states, probes


def decode_hint(model, rate, lut, path, selected, size, torch):
    if selected is None:
        return model.apply_condition_decompress(str(path)), {}
    codec = model.preprocess_model
    decoded, cfg, wh = rate.decode_file(codec, path, lut)
    encoded, expected = selected
    require(cfg == expected and wh == size, 'SQ02 header mismatch')
    for key in ('y_hat', 'z_hat', 'delta', 'proxy'):
        require(torch.equal(encoded[key], decoded[key]), f'SQ02 {key} mismatch')
    hashes = {key: decoded[key] for key in ('symbol_sha256', 'cdf_index_sha256')}
    require(all(val == encoded[k] for k, val in hashes.items()), 'SQ02 symbol/index mismatch')
    hint = codec.decoder(decoded['y_hat'], codec.f_c(decoded['z_hat']))
    return hint, dict(**hashes, roundtrip_exact=True, scale_q8=cfg.scale_q8, beta_q8=cfg.beta_q8,
                      log2_step_std=float(decoded['delta'].log2().std(unbiased=False)))


def reconstruct(model, hint, source, torch):
    from model.spaced_sampler import SpacedSampler
    h, w = source['height'], source['width']
    shape = (1, 4, ((h + 63) // 64) * 8, ((w + 63) // 64) * 8)
    require(tuple(hint.shape) == shape and torch.isfinite(hint).all(), 'bad conditioning')
    condition = {'c_latent': [hint], 'c_crossattn': [model.get_learned_conditioning([''])]}
    torch.manual_seed(source['seed'])
    latent = SpacedSampler(model, var_type='fixed_small').sample(
        STEPS, shape, condition, x_T=torch.randn(shape, device=model.device), unconditional_guidance_scale=1.)
    # The sampler retains its conditioning tensors until the caller returns. CLIC
    # full-resolution latents make that unnecessary live memory enough to OOM the
    # VAE decoder on a 24 GiB card; this is lifetime management, not a codec change.
    del condition, hint
    torch.cuda.empty_cache()
    pixels = model.decode_first_stage(latent)
    require(torch.isfinite(pixels).all() and tuple(pixels.shape) == (1, 3, shape[2]*8, shape[3]*8), 'bad decoder RGB')
    return (((pixels[0, :, :h, :w].permute(1, 2, 0) + 1) / 2).clamp(0, 1) * 255).byte().cpu().contiguous()


def score(pixels, outputs, metrics, pie, metric, torch):
    ref = torch.from_numpy(pixels).permute(2, 0, 1)[None]
    pred = {k: rgb.permute(2, 0, 1)[None] for k, rgb in outputs.items()}
    result = pie.measure_pieapp(metric, ref, pred, 'cuda', torch)
    x = ref.cuda().float() / 255.
    for name, rgb in pred.items():
        y = rgb.cuda().float() / 255.
        mse = (rgb.double() - ref.double()).square().mean().item() / 255**2
        values = {key: float(net(y, x).item()) for key, net in metrics.items()}
        values['psnr_db'] = -10 * math.log10(mse)
        require(all(map(math.isfinite, values.values())), 'non-finite IQA')
        result[name].update(values)
    return result


def run_image(args, source, model, rate, lut, v1, base, pie, metric, metrics, torch):
    from PIL import Image
    import numpy as np
    folder = args.out / Path(source['name']).stem
    folder.mkdir()
    with Image.open(args.inputs / source['dataset'] / source['name']) as image:
        require(v1.source_identity(image) == source['rgb_sha256'], 'source changed after lock')
        pixels = np.array(image)
    h, w = pixels.shape[:2]
    native = folder / (NATIVE + '.bin')
    tensor = rate.pixels_tensor(pixels, model.device)
    ph, pw = tensor.shape[-2:]
    bpp, enc = base.measure(torch, lambda: model.apply_condition_compress(tensor, str(native), ph, pw))
    require(native.stat().st_size > 20 and bpp == 8 * native.stat().st_size / (ph*pw), 'bad Native size')
    selected, search = base.measure(torch, lambda: select_sq02(
        rate, model.preprocess_model, pixels, rate.analysis(model, pixels, native), lut, native, folder))
    states, probes = selected
    rows, outputs = {}, {}
    for name in METHODS:
        path = folder / (name + '.bin')
        (hint, info), decode = base.measure(torch, lambda: decode_hint(
            model, rate, lut, path, states.get(name), (w, h), torch))
        rgb, sampling = base.measure(torch, lambda: reconstruct(model, hint, source, torch))
        outputs[name] = rgb
        if name == UNIFORM:
            require(torch.equal(outputs[NATIVE], rgb), 'Native vs control RGB8 replay mismatch')
        image = Image.fromarray(rgb.numpy())
        image.save(folder / (name + '.png'))
        with Image.open(folder / (name + '.png')) as saved:
            require(saved.tobytes() == image.tobytes(), 'PNG round trip')
        total = path.stat().st_size
        rows[name] = dict(**info, complete_bytes=total, header_bytes=0 if name == NATIVE else 14,
                          bpp=8*total/(h*w), stream_sha256=sha(path), rgb_sha256=v1.source_identity(image),
                          decode_hint=decode, diffusion=sampling)
        print(source['name'], name, total, 'bytes', round(sampling['seconds'], 2), 's DDPM', flush=True)
    error = rows[ENTROPY]['complete_bytes'] - rows[UNIFORM]['complete_bytes']
    # Metric scoring is a separate explicit phase. The runner returns RGB8
    # records first; score.py loads the saved images after this process exits.
    return dict(source=source, padded_hw=[ph, pw], native_encode=enc, sq02_encode_search=search,
                entropy_probes=probes, byte_error=error, matched=abs(error) <= TOLERANCE,
                metric_phase='deferred_postselection_cpu', methods=rows)


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    lock, v1, base, pie, _PieAPP = prepare(args)
    import torch
    rate = sibling('13_diffeic_rate_matching.py')
    gate = sibling('09_diffeic_entropy_gate.py')
    require((rate.HEADER.size, rate.BETA_Q8, rate.MATCH_TOLERANCE) == (14, BETA, TOLERANCE), 'SQ02 drift')
    smoke = args.smoke is None
    if not smoke:
        prior = json.loads((args.smoke / 'complete.json').read_text())
        check(args.smoke / 'locked.json', prior['lock_sha256'])
        require(json.loads((args.smoke / 'locked.json').read_text()) == dict(lock, mode='smoke'), 'smoke lock differs')
        require(list(prior['records']) == ['BSDS500_00'], 'bad smoke coverage')
        check(args.smoke / 'BSDS500_00/record.json', prior['records']['BSDS500_00'])
    write(args.out / 'locked.json', dict(lock, mode='smoke' if smoke else 'pilot'))
    lock_hash = sha(args.out / 'locked.json')
    print('Stage 44', args.out.name, 'lock', lock_hash, flush=True)
    model = gate.make_model(argparse.Namespace(repo=args.repo, state=args.weights / MERGED, seed=231))
    require(not any(p.requires_grad for p in model.parameters()), 'unfrozen model')
    codec = model.preprocess_model.gaussian_conditional
    lut = gate.cdf_entropy(codec.quantized_cdf.cpu(), codec.cdf_length.cpu())
    # Perceptual metrics are post-selection only. Keep them on CPU and do
    # not instantiate them during the model's large-image encode/decode loop.
    metrics = None
    metric = None
    records = {}
    with torch.no_grad():
        full_attention(model, torch)
        for source in lock['images'][:1 if smoke else 8]:
            stem = Path(source['name']).stem
            row = run_image(args, source, model, rate, lut, v1, base, pie, metric, metrics, torch)
            if not smoke and not records:
                old = json.loads((args.smoke / stem / 'record.json').read_text())
                for name in METHODS:
                    for key in ('stream_sha256', 'rgb_sha256'):
                        require(row['methods'][name][key] == old['methods'][name][key], 'smoke replay mismatch')
            record = args.out / stem / 'record.json'
            write(record, dict(row, lock_sha256=lock_hash))
            records[stem] = sha(record)
            print('finished', stem, 'entropy minus uniform bytes', row['byte_error'], flush=True)
    check(args.out / 'locked.json', lock_hash)
    write(args.out / 'complete.json', dict(lock_sha256=lock_hash, records=records))
    print('complete', len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'weights', 'inputs', 'torch-home', 'pieapp', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--smoke', type=Path, help='passing one-image run required for pilot; omit to run smoke only')
    run(parser.parse_args())
