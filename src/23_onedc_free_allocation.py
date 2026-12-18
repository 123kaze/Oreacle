#!/usr/bin/env python3
"""冻结 OneDC，先求逐图自由量化 Oracle，再比较只训练步长头的四种输入。"""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('semantic22', Path(__file__).with_name('22_onedc_semantic_allocation.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 22 阶段')
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
fit, base, rate, spatial = prev.fit, prev.base, prev.rate, prev.spatial
HEADS = ('h', 'z', 'hz', 'h_shuffled_z')
MODES = ('uniform', 'oracle', *HEADS)
MAGIC = b'OQ03'
HEADER = spatial.HEADER
ORACLE_IMAGES = tuple(f'{n:04}.png' for n in range(823, 831))
HEAD_IMAGES = tuple(f'{n:04}.png' for n in range(831, 851))


def rgb01(x):
    return x.float().clamp(-1, 1).add(1).mul(.5)


def centered(x):
    return x - x.mean(dim=(-2, -1), keepdim=True)


def shuffle_z(z):
    # 在 /64 格上打乱位置，保留同一位置的所有通道。随机种子只依赖解码端可见的尺寸。
    cells = z.shape[-2] * z.shape[-1]
    perm = torch.randperm(cells, generator=torch.Generator().manual_seed(23000 + cells))
    return z.flatten(2).index_select(2, perm.to(z.device)).reshape_as(z)


class FreeHead(prev.StepHead):
    def forward(self, h, z, mode):
        if mode == 'z':
            h = torch.zeros_like(h)
        elif mode == 'h':
            z = torch.zeros_like(z)
        elif mode == 'h_shuffled_z':
            z = shuffle_z(z)
        elif mode != 'hz':
            raise ValueError(mode)
        return super().forward(h, z)


class Allocation:
    def __init__(self, codec, lut, mode, control, scale=0):
        self.mode, self.codec, self.control = mode, codec, control
        # beta=0 只移除固定调制；预测头仍需真实 H，不能走 uniform 的零图捷径。
        step = spatial.Step('entropy' if mode in HEADS else 'uniform', scale, 0)
        self.prior = spatial.SpatialPrior(codec, step, lut)
        self.offset = None

    @contextmanager
    def attach(self):
        z = None

        def capture(_layer, _args, output):
            nonlocal z
            z = output[1].detach()

        original = spatial.make_delta

        def get_delta(proxy, config, like):
            if self.mode == 'oracle':
                self.offset = centered(self.control)
            elif self.mode == 'uniform':
                self.offset = torch.zeros_like(proxy, device=like.device)
            else:
                h = original(proxy, spatial.Step('entropy', 0, 256), like.float()).log2()
                if z is None:
                    raise RuntimeError('步长计算前未得到解码语义')
                self.offset = self.control(h, z, self.mode)
            if self.offset.shape != proxy.shape:
                raise ValueError('量化图尺寸错误')
            return torch.exp2(self.offset.float() + config.scale_q8 / 256).to(like.dtype)

        hook = self.codec.hyper_dec.register_forward_hook(capture)
        try:
            with patch.object(spatial, 'make_delta', new=get_delta), self.prior.attach():
                yield self
        finally:
            hook.remove()


def prepare(args):
    splits = fit.read_splits(args.manifest)
    weights = json.loads((args.checkpoint_dir / 'weights_manifest.json').read_text())
    if weights['archive'] != f'lambda{args.checkpoint_lambda:.1f}.zip':
        raise ValueError('必须使用指定码率对应的官方权重')
    for name in ('model.safetensors', 'model_1.safetensors'):
        if base.sha256(args.checkpoint_dir / name) != weights['files'][name]['sha256']:
            raise ValueError(f'权重哈希不符: {name}')
    model, device = base.load_model(args)
    model.freeze_codec = model.freeze_codec_encoder = False
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('必须冻结整个 OneDC')
    # 只借用旧环境中的 PyIQA；OneDC 及其依赖按当前环境加载。
    if args.iqa_packages:
        sys.path.append(str(args.iqa_packages.resolve()))
    import pyiqa

    metrics = {key: pyiqa.create_metric(key, as_loss=True, device=device, **kw).net.eval().requires_grad_(False)
               for key, kw in [('lpips', {}), ('dists', {}), ('ms_ssim', {'test_y_channel': False})]}
    lut = spatial.entropy_lut(model.codec_model.gaussian_encoder)
    return splits, model, device, metrics, lut, weights


def padded_for(codec, ref):
    """Match OneDC.encode: replicate only the right/bottom border to codec.ds."""
    from modules.entropy.utils import get_padding_size

    padding = get_padding_size(*ref.shape[-2:], p=codec.ds)
    return F.pad(ref, padding, mode='replicate') if any(padding) else ref


@torch.no_grad()
def source_for(model, ref, seed):
    padded = padded_for(model.codec_model, ref)
    torch.manual_seed(seed)
    latent = model.vae_encode_image(padded)
    with model.network_context_manager:
        analysis = model.codec_model.enc(padded, latent)
    return latent, analysis


def forward_valid(model, ref, latent, timestep):
    """Run under the caller's allocation context; charge padded symbols to valid pixels."""
    padded = padded_for(model.codec_model, ref)
    x0, enc = model.forward_codec_unet(padded, latent, timestep, None)
    if padded is not ref:
        height, width = ref.shape[-2:]
        ratio = (padded.shape[-2] * padded.shape[-1]) / (height * width)
        for key in ('bpp_y', 'bpp_hard_y'):
            enc[key] = enc[key] * ratio
    return x0, enc


def objective(args, model, metrics, lut, ref, source, mode, control, diagnostic=False):
    latent, analysis = source
    codec = model.codec_model
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=ref.device)
    allocation = Allocation(codec, lut, mode, control)
    # 仅让量化用 STE、训练率项用均匀噪声；各子模块保持 eval，禁止更新基础模型。
    with patch.object(codec, 'training', True), patch.object(codec.enc, 'forward', return_value=analysis), \
            allocation.attach(), model.network_context_manager:
        x0, enc = forward_valid(model, ref, latent, t)
    rgb = rgb01(model.vae_decode_image(x0.float())[..., :ref.shape[-2], :ref.shape[-1]])
    target = rgb01(ref)
    pixel = F.l1_loss(rgb, target)
    lpips = metrics['lpips'](rgb, target).mean()
    dists = metrics['dists'](rgb, target).mean()
    perceptual = args.lpips_weight * lpips + args.dists_weight * dists
    loss = args.pix_weight * pixel + perceptual + args.rate_weight * enc['bpp_y']
    row = {'loss': float(loss.detach()), 'pixel': float(pixel.detach()), 'lpips_alex': float(lpips.detach()),
           'dists': float(dists.detach()), 'rate_soft_y': float(enc['bpp_y'].detach()),
           'rate_hard_y': float(enc['bpp_hard_y'].detach()), 'std_log2_step': float(allocation.offset.detach().std())}
    if diagnostic:
        params = list(control.parameters()) if mode in HEADS else [control]

        def grad(term):
            values = torch.autograd.grad(term, params, retain_graph=True)
            return torch.cat([v.float().flatten() for v in values])

        g1, gp = grad(pixel), grad(perceptual)
        row.update(pixel_norm=float(g1.norm()), perceptual_norm=float(gp.norm()),
                   pixel_perceptual_cos=float(F.cosine_similarity(g1, gp, dim=0)),
                   weighted_rate_norm=float(grad(args.rate_weight * enc['bpp_y']).norm()))
    if not all(math.isfinite(v) for v in row.values()):
        raise RuntimeError('损失或梯度非有限')
    return loss, row


def pack(mode, scale, body):
    return HEADER.pack(MAGIC, MODES.index(mode), scale, 0) + body


def unpack(data):
    magic, index, scale, beta = HEADER.unpack_from(data)
    if magic != MAGIC or index >= len(MODES) or beta != 0:
        raise ValueError('不是有效的 OQ03 码流')
    return MODES[index], scale, data[HEADER.size:]


def measure_stream(body, header, index_unit_length=14, ds=64):
    from modules.entropy.utils import decode_i

    fields = decode_i(body, index_unit_length, ds)
    y, z = len(fields['bit_stream_y']), len(fields['bit_stream_z'])
    height, width = fields['height'], fields['width']
    pixels = height * width
    return {'height': height, 'width': width, 'valid_pixels': pixels,
            'bpp': 8 * (len(body) + header) / pixels, 'y_bpp': 8 * y / pixels,
            'y_bytes': y, 'z_bytes': z, 'native_header_bytes': len(body) - y - z,
            'allocation_header_bytes': header, 'header_bytes': len(body) - y - z + header,
            'actual_bytes': len(body) + header}


class ImageExperiment:
    @torch.no_grad()
    def __init__(self, args, model, device, metrics, lut, record):
        path = Path(record['path'])
        if fit.splitter.fingerprint(path) != (record['width'], record['height'], record['rgb_sha256']):
            raise ValueError(f'校准图像与清单不一致: {path}')
        px = base.read_rgb(path)
        # Historical calibration and teacher caches use the exact 512 centre crop.
        # Full-resolution callers use native_resolution=True or CropExperiment.from_tensor.
        if not getattr(args, 'native_resolution', False):
            y, x = ((n - 512) // 2 for n in px.shape[:2])
            if min(y, x) < 0:
                raise ValueError('校准图像小于 512')
            px = px[y:y+512, x:x+512]
        px = px.copy()
        out = args.output / path.stem
        out.mkdir()
        Image.fromarray(px).save(out / 'source.png')
        self._init_native(args, model, metrics, lut, fit.image_tensor(px, device), out, record['name'])
        fit.save_prediction(self.native_rgb, self.out, 'native.png', self.height, self.width)

    @torch.no_grad()
    def _init_native(self, args, model, metrics, lut, ref, out_dir, name, *, source=None, seed=None):
        if ref.ndim != 4 or ref.shape[:2] != (1, 3) or min(ref.shape[-2:]) < 1:
            raise ValueError(f'{name}: expected a single [1,3,H,W] reference')
        self.args, self.model, self.metrics, self.lut = args, model, metrics, lut
        self.codec = model.codec_model
        self.ref = ref
        self.height, self.width = ref.shape[-2:]
        self.padded_ref = self.padded = padded_for(self.codec, ref)
        self.source = source if source is not None else source_for(
            model, self.padded_ref, args.seed if seed is None else seed)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.native_trace = {}
        original = self.codec.compress_four_part_prior

        def record_native(*positional, **kwargs):
            result = original(*positional, **kwargs)
            self.native_trace.update(y_hat=result[-1], symbols=result[:4],
                                     indexes=[self.codec.gaussian_encoder.build_indexes(s) for s in result[4:8]])
            return result

        with patch.object(self.codec, 'compress_four_part_prior', new=record_native):
            self.native = self.encode_body()
        (self.out / 'native.bin').write_bytes(self.native)
        self.target = len(self.native)
        self.native_rgb = model.decode(stream=self.native)
        self.native_row = self.score(self.native_rgb, self.native, 0)

    @torch.no_grad()
    def encode_body(self, alloc=None):
        """Encode cached padded analysis; OneDC takes original width before height."""
        with patch.object(self.codec.enc, 'forward', return_value=self.source[1]), \
             (alloc.attach() if alloc is not None else nullcontext()), self.model.network_context_manager:
            body, _ = self.codec.encode(self.padded_ref, self.source[0], self.width, self.height)
        return body

    @torch.no_grad()
    def score(self, rgb, body, header):
        if tuple(rgb.shape[-2:]) != tuple(self.ref.shape[-2:]):
            raise ValueError(f'{self.name}: 重建尺寸与有效源图尺寸不符 {tuple(rgb.shape[-2:])} != {tuple(self.ref.shape[-2:])}')
        out = (rgb01(rgb) * 255 + .5).floor() / 255
        ref = rgb01(self.ref)
        report = measure_stream(body, header, self.codec.index_unit_length, self.codec.ds)
        if (report['height'], report['width']) != (self.height, self.width):
            raise ValueError(f'{self.name}: OneDC 码流尺寸与有效源图尺寸不符')
        report.update(byte_error=report['actual_bytes'] - self.target,
                      psnr_db=-10 * math.log10(float(F.mse_loss(out, ref))),
                      **{key: float(metric(out, ref).mean()) for key, metric in self.metrics.items()})
        return report

    @torch.no_grad()
    def encode(self, mode, control, scale):
        q = Allocation(self.codec, self.lut, mode, control, scale)
        body = self.encode_body(q)
        return pack(mode, scale, body), q.prior.trace

    @torch.no_grad()
    def decode(self, data, control):
        mode, scale, body = unpack(data)
        q = Allocation(self.codec, self.lut, mode, control, scale)
        with q.attach():
            rgb = self.model.decode(stream=body)
        return rgb, q.prior.trace

    @torch.no_grad()
    def check_initial(self, mode, control):
        data, trace = self.encode(mode, control, 0)
        if data[HEADER.size:] != self.native or not torch.all(trace['delta'] == 1):
            raise RuntimeError(f'{self.name}: 零初始化未复现原版码流或步长')
        for key in ('indexes', 'symbols'):
            if not all(torch.equal(x, y) for x, y in zip(trace[key], self.native_trace[key], strict=True)):
                raise RuntimeError(f'{self.name}: 原版 {key} 不一致')
        if not torch.equal(trace['y_hat'], self.native_trace['y_hat']):
            raise RuntimeError(f'{self.name}: 原版 y_hat 不一致')
        rgb, decoded = self.decode(data, control)
        rate.verify_trace(trace, decoded)
        error = float((rgb - self.native_rgb).abs().max())
        if not torch.equal((rgb01(rgb)*255 + .5).byte(), (rgb01(self.native_rgb)*255 + .5).byte()):
            raise RuntimeError(f'{self.name}: 零初始化未复现原版 RGB8')
        return {'unit_body_symbols_indexes_y_hat_rgb8_exact': True, 'rgb_max_abs': error,
                'extra_header_bytes': HEADER.size, 'proxy_std': float(trace['proxy'].float().std())}

    @torch.no_grad()
    def match(self, label, mode, control):
        scale, (data,), trials = rate.match_bytes(lambda s: self.encode(mode, control, s)[:1], self.target)
        actual, trace = self.encode(mode, control, scale)
        if actual != data:
            raise RuntimeError('重复编码不一致')
        path = self.out / (label + '.oq03')
        path.write_bytes(actual)
        if mode == 'oracle':
            # 该图必须由实验外部提供给解码端，故 Oracle 的 bpp 不能视为可部署码率。
            map_path = self.out / (label + '.npy')
            np.save(map_path, control.detach().float().cpu().numpy(), allow_pickle=False)
            control = torch.from_numpy(np.load(map_path, allow_pickle=False)).to(self.ref.device)
        rgb, decoded = self.decode(path.read_bytes(), control)
        rate.verify_trace(trace, decoded)
        fit.save_prediction(rgb, self.out, label + '.png', self.height, self.width)
        result = self.score(rgb, actual[HEADER.size:], HEADER.size)
        if result['actual_bytes'] != path.stat().st_size:
            raise RuntimeError('文件长度不符')
        result.update(scale_q8=scale, roundtrip_exact=True, trials=trials, sha256=base.sha256(path),
                      uncharged_oracle_map=mode == 'oracle', min_delta=float(trace['delta'].min()),
                      max_delta=float(trace['delta'].max()))
        return result


def optimize_map(exp, restart):
    args = exp.args
    seed = args.seed + restart * 10000 + int(exp.name[:4])
    torch.manual_seed(seed)
    u = torch.zeros((1, 1, *exp.source[1][0].shape[-2:]), device=exp.ref.device)
    if restart:
        u.normal_(std=.04)
    u.requires_grad_()
    optimizer = torch.optim.Adam([u], lr=args.oracle_lr)
    history = []
    for step in range(1, args.oracle_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, row = objective(args, exp.model, exp.metrics, exp.lut, exp.ref, exp.source, 'oracle', u,
                              diagnostic=step in (1, args.oracle_steps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u], 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            u.clamp_(-1.5, 1.5)
        history.append(row)
    label = f'oracle_{restart}'
    base.save_json(exp.out / f'{label}.json', {'seed': seed, 'history': history})
    return exp.match(label, 'oracle', u.detach())


def paired(rows, left, right, tolerance):
    matches = [r for r in rows if abs(r[left]['actual_bytes'] - r[right]['actual_bytes']) <= tolerance]
    result = {'n': len(matches), 'excluded': [r['image'] for r in rows if r not in matches]}
    if not matches:
        return result
    rng = np.random.default_rng(231)
    indexes = rng.integers(len(matches), size=(10000, len(matches)))
    for key in ('lpips', 'dists', 'ms_ssim', 'psnr_db', 'actual_bytes'):
        x, y = [np.array([r[k][key] for r in matches]) for k in (left, right)]
        diff = x-y
        result[key] = {'delta': float(diff.mean()), 'ci95': np.quantile(diff[indexes].mean(1), [.025, .975]).tolist()}
        if key != 'actual_bytes':
            result[key]['wins'] = int(((diff < 0) if key in ('lpips', 'dists') else (diff > 0)).sum())
        if key == 'lpips':
            result['relative_lpips_gain'] = float(1 - x.mean()/y.mean())
    return result


def run_eval(args, prepared, heads=None):
    splits, model, device, metrics, lut, _ = prepared
    selected = ORACLE_IMAGES if heads is None else HEAD_IMAGES
    rows = []
    for record in splits['calibration']:
        if record['name'] not in selected:
            continue
        exp = ImageExperiment(args, model, device, metrics, lut, record)
        row = {'image': exp.name, 'native': exp.native_row, 'uniform': exp.match('uniform', 'uniform', None)}
        if heads is None:
            zeros = torch.zeros_like(exp.source[1][0][:, :1], dtype=torch.float32)
            row['initial'] = exp.check_initial('oracle', zeros)
            candidates = [optimize_map(exp, i) for i in range(args.restarts)]
            def priority(i):
                r = candidates[i]
                return (max(0, abs(r['byte_error']) - args.byte_tolerance),
                        args.lpips_weight * r['lpips'] + args.dists_weight * r['dists'], abs(r['byte_error']))
            best = min(range(args.restarts), key=priority)
            row.update(oracle=candidates[best], best_restart=best, restarts=candidates)
        else:
            for mode, head in heads.items():
                row[mode] = exp.match(mode, mode, head)
        base.save_json(exp.out / 'result.json', row)
        rows.append(row)
        print(json.dumps({key: row[key] for key in ('image', 'native', 'uniform', 'oracle' if heads is None else 'hz')}), flush=True)
    if len(rows) != len(selected):
        raise ValueError('验证图数量不完整')
    labels = ('native', 'uniform', 'oracle') if heads is None else ('native', 'uniform', *HEADS)
    means = {label: {k: statistics.mean(row[label][k] for row in rows) for k in
                    ('actual_bytes', 'bpp', 'y_bytes', 'z_bytes', 'header_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db')}
             for label in labels}
    pairs = [(label, ref) for label in labels[2:] for ref in ('native', 'uniform')]
    if heads is not None:
        pairs += [('hz', ref) for ref in ('h', 'z', 'h_shuffled_z')]
    results = {f'{a}__{b}': paired(rows, a, b, args.byte_tolerance) for a, b in pairs}
    summary = {'means': means, 'paired': results, 'images': list(selected), 'uncharged_map': heads is None}
    if heads is None:
        p = results['oracle__native']
        summary['continue_to_heads'] = (p['n'] == len(rows) and p['relative_lpips_gain'] >= args.min_gain
                                        and p['dists']['delta'] <= 0 and p['lpips']['wins'] > len(rows) / 2)
    base.save_json(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


def run_heads(args, prepared):
    from safetensors.torch import load_file, save_file

    splits, model, device, metrics, lut, _ = prepared
    heads = {}
    plan = fit.choose_crops(splits['train'], args.crop_size, args.updates * args.accumulation, args.seed)
    base.save_json(args.output / 'plan.json', [[r['name'], x, y] for r, x, y in plan])
    seen = set()
    first = ImageExperiment(args, model, device, metrics, lut, splits['calibration'][0])
    for mode in HEADS:
        torch.manual_seed(args.seed)
        head = FreeHead(model.codec_model.hyper_dec.feat_in[0].out_channels).to(device)
        check = first.check_initial(mode, head)
        if check['proxy_std'] <= 0:
            raise RuntimeError('零初始化误关闭了熵输入')
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
        history = []
        for i, item in enumerate(plan):
            torch.manual_seed(args.seed + i + 1)
            ref = fit.train_tensor(item, args.crop_size, device, seen)
            source = source_for(model, ref, args.seed + i + 1)
            loss, row = objective(args, model, metrics, lut, ref, source, mode, head, diagnostic=i % 100 == 0)
            (loss / args.accumulation).backward()
            if (i + 1) % args.accumulation == 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            history.append(row)
            if i % 100 == 0:
                print(mode, i + 1, row, flush=True)
        path = args.output / f'{mode}.safetensors'
        save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, path)
        head.load_state_dict(load_file(path), strict=True)
        heads[mode] = head.eval()
        base.save_json(args.output / f'{mode}.json', {'initial': check, 'history': history,
                       'parameters': sum(p.numel() for p in head.parameters()), 'sha256': base.sha256(path)})
    run_eval(args, prepared, heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('oracle', 'heads'))
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--oracle-dir', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=4.6)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--oracle-steps', type=int, default=24)
    parser.add_argument('--restarts', type=int, default=3)
    parser.add_argument('--oracle-lr', type=float, default=.025)
    parser.add_argument('--min-gain', type=float, default=.02)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--pix-weight', type=float, default=0.)
    parser.add_argument('--lpips-weight', type=float, default=1.)
    parser.add_argument('--dists-weight', type=float, default=.5)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--crop-size', type=int, choices=(256, 512), default=512)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--accumulation', type=int, default=4)
    args = parser.parse_args()
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if (args.output.exists() or args.restarts < 2 or min(args.updates, args.accumulation, args.oracle_steps) < 1
            or args.byte_tolerance < 0 or not 0 < args.min_gain < 1
            or not all(0 <= v < 100 for v in (args.pix_weight, args.lpips_weight, args.dists_weight, args.rate_weight))
            or not 0 < args.lr < 1 or not 0 < args.oracle_lr < 1):
        parser.error('输出已存在或实验参数不合法')
    if args.action == 'heads':
        if not args.oracle_dir:
            parser.error('请先完成 Oracle 诊断')
        oracle = json.loads((args.oracle_dir / 'summary.json').read_text())
        recipe = json.loads((args.oracle_dir / 'config.json').read_text())
        if (not oracle['continue_to_heads'] or recipe['checkpoint_lambda'] != args.checkpoint_lambda
                or recipe['manifest_sha256'] != base.sha256(args.manifest)):
            parser.error('必须由同一档位和划分通过 Oracle 筛选才能训练预测头')
    prepared = prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    base.save_json(args.output / 'config.json', {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   'manifest_sha256': base.sha256(args.manifest), 'weights': prepared[-1], 'initial_scale_q8': 0,
                   'beta_q8': 0, 'train_adapter': False, 'train_step_head': args.action == 'heads',
                   'device': torch.cuda.get_device_name(), 'objective': 'L1 + LPIPS-Alex + DISTS + relaxed y rate'})
    if args.action == 'oracle':
        run_eval(args, prepared)
    else:
        run_heads(args, prepared)


if __name__ == '__main__':
    main()
