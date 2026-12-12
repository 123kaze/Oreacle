#!/usr/bin/env python3
"""OneDC 四组实码率对照：从可解码的熵和语义预测空间量化。"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('onedc_fit20', Path(__file__).with_name('20_onedc_image_finetune.py'))
if spec is None or spec.loader is None:
    raise ImportError('无法加载 OneDC 第 20 阶段')
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
base, spatial, rate = fit.base, fit.spatial, fit.rate
ARMS = (*spatial.ARMS, 'semantic')
LABELS = ('native', 'uniform_frozen', 'entropy_frozen', 'shuffled_frozen', *(f'{arm}_tuned' for arm in ARMS))
CALIBRATION = tuple(f'{i:04d}.png' for i in range(803, 823))
MAGIC = b'OQ02'
HEADER = spatial.HEADER


@dataclass(frozen=True)
class Config:
    arm: str
    scale_q8: int
    beta_q8: int

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f'不支持的 arm: {self.arm}')
        self.prior_config()

    def prior_config(self):
        # 四组共用因果四分块；学习组在固定熵步长上叠加有界残差。
        return spatial.Step('entropy' if self.arm == 'semantic' else self.arm, self.scale_q8, self.beta_q8)

    def pack(self, body):
        return HEADER.pack(MAGIC, ARMS.index(self.arm), self.scale_q8, self.beta_q8) + body

    @classmethod
    def unpack(cls, data):
        magic, index, scale, beta = HEADER.unpack_from(data)
        if magic != MAGIC or index >= len(ARMS):
            raise ValueError('不是 OQ02 码流')
        return cls(ARMS[index], scale, beta), data[HEADER.size:]


class StepHead(nn.Module):
    """主图来自 H，语义残差来自 /64 的已解码 z 语义。"""

    def __init__(self, semantic_channels, width=32):
        super().__init__()
        self.semantic = nn.Sequential(nn.GroupNorm(1, semantic_channels), nn.Conv2d(semantic_channels, width, 1))
        self.fusion = nn.Sequential(nn.Conv2d(width + 1, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 1, 1))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, entropy, semantic):
        with torch.autocast(device_type=semantic.device.type, enabled=False):
            features = self.semantic(semantic.detach().float())
            features = F.interpolate(features, size=entropy.shape[-2:], mode='bilinear', align_corners=False)
            offset = torch.tanh(self.fusion(torch.cat((entropy, features), dim=1)))
            # 零均值残差不负责全图码率；全局 Q8 档位由真实字节搜索负责。
            return .5 * (offset - offset.mean(dim=(-2, -1), keepdim=True))


class CausalQuantizer:
    def __init__(self, codec, config, lut, head):
        if (head is None) != (config.arm != 'semantic'):
            raise ValueError('语义组必须使用匹配的共享预测头')
        self.codec, self.config, self.head = codec, config, head
        self.prior = spatial.SpatialPrior(codec, config.prior_config(), lut)
        self.delta_log2 = None

    @contextmanager
    def attach(self):
        if self.head is None:
            with self.prior.attach():
                yield self
            return

        # 解码到当前 y 分块前就能取得语义特征，无须看原图或未来 y 符号。
        decoded_semantic = None

        def capture(_module, _inputs, output):
            nonlocal decoded_semantic
            decoded_semantic = output[1]

        original_delta = spatial.make_delta

        def step(proxy, config, like):
            if decoded_semantic is None:
                raise RuntimeError('应先从已解码的 z 取得语义，再计算量化步长')
            # 沿用第 18 阶段完全相同的 p10/p90 归一化和中心化。
            centered = original_delta(proxy, spatial.Step('entropy', 0, 256), like.float()).log2()
            reference = original_delta(proxy, config, like.double())
            correction = self.head(centered, decoded_semantic)
            self.delta_log2 = reference.float().log2() + correction
            return (reference * correction.double().exp2()).to(dtype=like.dtype)

        hook = self.codec.hyper_dec.register_forward_hook(capture)
        try:
            with patch.object(spatial, 'make_delta', new=step), self.prior.attach():
                yield self
        finally:
            hook.remove()


def configs_for_training(args, splits):
    source = fit.calibration_steps(args.calibration, splits['calibration'], args.checkpoint_dir)
    return {arm: Config(arm, source[arm if arm != 'semantic' else 'entropy'].scale_q8,
                        source[arm if arm != 'semantic' else 'entropy'].beta_q8) for arm in ARMS}


def new_modules(model, device, arm):
    codec = model.codec_model
    adaptation = fit.Adaptation(model.args.codec.bottleneck_ch).to(device)
    head = StepHead(codec.hyper_dec.feat_in[0].out_channels).to(device) if arm == 'semantic' else None
    return adaptation, head


def bundle_state(adaptation, head):
    modules = {'adapter': adaptation} if head is None else {'adapter': adaptation, 'head': head}
    return {f'{key}.{name}': tensor.detach().cpu().contiguous()
            for key, module in modules.items() for name, tensor in module.state_dict().items()}


def load_arms(model, device, root):
    from safetensors.torch import load_file

    arms = {}
    for arm in ARMS:
        adapter, head = new_modules(model, device, arm)
        path = root / f'{arm}.safetensors'
        state = load_file(path)
        adapter.load_state_dict({key.removeprefix('adapter.'): value for key, value in state.items() if key.startswith('adapter.')}, strict=True)
        adapter.eval()
        if head is not None:
            head.load_state_dict({key.removeprefix('head.'): value for key, value in state.items() if key.startswith('head.')}, strict=True)
            head.eval()
        arms[arm] = (adapter, head)
    return arms


def train(args, splits):
    from safetensors.torch import save_file

    configs = configs_for_training(args, splits)
    if min(min(row['width'], row['height']) for row in splits['train']) < args.crop_size:
        raise ValueError('训练裁块大于部分 DIV2K 图像')
    plan = fit.choose_crops(splits['train'], args.crop_size, args.updates, args.seed)
    model, device = base.load_model(args)
    from losses.pixel_loss import SQ_Perceptual_loss
    from piq import DISTS

    codec = model.codec_model
    model.freeze_codec = model.freeze_codec_encoder = False
    codec.train()
    lut = spatial.entropy_lut(codec.gaussian_encoder)
    loss_fn = SQ_Perceptual_loss(1., 1., args.rate_weight).to(device).eval().requires_grad_(False)
    dists_fn = DISTS().to(device).eval().requires_grad_(False) if args.dists_weight else None
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = {'manifest_sha256': base.sha256(args.manifest), 'calibration_sha256': base.sha256(args.calibration),
              'checkpoint': args.checkpoint_dir.name, 'seed': args.seed, 'crop_size': args.crop_size,
              'updates': args.updates, 'lr': args.lr, 'rate_weight': args.rate_weight, 'dists_weight': args.dists_weight,
              'steps': {arm: vars(config) for arm, config in configs.items()},
              'crops': [[item['name'], x, y] for item, x, y in plan], 'per_location_side_bits': 0}
    base.save_json(args.output / 'config.json', recipe)
    seen = set()
    for arm in ('semantic', *spatial.ARMS):
        config = configs[arm]
        torch.manual_seed(args.seed)
        adapter, head = new_modules(model, device, arm)
        params = list(adapter.parameters()) + ([] if head is None else list(head.parameters()))
        optimizer = torch.optim.AdamW(params, lr=args.lr)
        quantizer = CausalQuantizer(codec, config, lut, head)
        history = []
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with adapter.attach(codec):
            for step, item in enumerate(plan, 1):
                torch.manual_seed(args.seed + step)
                x = fit.train_tensor(item, args.crop_size, device, seen)
                optimizer.zero_grad(set_to_none=True)
                with quantizer.attach():
                    enc, recon = model(x)
                total, parts = loss_fn(x, recon, enc['bpp_y'])
                dists = total.new_zeros(())
                if dists_fn is not None:
                    dists = dists_fn((x + 1) * .5, (recon.clamp(-1, 1) + 1) * .5)
                    total = total + args.dists_weight * dists
                gradient = {}
                if step == 1 and head is not None:
                    # 分开报告率项和图像项，防止预测头实际上只被其中一项驱动。
                    w = head.fusion[-1].weight
                    image_loss = parts['distortion'] + args.dists_weight * dists
                    for name, term in (('rate', enc['bpp_y']), ('image_distortion', image_loss)):
                        (grad,) = torch.autograd.grad(term, w, retain_graph=True)
                        norm = float(grad.float().norm())
                        if not 0 < norm < float('inf'):
                            raise RuntimeError(f'语义步长预测头的 {name} 梯度没有接通')
                        gradient[name] = norm
                total.backward()
                if not torch.isfinite(total) or any(p.grad is None for p in params):
                    raise RuntimeError(f'{arm} 第 {step} 步损失或梯度无效')
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                row = {'step': step, 'arm': arm, 'image': item[0]['name'], 'l1': float(parts['pix'].detach()),
                       'lpips': float(parts['lpips'].detach()), 'dists': float(dists.detach()),
                       'bpp_soft_y': float(enc['bpp_y'].detach()), 'bpp_hard_y': float(enc['bpp_hard_y'].detach()),
                       'loss': float(total.detach())}
                if gradient:
                    row['step_head_gradient_norm'] = gradient
                if quantizer.delta_log2 is not None:
                    row['delta_log2_std'] = float(quantizer.delta_log2.detach().std())
                    quantizer.delta_log2 = None
                history.append(row)
                if step == 1 or step % 25 == 0 or step == args.updates:
                    print(json.dumps(row), flush=True)
        torch.cuda.synchronize(device)
        save_file(bundle_state(adapter, head), args.output / f'{arm}.safetensors')
        base.save_json(args.output / f'{arm}.json', {'history': history, 'parameters': sum(p.numel() for p in params),
                       'seconds': time.perf_counter() - started,
                       'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
                       'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20})
    base.save_json(args.output / 'complete.json', {arm: base.sha256(args.output / f'{arm}.safetensors') for arm in ARMS})


def replay(model, stream, lut, modules):
    config, body = Config.unpack(stream)
    adapter, head = modules
    quantizer = CausalQuantizer(model.codec_model, config, lut, head)
    with adapter.attach(model.codec_model) if adapter is not None else nullcontext(), quantizer.attach():
        result = model.decode(stream=body)
    return result, quantizer.prior.trace


def read_recipe(args):
    recipe = json.loads((args.adapters / 'config.json').read_text())
    hashes = json.loads((args.adapters / 'complete.json').read_text())
    if recipe['checkpoint'] != args.checkpoint_dir.name or recipe['manifest_sha256'] != base.sha256(args.manifest):
        raise ValueError('数据协议或基础权重与训练记录不一致')
    if set(hashes) != set(ARMS) or any(base.sha256(args.adapters / f'{arm}.safetensors') != digest for arm, digest in hashes.items()):
        raise ValueError('没有完整且匹配的四组权重')
    return recipe


@torch.no_grad()
def evaluate(args, splits):
    recipe = read_recipe(args)
    model, device = base.load_model(args)
    from modules.entropy.utils import get_padding_size

    codec = model.codec_model
    lut = spatial.entropy_lut(codec.gaussian_encoder)
    arms = load_arms(model, device, args.adapters)
    split_name = args.split
    rows = splits[split_name]
    if split_name == 'calibration':
        selected = set(CALIBRATION)
        rows = [row for row in rows if row['name'] in selected]
        if len(rows) != len(CALIBRATION):
            raise ValueError('缺少预先指定的 20 张 DIV2K 验证图')
    args.output.mkdir(parents=True, exist_ok=False)
    reference = args.output / 'reference'
    reference.mkdir()
    results = {label: [] for label in LABELS}
    for label in LABELS:
        (args.output / label).mkdir()
    for row in rows:
        name, path = row['name'], Path(row['path'])
        if fit.splitter.fingerprint(path) != (row['width'], row['height'], row['rgb_sha256']):
            raise ValueError(f'评估图与隔离清单不一致: {name}')
        pixels = base.read_rgb(path)
        if split_name == 'calibration':
            side = 512
            top, left = (pixels.shape[0] - side) // 2, (pixels.shape[1] - side) // 2
            if min(top, left) < 0:
                raise ValueError(f'无法中心裁剪 {side} 像素: {name}')
            pixels = pixels[top:top + side, left:left + side].copy()
        h, w = pixels.shape[:2]
        Image.fromarray(pixels).save(reference / name)
        image = fit.image_tensor(pixels, device)
        image = F.pad(image, get_padding_size(h, w, p=codec.ds), mode='replicate')
        torch.manual_seed(recipe['seed'])
        source = model.vae_encode_image(image)
        with model.network_context_manager:
            native, _ = codec.encode(image, source, w, h)
            frozen_analysis = codec.enc(image, source)
        target = len(native)

        def save(label, stream, action, suffix, **details):
            folder = args.output / label
            destination = folder / (path.stem + suffix)
            destination.write_bytes(stream)
            (reconstruction, trace), timing = base.measure(device, lambda: action(destination.read_bytes()))
            fit.save_prediction(reconstruction, folder, name, h, w)
            size = destination.stat().st_size
            results[label].append({'image': name, 'actual_bytes': size, 'actual_bpp': 8 * size / (h * w),
                                   'stream_sha256': base.sha256(destination), 'decode': timing, **details})
            return trace

        save('native', native, lambda data: (model.decode(stream=data), None), '.bin')
        local_maps = {}
        for label in LABELS[1:]:
            arm, state = label.split('_')
            modules = arms[arm] if state == 'tuned' else (None, None)
            adapter, head = modules
            beta = recipe['steps'][arm]['beta_q8']
            with adapter.attach(codec) if adapter is not None else nullcontext():
                if adapter is None:
                    analysis = frozen_analysis
                else:
                    with model.network_context_manager:
                        analysis = codec.enc(image, source)

                def encode(scale, trace=False):
                    config = Config(arm, scale, beta)
                    quantizer = CausalQuantizer(codec, config, lut, head)
                    with patch.object(codec.enc, 'forward', return_value=analysis), quantizer.attach(), model.network_context_manager:
                        body, _ = codec.encode(image, source, w, h)
                    output = config.pack(body)
                    return (output, quantizer.prior.trace) if trace else (output,)

                scale, (matched,), attempts = rate.match_bytes(encode, target)
                stream, enc_trace = encode(scale, trace=True)
                if stream != matched:
                    raise RuntimeError(f'{label} 重复编码字节不同: {name}')
            dec_trace = save(label, stream, lambda data: replay(model, data, lut, modules), '.oq02',
                             target_bytes=target, byte_error=len(stream) - target, scale_q8=scale,
                             search_trials=attempts, extra_map_bytes=0)
            rate.verify_trace(enc_trace, dec_trace)
            costs, escapes = fit.spatial_symbol_cost(codec.gaussian_encoder, enc_trace)
            results[label][-1].update(roundtrip_exact=True, modeled_y_bits=float(costs.sum()), escape_symbols=escapes)
            local_maps[label] = costs
            if label == 'entropy_frozen':
                reference_groups = fit.spatial_groups(image, enc_trace['proxy'].numpy()[0, 0])
        for label, costs in local_maps.items():
            results[label][-1]['modeled_bits_per_cell'] = {key: float(costs.ravel()[idx].mean()) for key, idx in reference_groups.items()}
        print(json.dumps({'image': name, 'bytes': {label: data[-1]['actual_bytes'] for label, data in results.items()}}), flush=True)
    for label, entries in results.items():
        base.save_json(args.output / label / 'baseline.json', {'seed': recipe['seed'], 'split': split_name,
                       'checkpoint': args.checkpoint_dir.name, 'device': torch.cuda.get_device_name(device), 'rows': entries})


def score(args):
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    metrics = ('psnr_db', 'ms_ssim_rgb', 'lpips_alex', 'dists')
    for label in LABELS:
        dest = args.output / f'{label}.json'
        base.score(SimpleNamespace(baseline=args.decoded / label, reference=args.decoded / 'reference', output=dest))
        reports[label] = json.loads(dest.read_text())
    comparisons = [(f'{arm}_tuned', f'{arm}_frozen') for arm in spatial.ARMS]
    comparisons += [('semantic_tuned', label) for label in ('native', 'uniform_tuned', 'entropy_tuned', 'shuffled_tuned')]
    comparisons += [('entropy_tuned', 'uniform_tuned'), ('entropy_tuned', 'shuffled_tuned')]
    rng = np.random.default_rng(231)
    paired = {}
    for left, right in comparisons:
        a, b = reports[left]['rows'], reports[right]['rows']
        rows, excluded, rates = [], [], []
        for x, y in zip(a, b, strict=True):
            if x['image'] != y['image']:
                raise ValueError('配对图顺序不匹配')
            if abs(x['actual_bytes'] - y['actual_bytes']) > args.byte_tolerance:
                excluded.append(x['image'])
                continue
            rows.append([x['metrics'][k] - y['metrics'][k] for k in metrics])
            if 'modeled_bits_per_cell' in x and 'modeled_bits_per_cell' in y:
                rates.append({k: x['modeled_bits_per_cell'][k] - y['modeled_bits_per_cell'][k] for k in x['modeled_bits_per_cell']})
        result = {'paired_images': len(rows), 'excluded_for_rate': excluded}
        if rows:
            array = np.asarray(rows)
            boot = array[rng.integers(len(array), size=(10000, len(array)))].mean(axis=1)
            result['left_minus_right'] = {k: {'mean': float(array[:, i].mean()),
                                             'ci95': np.quantile(boot[:, i], [.025, .975]).tolist(),
                                             'wins': int((array[:, i] * (1 if i < 2 else -1) > 0).sum())}
                                          for i, k in enumerate(metrics)}
        if rates:
            result['mean_delta_modeled_bits_per_cell'] = {k: statistics.mean(d[k] for d in rates) for k in rates[0]}
        paired[f'{left}__{right}'] = result
    reference = paired['uniform_tuned__uniform_frozen']
    lpips = reference.get('left_minus_right', {}).get('lpips_alex')
    dists = reference.get('left_minus_right', {}).get('dists')
    base.save_json(args.output / 'summary.json', {
        'byte_tolerance': args.byte_tolerance, 'paired': paired, 'split': reports['native']['split'],
        'uniform_tuned_no_mean_perceptual_regression': bool(lpips and dists and lpips['mean'] <= 0 and dists['mean'] <= 0),
        'mean_actual_bpp': {label: report['mean_actual_bpp'] for label, report in reports.items()},
        'mean_metrics': {label: {k: statistics.mean(row['metrics'][k] for row in report['rows']) for k in metrics}
                         for label, report in reports.items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    train_parser, evaluate_parser, score_parser = (actions.add_parser(name) for name in ('train', 'evaluate', 'score'))
    for sub in (train_parser, evaluate_parser):
        for name in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
            sub.add_argument(f'--{name}', type=Path, required=True)
        sub.add_argument('--seed', type=int, default=231)
    train_parser.add_argument('--calibration', type=Path, required=True)
    train_parser.add_argument('--updates', type=int, default=800)
    train_parser.add_argument('--crop-size', type=int, default=256)
    train_parser.add_argument('--lr', type=float, default=3e-5)
    train_parser.add_argument('--rate-weight', type=float, default=4.6)
    train_parser.add_argument('--dists-weight', type=float, default=.5)
    evaluate_parser.add_argument('--adapters', type=Path, required=True)
    evaluate_parser.add_argument('--split', choices=('calibration', 'test'), default='calibration')
    score_parser.add_argument('--decoded', type=Path, required=True)
    score_parser.add_argument('--output', type=Path, required=True)
    score_parser.add_argument('--byte-tolerance', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'输出已存在: {args.output}')
    if args.action == 'score':
        if args.byte_tolerance < 0:
            parser.error('文件字节容差必须非负')
        score(args)
    else:
        splits = fit.read_splits(args.manifest)
        if args.action == 'train':
            if (args.updates <= 0 or not 128 <= args.crop_size <= 512 or args.crop_size % 64
                    or not 0 < args.lr < 1 or not 0 < args.rate_weight < 100 or not 0 <= args.dists_weight < 100):
                parser.error('训练参数无效')
            train(args, splits)
        else:
            evaluate(args, splits)


if __name__ == '__main__':
    main()