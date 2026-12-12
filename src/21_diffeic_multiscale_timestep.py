#!/usr/bin/env python3
"""DiffEIC 逐位置 DDPM：多尺度时间 FiLM、低秩微调、DIV2K 校准与 Kodak 24 终测。"""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]


def load_stage(filename):
    spec = importlib.util.spec_from_file_location(f'diffeic21_{filename}', Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'无法加载前置实验脚本: {filename}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = load_stage('15_diffeic_spatial_timestep.py')
codec_tools = load_stage('09_diffeic_entropy_gate.py')
splits = load_stage('16_div2k_split.py')
local_q_sample = pilot.shared.local_q_sample
local_reverse = pilot.shared.local_reverse
save_json = pilot.rate.save_json

# 每组都用相同的原生码流；已冻结组仅用于评估。LoRA 始终覆盖两路的全部 ResBlock。
ARMS = {
    'global_frozen': ('global', None),
    'entropy_frozen': ('entropy', None),
    'global_multiscale': ('global', 'both'),
    'shuffled_multiscale': ('shuffled', 'both'),
    'entropy_lora': ('entropy', 'none'),
    'entropy_single': ('entropy', 'single'),
    'entropy_unet': ('entropy', 'unet'),
    'entropy_multiscale': ('entropy', 'both'),
}
PAIRS = (
    ('entropy_frozen', 'global_frozen'),
    ('entropy_lora', 'entropy_frozen'),
    ('entropy_single', 'entropy_lora'),
    ('entropy_unet', 'entropy_single'),
    ('entropy_multiscale', 'entropy_unet'),
    ('entropy_multiscale', 'global_multiscale'),
    ('entropy_multiscale', 'shuffled_multiscale'),
    ('entropy_multiscale', 'global_frozen'),
)
PROTOCOL = 'diffeic-multiscale-ddpm-v1'


class SpatialFiLM(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(5, width, 1), nn.SiLU(), nn.Conv2d(width, 2 * channels, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, hidden, time_features):
        scale, shift = self.proj(time_features).to(hidden.dtype).chunk(2, 1)
        return hidden * (1 + scale) + shift


class TimeLoRA(nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, embedding):
        # alpha = rank，故 LoRA 的缩放 alpha / rank 为 1。
        return self.up(self.down(embedding))


class Adaptation(nn.Module):
    def __init__(self, targets, rank, width, scope):
        super().__init__()
        self.film = nn.ModuleDict()
        self.lora = nn.ModuleDict()
        for index, (name, block) in enumerate(targets):
            key = str(index)
            self.lora[key] = TimeLoRA(block.emb_layers[-1], rank)
            use_film = (scope == 'both' or (scope == 'unet' and name.startswith('unet.'))
                        or (scope == 'single' and name == 'unet.middle_block.0'))
            if use_film:
                self.film[key] = SpatialFiLM(block.out_channels, width)
        if scope != 'none' and not self.film:
            raise ValueError(f'没有找到 {scope} 所需的 FiLM ResBlock')

    @contextmanager
    def inject(self, targets, features):
        pyramid = {features.shape[-2:]: features}

        def film_hook(branch):
            def inject_film(_module, inputs):
                hidden = inputs[0]
                size = hidden.shape[-2:]
                if size not in pyramid:
                    # 在实际 ResBlock 的空间格上聚合时间特征，保留二维坐标。
                    pyramid[size] = F.interpolate(features, size=size, mode='area')
                return (branch(hidden, pyramid[size]),)
            return inject_film

        def lora_hook(branch):
            def inject_lora(_module, inputs, output):
                return output + branch(inputs[0]).to(output.dtype)
            return inject_lora

        with ExitStack() as stack:
            for index, (_, block) in enumerate(targets):
                key = str(index)
                handle = block.emb_layers[-1].register_forward_hook(lora_hook(self.lora[key]))
                stack.callback(handle.remove)
                if key in self.film:
                    # 在残差支路归一化/全局时间调制之后、SiLU 之前插入 FiLM。
                    handle = block.out_layers[1].register_forward_pre_hook(film_hook(self.film[key]))
                    stack.callback(handle.remove)
            yield


def checkpoint_sequences(sequences, stack):
    def wrapped(forward):
        def run(*args):
            return checkpoint(forward, *args, use_reentrant=False)
        return run

    for sequence in sequences:
        stack.enter_context(patch.object(sequence, 'forward', wrapped(sequence.forward)))


def load_model(repo, state_path, device, xformers):
    sys.path.insert(0, str(repo.resolve()))
    try:
        from compressai.models import utils as compressai_utils
        from omegaconf import OmegaConf
        from ldm.xformers_state import disable_xformers, is_xformers_available
        from utils.common import instantiate_from_config
        from utils.func import update_registered_buffers
    except ImportError as error:
        raise ImportError(f'DiffEIC 依赖缺失，请使用已配置的 DiffEIC 环境: {error}') from error

    if xformers:
        if device.type != 'cuda' or not is_xformers_available():
            raise ValueError('--xformers 需要 CUDA 和可用的 xformers 安装')
    else:
        disable_xformers()
    config = OmegaConf.load(repo / 'configs/model/diffeic.yaml')
    config.params.sync_path = None
    config.params.cond_stage_config.params.version = None
    config.params.calculate_metrics = {}
    try:
        model = instantiate_from_config(config)
    except ImportError as error:
        raise ImportError(f'DiffEIC 依赖缺失，请使用已配置的 DiffEIC 环境: {error}') from error
    weights = torch.load(state_path, map_location='cpu', weights_only=True, mmap=True)
    if not weights or not all(isinstance(value, torch.Tensor) for value in weights.values()):
        raise ValueError('--state 需要 08 prepare 生成的纯张量合并 state_dict')
    if hasattr(compressai_utils, 'remap_old_keys'):
        weights = compressai_utils.remap_old_keys('preprocess_model.entropy_bottleneck', weights)
    for name in ('entropy_bottleneck', 'gaussian_conditional'):
        submodule = getattr(model.preprocess_model, name)
        prefix = f'preprocess_model.{name}'
        buffers = [key for key, _ in submodule.named_buffers(recurse=False)
                   if key in ('_quantized_cdf', '_offset', '_cdf_length', 'scale_table') and f'{prefix}.{key}' in weights]
        update_registered_buffers(submodule, prefix, buffers, weights)
    missing, _ = model.load_state_dict(weights, strict=False)
    missing_params = sorted(set(missing) & set(dict(model.named_parameters())))
    if missing_params:
        raise RuntimeError(f'权重缺少模型参数: {missing_params}')
    del weights
    model.preprocess_model.update(force=True)
    if model.parameterization != 'eps':
        raise ValueError('当前训练与后验要求 epsilon 参数化')
    model = model.eval().requires_grad_(False).to(device)
    # 上游 reentrant 实现对冻结权重求导；训练改用按序列的 non-reentrant checkpoint。
    for module in model.modules():
        for flag in ('use_checkpoint', 'checkpoint'):
            if isinstance(getattr(module, flag, None), bool):
                setattr(module, flag, False)
    return model


def find_targets(model):
    from ldm.modules.diffusionmodules.openaimodel import ResBlock as UNetResBlock
    from model.diffeic import ResBlock as ControlResBlock

    unet = model.model.diffusion_model
    control = model.control_model.control_model
    targets = [(f'{prefix}.{name}', block)
               for prefix, trunk in (('unet', unet), ('control', control))
               for name, block in trunk.named_modules() if isinstance(block, (UNetResBlock, ControlResBlock))]
    required = ('unet.input_blocks.', 'unet.middle_block.', 'unet.output_blocks.',
                'control.input_blocks.', 'control.middle_block.')
    if any(not any(name.startswith(prefix) for name, _ in targets) for prefix in required):
        raise RuntimeError('DiffEIC 的 UNet/Control ResBlock 布局与实验不符')
    sequences = [*unet.input_blocks, unet.middle_block, *unet.output_blocks,
                 *control.input_blocks, control.middle_block]
    return targets, sequences


def make_adapters(targets, cfg, device):
    # 相同 ResBlock 的初始化在各组完全相同，即使 FiLM 的位置数不同。
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        template = Adaptation(targets, cfg['rank'], cfg['film_width'], 'both')
        initial = template.state_dict()
        adapters = {}
        for name, (_, scope) in ARMS.items():
            if scope is not None:
                adapter = Adaptation(targets, cfg['rank'], cfg['film_width'], scope)
                adapter.load_state_dict({key: initial[key] for key in adapter.state_dict()})
                adapters[name] = adapter.to(device)
    return adapters


def official_paths(root, names):
    paths = splits.list_split(root, names)
    if any(path.name != name or path.parent != root.resolve() for name, path in zip(names, paths)):
        raise ValueError(f'需要目录内的官方命名 PNG: {root}')
    return paths


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_pixels(path, crop_size=None, rng=None, fingerprints=None):
    with Image.open(path) as source:
        if source.format != 'PNG':
            raise ValueError(f'需要 PNG 图像: {path}')
        rgb = source.convert('RGB')
    width, height = rgb.size
    if fingerprints is not None and path.name not in fingerprints:
        digest = hashlib.sha256(f'{width}x{height}:'.encode('ascii'))
        digest.update(rgb.tobytes())
        fingerprint = digest.hexdigest()
        if fingerprint in fingerprints.values():
            raise ValueError(f'DIV2K 训练或校准图中出现相同 RGB 像素: {path}')
        fingerprints[path.name] = fingerprint
    crop = None
    if crop_size is not None:
        if min(width, height) < crop_size:
            raise ValueError(f'图像小于 {crop_size}px 裁剪: {path}')
        top, left = (int(rng.integers(dim - crop_size + 1)) for dim in (height, width))
        crop = [top, left, crop_size]
        rgb = rgb.crop((left, top, left + crop_size, top + crop_size))
    return np.array(rgb), crop


@torch.no_grad()
def encode_inputs(model, pixels, stream):
    from utils.utils import write_body

    # VAE 编码只做一次；只用真实码流解码所得的 hint 与 CDF 熵构图。
    control = pilot.rate.pixels_tensor(pixels, model.device)
    clean = model.encode_first_stage(control * 2 - 1).mode() * model.scale_factor
    deterministic = torch.backends.cudnn.deterministic
    try:
        payload = model.preprocess_model.compress(control, clean)
        with stream.open('wb') as output:
            write_body(output, payload['shape'], payload['strings'])
        hint, entropy = codec_tools.decode_with_entropy(model, stream)
    finally:
        torch.backends.cudnn.deterministic = deterministic
    if clean.shape != hint.shape or not torch.isfinite(hint).all() or not torch.isfinite(clean).all():
        raise RuntimeError('原生码流的 hint 或 VAE latent 无效')
    return clean, hint, entropy


def spatial_grids(hint, entropy):
    grids = {name: pilot.maps(entropy, hint, name) for name in ('global', 'entropy', 'shuffled')}
    return grids


def schedule_checks(schedule, grids):
    # 抽查原网格的实际极值，并保留全图上的直方图与 log-SNR 均值检查。
    entropy = grids['entropy'].cpu()
    shuffled = grids['shuffled'].cpu()
    torch.testing.assert_close(entropy.flatten().sort().values, shuffled.flatten().sort().values, rtol=0, atol=0)
    probe = F.adaptive_avg_pool2d(entropy, (min(8, entropy.shape[-2]), min(8, entropy.shape[-1])))
    probe = probe - probe.mean()
    cpu_schedule = pilot.SpatialSchedule(schedule.alphas.cpu(), schedule.strength)
    probe_checks = pilot.verify_schedule(cpu_schedule, probe)
    all_t = torch.arange(len(cpu_schedule.alphas))
    extrema = torch.stack((entropy.min(), entropy.max())).view(1, 1, 1, 2)
    alpha, _, _, dense_t = cpu_schedule.parameters(all_t, extrema)
    if not (alpha.diff(dim=0) < 0).all() or not (dense_t.diff(dim=0) > 0).all():
        raise RuntimeError('实际熵图极值的逐位置时间表不单调')
    checks = {'max_spatial_timestep_range': float(dense_t.diff(dim=-1).abs().max()),
              'max_timestep_displacement': float((dense_t - all_t[:, None, None, None]).abs().max()),
              'probe_max_mean_logsnr_error': probe_checks['max_spatial_mean_logsnr_error'],
              'mean_centered_entropy': float(entropy.mean())}
    if abs(checks['mean_centered_entropy']) > 1e-6:
        raise RuntimeError('熵图的空间均值未归零')
    return checks


def fit(model, schedule, targets, sequences, adapters, text, paths, cfg, stream, fingerprints):
    groups = {}
    for name, adapter in adapters.items():
        group = [{'params': list(adapter.lora.parameters()), 'lr': cfg['lora_lr']}]
        if adapter.film:
            group.append({'params': list(adapter.film.parameters()), 'lr': cfg['film_lr']})
        groups[name] = torch.optim.AdamW(group, weight_decay=0.)
    losses = {name: [] for name in adapters}
    rng = np.random.default_rng(cfg['seed'])
    noise_rng = torch.Generator(device=model.device).manual_seed(cfg['seed'])
    train_log = []
    order = iter(())
    zero_errors = {}
    with ExitStack() as stack:
        if cfg['activation_checkpoint']:
            checkpoint_sequences(sequences, stack)
        for update in range(cfg['updates']):
            if update % len(paths) == 0:
                order = iter(rng.permutation(len(paths)))
            path = paths[next(order)]
            pixels, crop = load_pixels(path, cfg['crop_size'], rng, fingerprints)
            clean, hint, entropy = encode_inputs(model, pixels, stream)
            grids = spatial_grids(hint, entropy)
            timestep = torch.randint(len(schedule.alphas), (1,), device=model.device, generator=noise_rng)
            noise = torch.randn(clean.shape, device=model.device, generator=noise_rng)
            cond = {'c_latent': [hint], 'c_crossattn': [text]}
            profiles = {name: schedule.parameters(timestep, grid)[:2] for name, grid in grids.items()}
            frozen = {}
            if update == 0:
                with torch.no_grad():
                    for name, (alpha, _) in profiles.items():
                        frozen[name] = model.apply_model(local_q_sample(clean, alpha, noise), timestep, cond)
                checks = schedule_checks(schedule, grids)
            for name, adapter in adapters.items():
                map_name = ARMS[name][0]
                alpha, features = profiles[map_name]
                noisy = local_q_sample(clean, alpha, noise)
                groups[name].zero_grad(set_to_none=True)
                # 重算反向激活时也需要本组的时间图和适配器。
                with adapter.inject(targets, features):
                    eps = model.apply_model(noisy, timestep, cond)
                    if update == 0:
                        torch.testing.assert_close(eps, frozen[map_name], atol=1e-6, rtol=1e-5)
                        zero_errors[name] = float((eps.detach() - frozen[map_name]).abs().max())
                    loss = F.mse_loss(eps.float(), noise)
                    loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
                if update == 0:
                    for family in (adapter.film, adapter.lora):
                        if family and not any(p.grad is not None and bool(torch.count_nonzero(p.grad))
                                              for p in family.parameters()):
                            raise RuntimeError(f'{name} 适配器支路没有非零梯度')
                if not torch.isfinite(loss) or not torch.isfinite(norm):
                    raise RuntimeError(f'{name} 第 {update + 1} 次更新发散')
                groups[name].step()
                losses[name].append(float(loss.detach()))
            train_log.append({'image': path.name, 'crop': crop, 'timestep': int(timestep.item())})
            if update == 0 or (update + 1) % 25 == 0 or update + 1 == cfg['updates']:
                print(f'DIV2K 训练 {update + 1}/{cfg["updates"]}，每组更新数相同', flush=True)
    return {'losses': losses, 'updates': train_log, 'zero_init_max_abs': zero_errors, 'first_schedule_check': checks}


@torch.no_grad()
def sample(model, timesteps, profile, hint, text, targets, adapter, seed):
    generator = torch.Generator(device=model.device).manual_seed(seed)
    latent = torch.randn(hint.shape, device=model.device, generator=generator)
    cond = {'c_latent': [hint], 'c_crossattn': [text]}
    alphas, features = profile
    for index in reversed(range(len(timesteps))):
        alpha = alphas[index:index + 1]
        previous = alphas[index - 1:index] if index else torch.ones_like(alpha)
        timestep = timesteps[index:index + 1]
        if adapter is None:
            eps = model.apply_model(latent, timestep, cond)
        else:
            with adapter.inject(targets, features[index:index + 1]):
                eps = model.apply_model(latent, timestep, cond)
        noise = torch.randn(latent.shape, device=model.device, generator=generator)
        latent = local_reverse(latent, eps, alpha, previous, noise)
    return latent


def load_lpips(path):
    if path is None:
        return None
    import lpips

    # 使用包内 LPIPS 线性头与显式本地 AlexNet 权重，避免 torchvision 自动下载。
    metric = lpips.LPIPS(net='alex', pnet_rand=True, verbose=False).eval().requires_grad_(False)
    weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    for index in range(1, 6):
        layer = getattr(metric.net, f'slice{index}')
        layer.load_state_dict({name: weights[f'features.{name}'] for name in layer.state_dict()})
    return metric


def scores(reference, predicted, learned):
    mse = float((reference - predicted).square().mean())
    result = {'psnr_db': -10 * math.log10(mse) if mse else None}
    if min(reference.shape[-2:]) > 160:
        from pytorch_msssim import ms_ssim

        result['ms_ssim_rgb'] = float(ms_ssim(predicted, reference, data_range=1.))
    if learned is not None:
        result['lpips_alex'] = float(learned(predicted, reference, normalize=True).item())
    return result


def summarize(rows):
    keys = list(next(iter(rows[0]['metrics'].values()))[0]['scores'])
    means = {arm: {key: np.array([np.mean([item['scores'][key] for item in row['metrics'][arm]])
                                  if all(item['scores'][key] is not None for item in row['metrics'][arm]) else np.nan
                                  for row in rows]) for key in keys} for arm in ARMS}
    rng = np.random.default_rng(2026)
    pairs = {}
    for arm, base in PAIRS:
        comparisons = {}
        for key in keys:
            delta = means[arm][key] - means[base][key]
            delta = delta[np.isfinite(delta)]
            n = len(delta)
            if n:
                resampled = delta[rng.integers(n, size=(10_000, n))].mean(axis=1)
                better = -delta if key == 'lpips_alex' else delta
                comparisons[key] = {'difference': float(delta.mean()), 'paired_images': n,
                                    'ci95': np.quantile(resampled, [.025, .975]).tolist() if n > 1 else None,
                                    'wins': int((better > 0).sum()), 'ties': int((delta == 0).sum())}
        pairs[f'{arm}_vs_{base}'] = comparisons
    return {'images': [row['image'] for row in rows], 'mean_bpp': float(np.mean([row['bpp'] for row in rows])),
            'extra_stream_bytes': 0, 'mean_metrics': {
                arm: {key: float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else None
                      for key, values in arm_means.items()} for arm, arm_means in means.items()}, 'comparisons': pairs}


@torch.no_grad()
def evaluate(model, schedule, timesteps, targets, adapters, text, paths, cfg, stream, output,
             split, learned, fingerprints=None):
    rows = []
    with (output / 'images.jsonl').open('x', encoding='utf-8') as log:
        for path in paths:
            image_id = int(path.stem.removeprefix('kodim'))
            crop = None if split == 'kodak_final' else cfg['crop_size']
            seed = np.random.SeedSequence([cfg['seed'], image_id, 21])
            pixels, coordinates = load_pixels(path, crop, np.random.default_rng(seed), fingerprints)
            h, w = pixels.shape[:2]
            _, hint, entropy = encode_inputs(model, pixels, stream)
            grids = spatial_grids(hint, entropy)
            profiles = {name: schedule.parameters(timesteps, grid)[:2] for name, grid in grids.items()}
            stream_bytes = stream.stat().st_size
            row = {'image': path.name, 'crop': coordinates, 'stream_bytes': stream_bytes,
                   'stream_sha256': sha256_file(stream), 'bpp': 8 * stream_bytes / (h * w),
                   'schedule': schedule_checks(schedule, grids), 'metrics': {}}
            reference = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
            for name, (map_name, _) in ARMS.items():
                per_seed = []
                for base_seed in cfg['eval_seeds']:
                    sample_seed = base_seed + image_id
                    latent = sample(model, timesteps, profiles[map_name], hint, text, targets,
                                    adapters.get(name), sample_seed)
                    decoded = ((model.decode_first_stage(latent)[..., :h, :w] + 1) / 2).clamp(0, 1)
                    if decoded.shape != reference.shape or not torch.isfinite(decoded).all():
                        raise RuntimeError(f'{path.name} {name} 重建形状或取值无效')
                    decoded = decoded.float().cpu().mul(255).round().div(255)
                    per_seed.append({'seed': sample_seed, 'scores': scores(reference, decoded, learned)})
                row['metrics'][name] = per_seed
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            log.flush()
            rows.append(row)
            print(f'{split}: {path.name}，已完成 {len(ARMS)} 组', flush=True)
    return {'split': split, **summarize(rows)}


def run(args):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA 不可用；本机小型试跑可指定 --device cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.mode == 'test':
        report = json.loads((args.fit_dir / 'fit.json').read_text(encoding='utf-8'))
        if report['protocol'] != PROTOCOL or report['mode'] != 'fit':
            raise ValueError('终测需要完整的 fit 结果目录')
        cfg = report['configuration']
        if sha256_file(args.fit_dir / 'adapters.pt') != report['adapters_sha256']:
            raise ValueError('适配器权重与 fit 报告不一致')
        paths = official_paths(args.kodak, splits.TEST_NAMES)
        seen = set(report['div2k_rgb_sha256'].values())
        for path in paths:
            w, h, digest = splits.fingerprint(path)
            if (w, h) not in ((768, 512), (512, 768)) or digest in seen:
                raise ValueError(f'Kodak 尺寸不符或 RGB 图像重复: {path}')
            seen.add(digest)
        split = 'kodak_final'
    else:
        cfg = {key: getattr(args, key) for key in ('updates', 'crop_size', 'seed', 'eval_seeds', 'steps',
                                                   'strength', 'lora_lr', 'film_lr', 'rank', 'film_width',
                                                   'activation_checkpoint', 'xformers')}
        if args.mode == 'fit':
            train_paths = official_paths(args.train_hr, splits.TRAIN_NAMES)
            paths = official_paths(args.valid_hr, splits.CALIBRATION_NAMES)
            split = 'div2k_calibration'
        else:
            train_paths = official_paths(args.train_hr, args.train_names)
            paths = train_paths[-1:]
            split = 'div2k_training_smoke'
        cfg['updates'] = cfg['updates'] if cfg['updates'] is not None else len(train_paths)
        if cfg['updates'] < len(train_paths):
            raise ValueError('--updates 至少覆盖所选训练图各一次')
    inputs = {'state_sha256': sha256_file(args.state),
              'model_config_sha256': sha256_file(args.repo / 'configs/model/diffeic.yaml'),
              'lpips_alexnet_sha256': sha256_file(args.lpips_alexnet) if args.lpips_alexnet else None}
    if args.mode == 'test' and inputs != report['inputs']:
        raise ValueError('基础权重、模型配置或 LPIPS 权重与 fit 报告不一致')
    model = load_model(args.repo, args.state, device, cfg['xformers'])
    schedule = pilot.SpatialSchedule(model.alphas_cumprod, cfg['strength'])
    steps, global_alphas = pilot.shared.global_schedule(model, cfg['steps'])
    timesteps = torch.tensor(steps, device=model.device)
    alpha, _, _, _ = schedule.parameters(timesteps, torch.zeros((1, 1, 1, 1), device=model.device))
    torch.testing.assert_close(alpha.flatten(), global_alphas, rtol=1e-6, atol=1e-8)
    targets, sequences = find_targets(model)
    layout = [name for name, _ in targets]
    if args.mode == 'test' and (layout != report['resblocks'] or steps != report['timesteps']):
        raise ValueError('ResBlock 布局或采样时间表与 fit 报告不一致')
    adapters = make_adapters(targets, cfg, model.device)
    learned = load_lpips(args.lpips_alexnet)
    with torch.no_grad():
        text = model.get_learned_conditioning([''])
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprints = {}
    with TemporaryDirectory(dir=args.output) as temporary:
        stream = Path(temporary) / 'native.bin'
        if args.mode == 'test':
            states = torch.load(args.fit_dir / 'adapters.pt', map_location='cpu', weights_only=True)
            if states.keys() != adapters.keys():
                raise ValueError('适配器权重的实验组与协议不符')
            for name, adapter in adapters.items():
                adapter.load_state_dict(states[name])
        else:
            training = fit(model, schedule, targets, sequences, adapters, text, train_paths, cfg, stream, fingerprints)
            torch.save({name: {key: value.cpu() for key, value in adapter.state_dict().items()}
                        for name, adapter in adapters.items()}, args.output / 'adapters.pt')
            save_json(args.output / 'training.json', training)
        for adapter in adapters.values():
            adapter.eval()
        summary = evaluate(model, schedule, timesteps, targets, adapters, text, paths, cfg, stream, args.output,
                           split, learned, fingerprints if args.mode != 'test' else None)
    metadata = {'protocol': PROTOCOL, 'mode': args.mode, 'configuration': cfg, 'inputs': inputs,
                'device': str(model.device), 'torch': str(torch.__version__), 'timesteps': steps, 'resblocks': layout,
                'arms': {name: {'schedule': map_name, 'film_scope': scope, 'lora': scope is not None}
                         for name, (map_name, scope) in ARMS.items()},
                'adapter_parameters': {name: {family: sum(p.numel() for p in module.parameters())
                                              for family, module in (('film', adapter.film), ('lora', adapter.lora))}
                                       for name, adapter in adapters.items()}}
    if args.mode != 'test':
        metadata['div2k_rgb_sha256'] = fingerprints
        metadata['train_images'] = [path.name for path in train_paths]
        metadata['adapters_sha256'] = sha256_file(args.output / 'adapters.pt')
    else:
        metadata['adapters_sha256'] = report['adapters_sha256']
    save_json(args.output / 'summary.json', {**metadata, **summary})
    if args.mode == 'fit':
        save_json(args.output / 'fit.json', metadata)


def self_test():
    torch.set_num_threads(1)
    torch.manual_seed(21)
    # 检查全局退化、局部系数、两种后验端点和空间打乱。
    alpha_base = (1 - torch.linspace(.001, .02, 1000)).cumprod(0)
    schedule = pilot.SpatialSchedule(alpha_base, 2.)
    hint = torch.randn(1, 4, 8, 12)
    entropy = torch.arange(24, dtype=torch.float32).view(1, 1, 4, 6)
    grids = spatial_grids(hint, entropy)
    assert not torch.equal(grids['entropy'], grids['shuffled'])
    assert schedule_checks(schedule, grids)['max_spatial_timestep_range'] > 1
    t = torch.tensor([480])
    a, features, _, _ = schedule.parameters(t, grids['entropy'])
    p = schedule.parameters(torch.tensor([180]), grids['entropy'])[0]
    g = schedule.parameters(t, grids['global'])[0]
    torch.testing.assert_close(g, alpha_base[t].view(1, 1, 1, 1).expand_as(g), rtol=0, atol=0)
    clean, noise, innovation = (torch.randn_like(hint) for _ in range(3))
    noisy = local_q_sample(clean, a, noise)
    # 以高斯条件分布的协方差形式独立计算局部后验。
    covariance = (a / p).sqrt() * (1 - p)
    gain = covariance / (1 - a)
    expected = p.sqrt() * clean + gain * (noisy - a.sqrt() * clean)
    expected += ((1 - p) - gain * covariance).sqrt() * innovation
    torch.testing.assert_close(local_reverse(noisy, noise, a, p, innovation), expected)
    torch.testing.assert_close(local_reverse(noisy, noise, a, torch.ones_like(a), innovation), clean)
    assert not torch.equal(local_q_sample(clean, g, noise), noisy)

    class ResBlockFixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_channels = 4
            self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(6, 4))
            self.out_layers = nn.Sequential(nn.GroupNorm(2, 4), nn.SiLU(), nn.Conv2d(4, 4, 1))

        def forward(self, x, emb):
            return x + self.out_layers(x + self.emb_layers(emb)[..., None, None])

    class SequenceFixture(nn.ModuleList):
        def forward(self, x, emb):
            for block in self:
                x = block(x, emb)
            return x

    unet = SequenceFixture([ResBlockFixture(), ResBlockFixture()]).requires_grad_(False)
    control = SequenceFixture([ResBlockFixture()]).requires_grad_(False)
    targets = [('unet.middle_block.0', unet[0]), ('unet.output_blocks.0.0', unet[1]),
               ('control.input_blocks.1.0', control[0])]
    adapters = make_adapters(targets, {'seed': 21, 'rank': 2, 'film_width': 3}, hint.device)
    assert [len(adapters[arm].film) for arm in ('entropy_lora', 'entropy_single', 'entropy_unet',
                                                'entropy_multiscale')] == [0, 1, 2, 3]
    adapter = adapters['entropy_multiscale']
    for arm in ('global_multiscale', 'shuffled_multiscale'):
        for key, value in adapters[arm].state_dict().items():
            torch.testing.assert_close(value, adapter.state_dict()[key], rtol=0, atol=0)
    emb = torch.randn(1, 6)

    def predict():
        small = control(F.avg_pool2d(hint, 2), emb)
        return unet(hint + F.interpolate(small, size=hint.shape[-2:], mode='nearest'), emb)

    baseline = predict()
    with ExitStack() as stack:
        checkpoint_sequences([unet, control], stack)
        with adapter.inject(targets, features):
            out = predict()
            torch.testing.assert_close(out, baseline, rtol=0, atol=0)
            out.square().mean().backward()
    for branch in (*adapter.film.values(), *adapter.lora.values()):
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in branch.parameters())
    assert all(p.grad is None for module in (unet, control) for p in module.parameters())
    torch.optim.SGD(adapter.parameters(), lr=.01).step()
    with adapter.inject(targets, features):
        changed = predict()
    with adapter.inject(targets, features.flip(-1)):
        shifted = predict()
    assert not torch.equal(changed, shifted)
    torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)
    print('CPU 自检通过：局部 DDPM、等初始化、跨尺度 FiLM、LoRA 梯度和 hook 清理')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('self-test', help='CPU 自检，不读取模型权重或数据')
    for mode, help_text in (
        ('smoke', '少量 DIV2K 训练图的实码流、训练与重建试跑'),
        ('fit', 'DIV2K 800 张训练、100 张独立校准；写出终测所需权重和协议'),
        ('test', '读取锁定的 fit 结果，仅做 Kodak 24 张全尺寸终测'),
    ):
        sub = modes.add_parser(mode, help=help_text)
        sub.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
        sub.add_argument('--state', type=Path, required=True, help='08 prepare 的合并纯张量 state_dict')
        sub.add_argument('--output', type=Path, required=True, help='新输出目录')
        sub.add_argument('--device', choices=('cpu', 'cuda'), default='cpu' if mode == 'smoke' else 'cuda')
        sub.add_argument('--lpips-alexnet', type=Path, help='可选本地 torchvision AlexNet 权重 alexnet-owt-7be5be79.pth')
        if mode == 'test':
            sub.add_argument('--fit-dir', type=Path, required=True)
            sub.add_argument('--kodak', type=Path, default=ROOT / 'data/kodak')
            continue
        sub.add_argument('--train-hr', type=Path, required=True, help='官方 DIV2K_train_HR PNG 目录')
        if mode == 'fit':
            sub.add_argument('--valid-hr', type=Path, required=True, help='官方 DIV2K_valid_HR PNG 目录')
        else:
            sub.add_argument('--train-names', nargs='+', default=['0001.png'], help='本地可用的官方训练图文件名')
        sub.add_argument('--updates', type=int, help='每个可训练组的更新次数，默认覆盖训练图一次')
        sub.add_argument('--crop-size', type=int, default=128 if mode == 'smoke' else 256)
        sub.add_argument('--steps', type=int, default=4 if mode == 'smoke' else 50)
        sub.add_argument('--seed', type=int, default=231)
        sub.add_argument('--eval-seeds', type=int, nargs='+', default=[231] if mode == 'smoke' else [231, 1231])
        sub.add_argument('--strength', type=float, default=2., help='局部 log-SNR 位移强度')
        sub.add_argument('--rank', type=int, default=4)
        sub.add_argument('--film-width', type=int, default=16)
        sub.add_argument('--lora-lr', type=float, default=1e-5)
        sub.add_argument('--film-lr', type=float, default=1e-4)
        sub.add_argument('--activation-checkpoint', action=argparse.BooleanOptionalAction, default=True)
        sub.add_argument('--xformers', action='store_true', help='在已安装兼容 xformers 的 CUDA 上启用')
    args = parser.parse_args()
    if args.mode == 'self-test':
        self_test()
        return
    if args.mode != 'test':
        if not 64 <= args.crop_size <= 512 or args.crop_size % 64 or not 3 <= args.steps <= 1000:
            parser.error('裁剪须为 64 的倍数且在 64–512 内；采样需 3–1000 步以覆盖中间时间步')
        if args.mode == 'fit' and args.crop_size <= 160:
            parser.error('完整 fit 的裁剪至少需要 192px 以计算五尺度 MS-SSIM')
        if not 1 <= args.rank <= 64 or args.film_width < 1 or not all(
                math.isfinite(v) and v > 0 for v in (args.film_lr, args.lora_lr, args.strength)):
            parser.error('时间表强度、微调学习率和适配器宽度须为正，LoRA 秩须在 1–64 内')
        if args.seed < 0 or any(seed < 0 for seed in args.eval_seeds) or len(set(args.eval_seeds)) != len(args.eval_seeds):
            parser.error('随机种子须为非负整数，评估种子须各不相同')
        if args.mode == 'smoke' and (len(set(args.train_names)) != len(args.train_names)
                                     or not set(args.train_names).issubset(splits.TRAIN_NAMES)):
            parser.error('试跑仅接受不重复的官方 DIV2K 训练文件名 0001.png–0800.png')
    try:
        run(args)
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
