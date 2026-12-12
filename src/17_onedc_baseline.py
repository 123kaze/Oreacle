#!/usr/bin/env python3
"""用 OneDC 发布权重生成真实文件，单独回放和评估，不做训练。"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def load_model(args):
    """从本地配置搭骨架，只在整个发布权重 strict 加载后运行。"""
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    SRC = args.repo.resolve() / 'src'
    sys.path.insert(0, str(SRC))
    from models.sd15_onedc_codec_stage1 import model_sd15_with_codec_stage1 as one

    for path in (args.unet_config, args.scheduler_config, args.vae / 'config.json',
                 args.checkpoint_dir / 'model.safetensors', args.checkpoint_dir / 'model_1.safetensors'):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError('真实 OneDC 评估需要 CUDA')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    accelerator = Accelerator(mixed_precision='no')
    if accelerator.num_processes != 1:
        raise RuntimeError('此验收只支持单进程')
    cfg = OmegaConf.load(SRC / 'config_inference.yaml')
    cfg.use_codeformer = False
    cfg.use_large_vae = True
    for key in ('unet_ckpt', 'codec_ckpt', 'vae_ckpt', 'control_ckpt', 'unet_ckpt_lora', 'codeformer_ckpt', 'guidance_ckpt'):
        cfg[key] = None
    unet_config = json.loads(args.unet_config.read_text())
    scheduler_config = json.loads(args.scheduler_config.read_text())
    load_vae = one.AutoencoderKL_patch_attn.from_pretrained
    # 上游会先下载整套 SD1.5 UNet 再覆盖所有权重，并加载随后被替换的 TAESD。
    # 严格加载排除随机初始化残留；仅跳过这两项冗余下载。
    with patch.object(UNet2DConditionModel, 'from_pretrained',
                      side_effect=lambda *a, **kw: UNet2DConditionModel.from_config(unet_config)), \
         patch.object(DDIMScheduler, 'from_pretrained',
                      side_effect=lambda *a, **kw: DDIMScheduler.from_config(scheduler_config)), \
         patch.object(one.AutoencoderTiny, 'from_pretrained', side_effect=lambda *a, **kw: one.DummyModule()), \
         patch.object(one.AutoencoderKL_patch_attn, 'from_pretrained',
                      side_effect=lambda *a, **kw: load_vae(str(args.vae), local_files_only=True,
                                                            use_safetensors=True, torch_dtype=torch.float32)):
        model = one.SD15_1step_codec_stage1(cfg, accelerator)
    model.feedforward_model.load_state_dict(load_file(args.checkpoint_dir / 'model.safetensors'), strict=True)
    model.codec_model.load_state_dict(load_file(args.checkpoint_dir / 'model_1.safetensors'), strict=True)
    model.codec_model.update(force=True)
    model.codec_model.debug = False
    model.eval()
    model.requires_grad_(False)
    return model, accelerator.device


def measure(device, action):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = action()
    torch.cuda.synchronize(device)
    return result, {'seconds': time.perf_counter() - start,
                    'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
                    'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20}


def reconstruction(model, device, stream, output):
    decoded, timing = measure(device, lambda: model.decode(fp=str(stream)))
    if decoded.ndim != 4 or decoded.shape[:2] != (1, 3) or not torch.isfinite(decoded).all():
        raise RuntimeError('OneDC 解码输出形状或数值不符')
    pixels = ((decoded[0].float().clamp(-1, 1) + 1) * 127.5 + .5).clamp(0, 255)
    pixels = pixels.byte().permute(1, 2, 0).cpu().numpy()
    with output.open('xb') as file:
        Image.fromarray(pixels).save(file, format='PNG')
    return pixels, timing


@torch.no_grad()
def run(args):
    model, device = load_model(args)
    if args.action == 'decode':
        pixels, timing = reconstruction(model, device, args.stream, args.output)
        print(json.dumps({'shape': list(pixels.shape), 'input_sha256': sha256(args.stream), **timing}))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in args.images:
        ref = read_rgb(path)
        h, w = ref.shape[:2]
        image = torch.from_numpy(ref).to(device).permute(2, 0, 1)[None].contiguous().float() / 127.5 - 1
        stream_path = args.output / f'{path.stem}.bin'
        image_path = args.output / f'{path.stem}.png'
        # OneDC 发布版分析 VAE 采样 posterior，每张图显式重置种子。
        torch.manual_seed(args.seed)
        (data, report), encode = measure(device, lambda: model.encode(image, fp=str(stream_path)))
        disk_data = stream_path.read_bytes()
        if data != disk_data or not disk_data:
            raise RuntimeError(f'{path.name}: 内存和落盘码流不同或为空')
        bpp = 8 * len(disk_data) / (h * w)
        if not math.isclose(bpp, float(report['bpp_file']), rel_tol=1e-9):
            raise RuntimeError(f'{path.name}: 发布版 bpp 与实际文件字节不符')
        pixels, decode = reconstruction(model, device, stream_path, image_path)
        if pixels.shape != ref.shape:
            raise RuntimeError(f'{path.name}: 原图和解码图尺寸不同')
        row = {'image': path.name, 'size': [w, h], 'actual_bytes': len(disk_data), 'actual_bpp': bpp,
               'stream_sha256': hashlib.sha256(disk_data).hexdigest(), 'stream_breakdown': report,
               'encode': encode, 'decode': decode}
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    save_json(args.output / 'baseline.json', {'seed': args.seed, 'checkpoint': args.checkpoint_dir.name,
              'device': torch.cuda.get_device_name(device), 'rows': rows})


@torch.no_grad()
def score(args):
    import pyiqa

    models = {k: pyiqa.create_metric(name, device='cpu', **kw) for k, name, kw in (
        ('ms_ssim_rgb', 'ms_ssim', {'test_y_channel': False}), ('lpips_alex', 'lpips', {}), ('dists', 'dists', {}))}
    report = json.loads((args.baseline / 'baseline.json').read_text())
    for row in report['rows']:
        original = args.reference / row['image']
        prediction = args.baseline / (original.stem + '.png')
        ref, pred = read_rgb(original), read_rgb(prediction)
        if ref.shape != pred.shape:
            raise ValueError(f'{original}: 评估尺寸不符')
        mse = np.mean(((ref.astype(np.float64) - pred) / 255)**2)
        x, y = [torch.from_numpy(item).movedim(-1, 0)[None].float() / 255 for item in (ref, pred)]
        row['metrics'] = {'psnr_db': -10 * math.log10(mse) if mse else None,
                          **{k: float(metric(y, x).item()) for k, metric in models.items()}}
    report['mean_actual_bpp'] = float(np.mean([row['actual_bpp'] for row in report['rows']]))
    report['fid'] = None
    report['fid_skip_reason'] = '小样本基线不解释 FID'
    save_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('run', 'decode'):
        item = sub.add_parser(action)
        item.add_argument('--repo', type=Path, default=ROOT / 'third_party/OneDC')
        item.add_argument('--seed', type=int, default=231)
        for key in ('unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'output'):
            item.add_argument(f'--{key}', type=Path, required=True)
        if action == 'run':
            item.add_argument('--images', type=Path, nargs='+', required=True)
        else:
            item.add_argument('--stream', type=Path, required=True)
    item = sub.add_parser('score')
    for key in ('baseline', 'reference', 'output'):
        item.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'输出已存在，不覆盖: {args.output}')
    if args.action == 'run' and len({path.stem for path in args.images}) != len(args.images):
        parser.error('输入图像的文件基本名不能重复')
    if args.action == 'score':
        score(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
