#!/usr/bin/env python3
"""DiffEIC 空间步长真码流验收：只改 LFGCM 主潜变量，不训练或改扩散。"""

import argparse
import hashlib
import importlib.util
import io
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
# 版本、模式、log2 步长参数（Q8）、原图宽高；头部开销按实际字节计入。
HEADER = struct.Struct('>4sBhhHH')
MAGIC = b'SQ01'
MODES = ('uniform', 'entropy', 'shuffled')


@dataclass(frozen=True)
class Quantization:
    mode: str
    scale_q8: int
    beta_q8: int

    def validate(self):
        if self.mode not in MODES or not -256 <= self.scale_q8 <= 256 or not -256 <= self.beta_q8 <= 256:
            raise ValueError('不支持的量化配置')
        if self.mode == 'uniform' and self.beta_q8 != 0:
            raise ValueError('统一步长的 beta 必须为 0')


def load_gate_methods(path):
    spec = importlib.util.spec_from_file_location('entropy_gate_methods', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'无法读取 09 实验脚本: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def squeeze(x, anchor):
    """沿用上游的行序列与奇偶列打包。"""
    from utils.ckbd import ckbd_anchor_sequeeze, ckbd_nonanchor_sequeeze

    return (ckbd_anchor_sequeeze if anchor else ckbd_nonanchor_sequeeze)(x)


def unsqueeze(x, anchor):
    from utils.ckbd import ckbd_anchor_unsequeeze, ckbd_nonanchor_unsequeeze

    return (ckbd_anchor_unsequeeze if anchor else ckbd_nonanchor_unsequeeze)(x)


def get_cdf(codec):
    gaussian = codec.gaussian_conditional
    return (gaussian.quantized_cdf.tolist(), gaussian.cdf_length.reshape(-1).int().tolist(),
            gaussian.offset.reshape(-1).int().tolist())


def hyper_entropy_proxy(codec, first_scales):
    """仅用第一 slice 的初始概率在所有格上建代理，包括假想的 non-anchor 位置。"""
    gaussian = codec.gaussian_conditional
    cdf = gaussian.quantized_cdf.cpu().to(torch.float64)
    lengths = gaussian.cdf_length.reshape(-1).cpu()
    probability = cdf.diff() / cdf.gather(1, (lengths - 1).long().unsqueeze(1))
    # 尾部 escape 只算作一个类别，CDF 填充不进统计。
    valid = torch.arange(probability.shape[-1])[None, :] < (lengths - 1)[:, None]
    probability = torch.where(valid, probability, 0.)
    lut = -(probability * probability.clamp_min(1e-300).log2()).sum(-1)
    indexes = gaussian.build_indexes(first_scales).cpu().long()
    return lut[indexes].sum(dim=1, keepdim=True)


def step_map(proxy, params, z_payload, device):
    params.validate()
    normalized = torch.zeros_like(proxy)
    if params.mode != 'uniform':
        lo, hi = torch.quantile(proxy.flatten(), torch.tensor([0.1, 0.9], dtype=proxy.dtype))
        if hi > lo:
            normalized = ((proxy - lo) / (hi - lo)).clamp(0, 1)
        if params.mode == 'shuffled':
            # 只依赖已收到的 z 码流，不传随机种子或位置图。
            seed = int.from_bytes(hashlib.sha256(z_payload).digest()[:8], 'big')
            generator = torch.Generator(device='cpu').manual_seed(seed)
            indexes = torch.randperm(normalized.numel(), generator=generator)
            normalized = normalized.flatten()[indexes].view_as(normalized)
    centered = normalized - normalized.mean()
    delta = torch.exp2((params.scale_q8 + params.beta_q8 * centered) / 256)
    return delta.to(device=device, dtype=torch.float32)


def modeled_spatial_cost(codec, symbol_parts, index_parts):
    """逐格累计 -log2 CDF 概率；escape 的额外旁路位不归因给格子。"""
    gaussian = codec.gaussian_conditional
    cdf = gaussian.quantized_cdf.cpu()
    last = gaussian.cdf_length.cpu().reshape(-1) - 2
    offsets = gaussian.offset.cpu().reshape(-1)
    costs = []
    escape_count = 0
    for i, (symbols, indexes) in enumerate(zip(symbol_parts, index_parts)):
        row = indexes.cpu().long()
        terminal = last[row]
        cell = symbols.cpu() - offsets[row]
        escape = (cell < 0) | (cell >= terminal)
        escape_count += int(escape.sum())
        cell = torch.where(escape, terminal, cell).long()
        mass = cdf[row, cell + 1] - cdf[row, cell]
        total = cdf[row, (terminal + 1).long()]
        bits = torch.log2(total.float() / mass).sum(dim=1, keepdim=True)
        costs.append(unsqueeze(bits, anchor=i % 2 == 0))
    return torch.stack(costs).sum(0), escape_count


def symbol_digest(parts):
    state = hashlib.sha256()
    for part in parts:
        state.update(part.detach().cpu().numpy().astype('<i4', copy=False).tobytes())
    return state.hexdigest()


def process_y(codec, z_strings, shape, params, *, y=None, payload=None):
    """同一份因果循环服务两端，每一步只参考已量化/已解码的符号。"""
    from compressai.ans import BufferedRansEncoder, RansDecoder

    encoder_side = y is not None
    if encoder_side == (payload is not None) or len(z_strings) != 1:
        raise ValueError('只支持单图，并要求在源 y 与码流中二选一')
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        z_hat = codec.entropy_bottleneck.decompress(z_strings, shape)
        hyper = codec.hyper_dec(z_hat)
        first = codec.entropy_parameters_anchor[0](hyper)
        proxy = hyper_entropy_proxy(codec, first.chunk(2, 1)[0])
        delta = step_map(proxy, params, z_strings[0], hyper.device)
        cdf = get_cdf(codec)
        gaussian = codec.gaussian_conditional
        recovered, symbol_parts, index_parts = [], [], []
        if encoder_side:
            slices = y.split(tuple(codec.slice_ch), dim=1)
        else:
            decoder = RansDecoder()
            decoder.set_stream(payload)
        for i, width in enumerate(codec.slice_ch):
            prev = codec.channel_context[i](torch.cat(recovered, dim=1)) if i else None
            anchor_params = first if i == 0 else codec.entropy_parameters_anchor[i](torch.cat([prev, hyper], dim=1))
            for is_anchor in (True, False):
                if is_anchor:
                    group_params = anchor_params
                else:
                    local = codec.local_context[i](anchor_hat)
                    conditions = [local, hyper] if i == 0 else [local, prev, hyper]
                    group_params = codec.entropy_parameters_nonanchor[i](torch.cat(conditions, dim=1))
                scales, means = [squeeze(t, is_anchor) for t in group_params.chunk(2, 1)]
                local_delta = squeeze(delta, is_anchor)
                indexes = gaussian.build_indexes(scales / local_delta)
                if encoder_side:
                    values = squeeze(slices[i], is_anchor)
                    symbols = torch.round((values - means) / local_delta).to(torch.int32)
                else:
                    values = decoder.decode_stream(indexes.reshape(-1).tolist(), *cdf)
                    symbols = torch.as_tensor(values, dtype=torch.int32, device=means.device).reshape(means.shape)
                symbol_parts.append(symbols)
                index_parts.append(indexes)
                y_hat_group = unsqueeze(symbols.to(means.dtype) * local_delta + means, is_anchor)
                if is_anchor:
                    anchor_hat = y_hat_group
                else:
                    recovered.append(anchor_hat + y_hat_group)
            if recovered[-1].shape[1] != width:
                raise ValueError('解出的通道数与模型切片配置不一致')
        if encoder_side:
            encoder = BufferedRansEncoder()
            symbols = torch.cat([group.flatten() for group in symbol_parts]).tolist()
            indexes = torch.cat([group.flatten() for group in index_parts]).tolist()
            encoder.encode_with_indexes(symbols, indexes, *cdf)
            payload = encoder.flush()
            cost, escapes = modeled_spatial_cost(codec, symbol_parts, index_parts)
        else:
            cost, escapes = None, None
        return {'payload': payload, 'y_hat': torch.cat(recovered, dim=1), 'z_hat': z_hat,
                'symbol_sha256': symbol_digest(symbol_parts), 'cdf_index_sha256': symbol_digest(index_parts),
                'proxy': proxy, 'delta': delta, 'modeled_bits': cost, 'escape_symbols': escapes}
    finally:
        torch.backends.cudnn.deterministic = deterministic


def serialize_native(shape, y_payload, z_strings):
    from utils.utils import write_body

    data = io.BytesIO()
    write_body(data, shape, [[y_payload], z_strings])
    return data.getvalue()


def parse_file(path):
    from utils.utils import read_body

    with path.open('rb') as stream:
        magic, mode, scale, beta, width, height = HEADER.unpack(stream.read(HEADER.size))
        if magic != MAGIC or mode >= len(MODES) or not width or not height:
            raise ValueError('不是有效的 SQ01 实验码流')
        params = Quantization(MODES[mode], scale, beta)
        params.validate()
        streams, shape = read_body(stream)
        if len(streams) != 2 or stream.read(1):
            raise ValueError('码流布局不匹配或文件有尾随字节')
    return params, (width, height), streams, shape


def check_roundtrip(codec, file, encoded, params, dimensions):
    file_params, file_size, streams, shape = parse_file(file)
    if file_params != params or file_size != dimensions:
        raise ValueError('码流头部无法恢复相同配置和尺寸')
    decoded = process_y(codec, streams[1], shape, file_params, payload=streams[0][0])
    for key in ('symbol_sha256', 'cdf_index_sha256'):
        if encoded[key] != decoded[key]:
            raise RuntimeError(f'{file.name}: 两端 {key} 不一致')
    for key in ('y_hat', 'z_hat', 'delta'):
        if not torch.equal(encoded[key], decoded[key]):
            raise RuntimeError(f'{file.name}: 两端 {key} 不逐元素一致')
    return decoded


@torch.no_grad()
def run(args):
    methods = load_gate_methods(args.gate_script)
    model = methods.make_model(args)
    from utils.image import pad

    image = np.array(Image.open(args.image).convert('RGB'))
    h, w = image.shape[:2]
    control = torch.tensor(pad(image, scale=64), device=model.device).permute(2, 0, 1)[None].contiguous()
    control = control.float() / 255
    ref = model.encode_first_stage(control * 2 - 1).mode() * model.scale_factor
    codec = model.preprocess_model
    # 从原版编码直接取得同一个 y，避免再次执行 GPU 分析网络产生数值漂移。
    analysis_latents = []

    def save_analysis_latent(_module, _inputs, output):
        analysis_latents.append(output)

    hook = codec.encoder.register_forward_hook(save_analysis_latent)
    try:
        native = codec.compress(control, ref)
    finally:
        hook.remove()
    (y,) = analysis_latents
    z_strings = native['strings'][1]
    shape = tuple(native['shape'])
    stock = serialize_native(shape, native['strings'][0][0], z_strings)
    unit = process_y(codec, z_strings, shape, Quantization('uniform', 0, 0), y=y)
    if serialize_native(shape, unit['payload'], z_strings) != stock:
        raise RuntimeError('Δ=1 的整个原生码流与 DiffEIC 发布版不同')
    print(f'Δ=1 与原版码流逐字节一致: {len(stock)} bytes', flush=True)
    full_hint, full_h = methods.decode_with_entropy(model, _write_native(args.output, stock))
    if not torch.isfinite(full_hint).all():
        raise RuntimeError('原版条件重建无效')
    del full_hint
    proxy_flat = unit['proxy'].flatten().numpy()
    full_flat = full_h.flatten().cpu().numpy()
    from scipy.stats import spearmanr

    rank_correlation = float(spearmanr(proxy_flat, full_flat).statistic)
    if not np.isfinite(rank_correlation):
        rank_correlation = None
    rows = []
    for params in (Quantization('uniform', 0, 0), Quantization('entropy', 0, args.beta_q8),
                   Quantization('shuffled', 0, args.beta_q8), Quantization('entropy', 0, -args.beta_q8)):
        encoded = unit if params.beta_q8 == 0 else process_y(codec, z_strings, shape, params, y=y)
        payload = serialize_native(shape, encoded['payload'], z_strings)
        file = args.output / f'{params.mode}_{params.beta_q8:+d}.sq01'
        with file.open('xb') as stream:
            stream.write(HEADER.pack(MAGIC, MODES.index(params.mode), params.scale_q8, params.beta_q8, w, h))
            stream.write(payload)
        decoded = check_roundtrip(codec, file, encoded, params, (w, h))
        delta = decoded['delta'].flatten()
        proxy = decoded['proxy'].flatten()
        # 按排序选固定数量的格子，避免 CDF 索引并列造成两个区间重叠。
        ordered = torch.argsort(proxy, stable=True)
        count = max(1, proxy.numel() // 4)
        low, high = ordered[:count], ordered[-count:]
        cost = encoded['modeled_bits'].flatten()
        report = {'mode': params.mode, 'scale_q8': params.scale_q8, 'beta_q8': params.beta_q8,
                  'actual_bytes': file.stat().st_size, 'bpp': 8 * file.stat().st_size / (h * w),
                  'y_bytes': len(encoded['payload']), 'z_bytes': len(z_strings[0]),
                  'delta_min': float(delta.min()), 'delta_max': float(delta.max()),
                  'delta_low_entropy_quartile': float(delta[low.to(delta.device)].mean()),
                  'delta_high_entropy_quartile': float(delta[high.to(delta.device)].mean()),
                  'modeled_bits_per_cell_low_entropy_quartile': float(cost[low].mean()),
                  'modeled_bits_per_cell_high_entropy_quartile': float(cost[high].mean()),
                  'escape_symbols': encoded['escape_symbols'],
                  'y_mse': float((y - decoded['y_hat']).square().mean()),
                  'symbol_sha256': decoded['symbol_sha256'], 'cdf_index_sha256': decoded['cdf_index_sha256'],
                  'roundtrip_exact': True}
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
        rows.append(report)
    summary = {'image': args.image.name, 'unit_native_bit_exact': True, 'stock_bytes': len(stock),
               'sq01_extra_header_bytes': HEADER.size, 'proxy_vs_full_h_spearman': rank_correlation,
               'equal_rate_comparison': False, 'control_finetuned': False, 'spatial_diffusion_schedule': False,
               'rows': rows}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _write_native(directory, stream):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'native.bin'
    with path.open('xb') as target:
        target.write(stream)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    parser.add_argument('--gate-script', type=Path, default=Path(__file__).with_name('09_diffeic_entropy_gate.py'))
    for name in ('state', 'image', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--beta-q8', type=int, default=160)
    parser.set_defaults(seed=231)
    args = parser.parse_args()
    if not 1 <= args.beta_q8 <= 256:
        parser.error('--beta-q8 范围为 1 到 256')
    run(args)


if __name__ == '__main__':
    main()
