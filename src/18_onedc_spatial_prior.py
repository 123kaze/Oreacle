#!/usr/bin/env python3
"""OneDC 四分块空间量化核心：用同一因果循环做真码流与训练前向。"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import struct
from unittest.mock import patch

import numpy as np
import torch

ARMS = ('uniform', 'entropy', 'shuffled')
MAGIC = b'OQ01'
HEADER = struct.Struct('>4sBhh')


@dataclass(frozen=True)
class Step:
    arm: str
    scale_q8: int = 0
    beta_q8: int = 160

    def __post_init__(self):
        if self.arm not in ARMS or not -256 <= self.scale_q8 <= 256 or not -256 <= self.beta_q8 <= 256:
            raise ValueError('无效的 OneDC 空间步长参数')
        if self.arm == 'uniform' and self.beta_q8 != 0:
            raise ValueError('统一步长的 beta 必须为零')

    def pack(self, stock_body):
        return HEADER.pack(MAGIC, ARMS.index(self.arm), self.scale_q8, self.beta_q8) + stock_body

    @classmethod
    def unpack(cls, data):
        magic, index, scale, beta = HEADER.unpack_from(data)
        if magic != MAGIC or index >= len(ARMS):
            raise ValueError('不是 OQ01 实验码流')
        return cls(ARMS[index], scale, beta), data[HEADER.size:]


def entropy_lut(gaussian):
    cdf, length, _ = gaussian.get_cdf_info()
    cdf = np.asarray(cdf, dtype=np.float64)
    rows = np.arange(len(cdf))
    prob = np.diff(cdf, axis=1) / cdf[rows, length - 1][:, None]
    valid = np.arange(prob.shape[-1])[None] < (length - 1)[:, None]
    prob[~valid] = 0
    if np.any(prob[valid] <= 0) or not np.allclose(prob.sum(axis=1), 1):
        raise RuntimeError('OneDC CDF 无效')
    return torch.from_numpy(-(prob * np.log2(np.maximum(prob, 1e-300))).sum(1)).float()


def setup(codec, params, reduction, dtype):
    scales, means = codec.separate_prior(params)
    context = reduction(params) if reduction is not None else params
    masks = codec.get_mask_four_parts(*means.shape, dtype, means.device)
    return scales, means, context, masks


def contextual_prediction(prior, adaptor, recovered, context):
    return prior(adaptor(torch.cat((recovered, context), dim=1))).chunk(2, 1)


@torch.no_grad()
def proxy_entropy(codec, params, adaptors, prior, reduction, lut):
    """四分块均假定符号为零，熵图只依赖 z 给出的初始参数。"""
    scales, means, context, masks = setup(codec, params.detach(), reduction, params.dtype)
    recovered = None
    parts = []
    for i, mask in enumerate(masks):
        if i:
            scales, means = contextual_prediction(prior, adaptors[i - 1], recovered, context)
        packed = codec.combine_for_writing(scales * mask)
        indexes = codec.gaussian_encoder.build_indexes(packed).cpu().long()
        parts.append(lut[indexes].sum(dim=1, keepdim=True))
        current = means * mask
        recovered = current if recovered is None else recovered + current
    return torch.stack(parts).sum(dim=0)


def make_delta(proxy, config, like):
    centered = []
    for channel in proxy:
        values = channel.flatten().double()
        lo, hi = torch.quantile(values, values.new_tensor([.10, .90]))
        values = (values - lo) / (hi - lo) if hi > lo else torch.zeros_like(values)
        values = values.clamp(0, 1)
        values -= values.mean()
        if config.arm == 'shuffled':
            key = hashlib.sha256(channel.numpy().astype('<f4', copy=False).tobytes()).digest()
            rng = torch.Generator().manual_seed(int.from_bytes(key[:8], 'big'))
            values = values[torch.randperm(values.numel(), generator=rng)]
        centered.append(values.reshape_as(channel))
    offsets = torch.stack(centered)
    return torch.exp2((config.scale_q8 + config.beta_q8 * offsets) / 256).to(device=like.device, dtype=like.dtype)


class SpatialPrior:
    def __init__(self, codec, config, lut=None):
        if codec.force_zero_thres is not None:
            raise ValueError('实验只支持发布版无跳零阈值条件')
        self.codec = codec
        self.config = config
        self.lut = entropy_lut(codec.gaussian_encoder) if lut is None else lut
        self.trace = None

    def apply(self, params, adaptors, prior, reduction, *, y=None, write=False):
        codec = self.codec
        scales, means, context, masks = setup(codec, params, reduction, y.dtype if y is not None else params.dtype)
        proxy = (torch.zeros((params.shape[0], 1, *params.shape[-2:])) if self.config.arm == 'uniform'
                 else proxy_entropy(codec, params, adaptors, prior, reduction, self.lut))
        delta = make_delta(proxy, self.config, scales)
        residuals, symbols, scale_parts, packed_symbols, packed_scales = [], [], [], [], []
        recovered = None
        for i, mask in enumerate(masks):
            if i:
                scales, means = contextual_prediction(prior, adaptors[i - 1], recovered, context)
            mean_part = means * mask
            scale_part = scales * mask / delta
            scales_packed = codec.combine_for_writing(scale_part)
            if y is not None:
                residual = (y - mean_part) * mask / delta
                quantized = codec.quant(residual)
                values = codec.combine_for_writing(quantized)
                residuals.append(residual)
                symbols.append(quantized)
                scale_parts.append(scale_part)
            else:
                values = codec.gaussian_encoder.decode_stream(scales_packed, means.dtype, means.device)
                quantized = torch.cat((values,) * 4, dim=1) * mask
            current = quantized * delta + mean_part
            recovered = current if recovered is None else recovered + current
            if write or y is None:
                packed_symbols.append(values)
                packed_scales.append(scales_packed)
        if write or y is None:
            self.trace = {'y_hat': recovered, 'delta': delta, 'proxy': proxy,
                          'symbols': packed_symbols, 'indexes': [codec.gaussian_encoder.build_indexes(scales)
                                                               for scales in packed_scales]}
        if y is None:
            return recovered
        if write:
            return *packed_symbols, *packed_scales, recovered
        # 训练保持 OneDC 的 STE 量化；可微率项用归一化残差与尺度。
        def add_four(parts):
            return (parts[0] + parts[1]) + (parts[2] + parts[3])
        return add_four(residuals), add_four(symbols), recovered, add_four(scale_parts)

    @contextmanager
    def attach(self):
        def forward(y, common_params, a1, a2, a3, prior, y_spatial_prior_reduction=None, write=False):
            return self.apply(common_params, (a1, a2, a3), prior, y_spatial_prior_reduction, y=y, write=write)

        def decode(common_params, a1, a2, a3, prior, y_spatial_prior_reduction=None):
            return self.apply(common_params, (a1, a2, a3), prior, y_spatial_prior_reduction)

        with patch.object(self.codec, 'forward_four_part_prior', side_effect=forward), \
             patch.object(self.codec, 'decompress_four_part_prior', side_effect=decode):
            yield self
