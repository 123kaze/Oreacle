#!/usr/bin/env python3
"""为新微调建立 DIV2K 训练/校准与 Kodak 纯测试清单，不下载或改动图像。"""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAIN_NAMES = tuple(f'{i:04}.png' for i in range(1, 801))
CALIBRATION_NAMES = tuple(f'{i:04}.png' for i in range(801, 901))
TEST_NAMES = tuple(f'kodim{i:02}.png' for i in range(1, 25))


def list_split(root, names):
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        examples = ', '.join(missing[:5])
        raise ValueError(f'{root} 缺少 {len(missing)}/{len(names)} 张官方命名图像，例如 {examples}')
    return [(root / name).resolve(strict=True) for name in names]


def fingerprint(path):
    with Image.open(path) as image:
        if image.format != 'PNG':
            raise ValueError(f'文件不是 PNG: {path}')
        rgb = image.convert('RGB')
        width, height = rgb.size
        # 哈希解码后的像素；重新压缩 PNG 或移除元数据不能绕过重叠检查。
        digest = hashlib.sha256(f'{width}x{height}:'.encode('ascii'))
        digest.update(rgb.tobytes())
    return width, height, digest.hexdigest()


def build_manifest(train_root, calibration_root, test_root):
    root_paths = {'train': train_root, 'calibration': calibration_root, 'test': test_root}
    expected = {'train': TRAIN_NAMES, 'calibration': CALIBRATION_NAMES, 'test': TEST_NAMES}
    paths_by_split = {split: list_split(root_paths[split], expected[split]) for split in expected}
    result = {'protocol': 'DIV2K-HR-800-100/Kodak-24', 'splits': {}}
    owners = {}
    # 先登记测试集，尽早拒绝被改名或重新保存的 Kodak 图。
    for split in ('test', 'calibration', 'train'):
        rows = []
        for name, path in zip(expected[split], paths_by_split[split]):
            w, h, digest = fingerprint(path)
            if split == 'test' and (w, h) not in ((768, 512), (512, 768)):
                raise ValueError(f'Kodak 尺寸不符: {path}: {w}x{h}')
            if digest in owners:
                other_split, other_path = owners[digest]
                raise ValueError(f'发现相同 RGB 图像: {split}:{path} = {other_split}:{other_path}')
            owners[digest] = (split, path)
            rows.append({'name': name, 'path': str(path), 'width': w, 'height': h, 'rgb_sha256': digest})
        result['splits'][split] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-hr', type=Path, required=True)
    parser.add_argument('--valid-hr', type=Path, required=True)
    parser.add_argument('--kodak', type=Path, default=ROOT / 'data/kodak')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/results/div2k_kodak_split.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'输出已存在，不覆盖: {args.output}')
    try:
        result = build_manifest(args.train_hr, args.valid_hr, args.kodak)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write('\n')
    print(', '.join(f'{split}={len(rows)}' for split, rows in result['splits'].items()))
    print(args.output)


if __name__ == '__main__':
    main()
