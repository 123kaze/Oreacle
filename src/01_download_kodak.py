#!/usr/bin/env python3
"""将标准 Kodak 测试集的 24 张无损图像下载到 data/kodak/（约 18 MB）。"""
import os
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "kodak"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MIRRORS = [
    "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png",
    "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/imgs/ex_ref.png",  # 预留的备用下载地址，当前未使用
    "https://huggingface.co/datasets/eugenesiow/Kodak/resolve/main/kodim{:02d}.png",
]


def download_kodak():
    ok = 0
    for idx in range(1, 25):
        out_path = DATA_DIR / f"kodim{idx:02d}.png"
        if out_path.exists() and out_path.stat().st_size > 10_000:
            ok += 1
            continue
        downloaded = False
        for tmpl in (MIRRORS[0], MIRRORS[2]):
            url = tmpl.format(idx)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                if len(data) > 10_000:
                    out_path.write_bytes(data)
                    downloaded = True
                    ok += 1
                    print(f"[{idx:02d}/24] Downloaded {out_path.name} ({len(data)/1024:.1f} KB)")
                    break
            except Exception as e:
                print(f"  Mirror failed for {url}: {e}")
        if not downloaded:
            raise RuntimeError(f"Failed to download kodim{idx:02d}.png from all mirrors.")
    total_mb = sum(p.stat().st_size for p in DATA_DIR.glob("*.png")) / (1024 * 1024)
    print(f"Kodak ready: {ok}/24 images ({total_mb:.2f} MB) in {DATA_DIR}")


if __name__ == "__main__":
    download_kodak()
