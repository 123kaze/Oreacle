#!/usr/bin/env python3
"""Create and verify the Stage 44b 30-source manifest from the locked Stage 42 archive."""
import argparse
import json
from pathlib import Path

import importlib.util
import sys

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("stage44b_protocol", HERE / "44b_diffeic_protocol.py")
_protocol = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _protocol
_spec.loader.exec_module(_protocol)


def verify_inputs(args):
    manifest_path = args.inputs / "sources.json"
    if _protocol.sha256(manifest_path) != _protocol.STAGE42_MANIFEST_SHA256:
        raise ValueError("Stage 42 sources.json digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = _protocol.select_new_sources(manifest)
    from PIL import Image
    for source in sources:
        path = args.inputs / source["dataset"] / source["name"]
        if not path.is_file():
            raise ValueError(f"missing fixed source: {path}")
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError(f"source is not RGB PNG: {path}")
            if list(image.size) != [source["width"], source["height"]]:
                raise ValueError(f"source dimensions differ from Stage 42: {path}")
            identity = hashlib_image(image)
            if identity != source["rgb_sha256"]:
                raise ValueError(f"source RGB identity mismatch: {path}")
    return _protocol.selection_record(manifest_path, sources)


def hashlib_image(image):
    import hashlib
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
    digest.update(image.convert("RGB").tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Stage 42 inputs root")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--selection-only", action="store_true", help="derive selection from locked manifest; source-file validation is deferred to remote preflight")
    args = parser.parse_args()
    manifest_path = args.inputs / "sources.json"
    if _protocol.sha256(manifest_path) != _protocol.STAGE42_MANIFEST_SHA256:
        raise ValueError("Stage 42 sources.json digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = _protocol.select_new_sources(manifest)
    selection = _protocol.selection_record(manifest_path, sources)
    if not args.selection_only:
        selection = verify_inputs(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: 30 sources (15 BSDS500 + 15 CLICMobile), disjoint from original eight")


if __name__ == "__main__":
    main()
