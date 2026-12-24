#!/usr/bin/env python3
"""Frozen source selection for the independent 30-image Stage 44b run."""
import hashlib
import json
from pathlib import Path

STAGE42_MANIFEST_SHA256 = "d5f8a09c821a1424b3b673efdfa9724f8e66f02c81e6b681aa694ed068ea9eb4"
STAGE44B_SELECTION_SHA256 = "9af90706c54350f9f63e05eee77eacd1693dcfa6b3d688defa12b0c5838d4563"
STAGE42_PROTOCOL = "OneDC-budget42-v1"
PILOT_NAMES = {f"{dataset}_{index:02d}.png" for dataset in ("BSDS500", "CLICMobile") for index in range(4)}
DATASETS = ("BSDS500", "CLICMobile")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_new_sources(manifest):
    """Select fixed Stage 42 rows 04..18, 15 per stratum, disjoint from Stage 44 pilot."""
    if manifest.get("protocol") != STAGE42_PROTOCOL:
        raise ValueError("unexpected Stage 42 source protocol")
    rows = manifest.get("images")
    if not isinstance(rows, list) or len(rows) != 60:
        raise ValueError("Stage 42 manifest must have exactly 60 image rows")
    selected = []
    identities = set()
    names = set()
    for dataset in DATASETS:
        by_name = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Stage 42 source row is not an object")
            if row.get("dataset") != dataset:
                continue
            name = row.get("name")
            if name in by_name:
                raise ValueError(f"duplicate Stage 42 source name: {dataset}/{name}")
            by_name[name] = row
        expected_names = [f"{dataset}_{index:02d}.png" for index in range(30)]
        if set(by_name) != set(expected_names):
            raise ValueError(f"unexpected Stage 42 names in {dataset}")
        for index in range(4, 19):
            row = by_name[f"{dataset}_{index:02d}.png"]
            identity = row.get("rgb_sha256")
            if not isinstance(identity, str) or len(identity) != 64 or identity in identities:
                raise ValueError(f"invalid or duplicate RGB identity: {dataset}/{row['name']}")
            if row["name"] in PILOT_NAMES or row.get("seed") != 42000 + (0 if dataset == "BSDS500" else 30) + index:
                raise ValueError(f"source overlaps pilot or has unexpected fixed seed: {dataset}/{row['name']}")
            width, height = row.get("width"), row.get("height")
            if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
                raise ValueError(f"invalid source geometry: {dataset}/{row['name']}")
            if row.get("crop_xywh") != [0, 0, width, height]:
                raise ValueError(f"Stage 44b requires uncropped full images: {dataset}/{row['name']}")
            identities.add(identity)
            names.add(row["name"])
            selected.append(dict(row))
    if len(selected) != 30 or len(identities) != 30 or len(names) != 30:
        raise ValueError("Stage 44b selection must contain 30 distinct images")
    if sum(row["dataset"] == "BSDS500" for row in selected) != 15 or sum(
            row["dataset"] == "CLICMobile" for row in selected) != 15:
        raise ValueError("Stage 44b source strata must be exactly 15+15")
    return selected


def selection_record(manifest_path, selected):
    return {
        "protocol": "44b-diffeic-30-new-sources-v1",
        "stage42_manifest_sha256": sha256(manifest_path),
        "selection": "fixed Stage 42 names 04..18 inclusive in each dataset; excludes pilot names 00..03; no quality filter",
        "images": selected,
    }
