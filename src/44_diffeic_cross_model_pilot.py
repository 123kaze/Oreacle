#!/usr/bin/env python3
"""Stage 44 DiffEIC cross-model pilot: source-only preflight scaffold.

This module deliberately does not import DiffEIC, torch, or any model loader.
It validates the frozen source identities, checkout/configuration, and supplied
asset hashes before a future runner may load a model.  The ``run`` command is
intentionally refused: the existing wrappers do not yet provide a safe,
locked cross-model execution path.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "44-diffeic-cross-model-pilot-v1"
STAGE42_PROTOCOL = "OneDC-budget42-v1"
STAGE42_IMAGES_SHA256 = "b39104fc9c6e29adc8301e17b212640e0b7401fde12bc79750e161650aa83251"

# These are the two released artifacts already pinned by 08_diffeic_baseline_smoke.py.
# The existing wrapper calls the second artifact ``lc``; Stage 44 names that role
# ``lfgcm`` and still requires the separate control and merged state hashes.
KNOWN_RELEASED_SHA256 = {
    "sd": "88ecb782561455673c4b78d05093494b9c539fc6bfc08f3a9a4a0dd7b0b10f36",
    "lfgcm": "bdea9c386e5b0387df5015ed6767a483d4961442f4a77a1c9a30149b14ad6a89",
}
STATE_ROLES = ("sd", "lfgcm", "control", "merged_state")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")

# Exact RGB identities from the frozen Stage 42 source manifest.  The eight
# rows are selected by identity, not by a mutable path or a new random draw.
PILOT_SOURCES = {
    ("BSDS500", "BSDS500_00.png"): {
        "rgb_sha256": "3f559475d31d0f388881499d6c715dbc83b65ffd007f879525ee786ca8afdcd3",
        "width": 481,
        "height": 321,
        "seed": 42000,
    },
    ("BSDS500", "BSDS500_01.png"): {
        "rgb_sha256": "ca8d7774206269da8d8fca7188a2ef8ef87a71f983e6a6eaaebf6fad80529779",
        "width": 481,
        "height": 321,
        "seed": 42001,
    },
    ("BSDS500", "BSDS500_02.png"): {
        "rgb_sha256": "4d7556343e796b8468d0378f38674fb2dfae4fb1e9cc0b71f950e8d97f01193c",
        "width": 481,
        "height": 321,
        "seed": 42002,
    },
    ("BSDS500", "BSDS500_03.png"): {
        "rgb_sha256": "ad392ef9120ae551c9de79d14fc97ee2d6ac3d6f110b30fdad97ebb9ad1754e5",
        "width": 481,
        "height": 321,
        "seed": 42003,
    },
    ("CLICMobile", "CLICMobile_00.png"): {
        "rgb_sha256": "35baf78f84e95e50e4ded4e8b50cdec4bb82a60fb99bc0d5eda965fa4e9ef71d",
        "width": 1512,
        "height": 2016,
        "seed": 42030,
    },
    ("CLICMobile", "CLICMobile_01.png"): {
        "rgb_sha256": "8b47a2402fd3399026c264605ee4c0a24a1204438fae22804cb599ae4adb18df",
        "width": 1512,
        "height": 2016,
        "seed": 42031,
    },
    ("CLICMobile", "CLICMobile_02.png"): {
        "rgb_sha256": "255c075de272485c4e77de689957e7f92a508b4909e08f26a9376e27de1de39e",
        "width": 2048,
        "height": 1152,
        "seed": 42032,
    },
    ("CLICMobile", "CLICMobile_03.png"): {
        "rgb_sha256": "5e7bd65a6c79afbe82053f12dfe1d390f9eeee91477f933fbdfa01f3fee9784d",
        "width": 2016,
        "height": 1512,
        "seed": 42033,
    },
}

SQ02_HEADER_BYTES = 14  # struct.Struct('>4sBBhhHH') in 13_diffeic_rate_matching.py
METRIC_HOOKS = {
    "lpips_alex": {"provider": "pyiqa", "phase": "postselection"},
    "dists": {"provider": "pyiqa", "phase": "postselection"},
    "psnr_db": {"provider": "local_rgb8", "phase": "postselection"},
    "ms_ssim_rgb": {"provider": "pyiqa", "phase": "postselection"},
    "pieapp": {"provider": "pyiqa", "phase": "postselection"},
}


class PreflightFailure(Exception):
    """A collection of actionable preflight blockers."""

    def __init__(self, errors: Iterable[str]):
        self.errors = [str(error) for error in errors if str(error)]
        super().__init__("; ".join(self.errors))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path, label: str, errors: List[str]) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        errors.append(f"missing {label}: {path}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        errors.append(f"cannot read {label} {path}: {type(error).__name__}: {error}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label} must be a JSON object: {path}")
        return None
    return value


def source_identity(image: Any) -> str:
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
    digest.update(image.convert("RGB").tobytes())
    return digest.hexdigest()


def verify_pilot_sources(manifest_path: Path, source_root: Optional[Path], errors: List[str]) -> Dict[str, Any]:
    manifest = read_json(manifest_path, "Stage 42 source manifest", errors)
    if manifest is None:
        return {"manifest": str(manifest_path), "images": []}

    if manifest.get("protocol") != STAGE42_PROTOCOL:
        errors.append(
            f"Stage 42 source manifest protocol must be {STAGE42_PROTOCOL!r}; "
            f"got {manifest.get('protocol')!r}"
        )
    rows = manifest.get("images")
    if not isinstance(rows, list):
        errors.append("Stage 42 source manifest images must be a list")
        rows = []
    if len(rows) != 60:
        errors.append(f"Stage 42 source manifest must contain 60 rows; got {len(rows)}")
    elif json_sha256(rows) != STAGE42_IMAGES_SHA256:
        errors.append(
            "Stage 42 source image list SHA-256 mismatch: "
            f"expected {STAGE42_IMAGES_SHA256}, got {json_sha256(rows)}"
        )

    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    datasets = set()
    for row in rows:
        if not isinstance(row, dict):
            errors.append("Stage 42 source manifest contains a non-object row")
            continue
        dataset, name = row.get("dataset"), row.get("name")
        if isinstance(dataset, str):
            datasets.add(dataset)
        if isinstance(dataset, str) and isinstance(name, str):
            key = (dataset, name)
            if key in by_key:
                errors.append(f"duplicate Stage 42 source row: {dataset}/{name}")
            by_key[key] = row
    if datasets != {"BSDS500", "CLICMobile"}:
        errors.append(f"Stage 44 source manifest may contain only BSDS500 and CLICMobile; got {sorted(datasets)}")
    for dataset in ("BSDS500", "CLICMobile"):
        count = sum(1 for row in rows if isinstance(row, dict) and row.get("dataset") == dataset)
        if count != 30:
            errors.append(f"Stage 42 source manifest must contain 30 {dataset} rows; got {count}")

    root = (source_root or manifest_path.parent).resolve()
    verified = []
    try:
        from PIL import Image
    except ImportError as error:
        errors.append(f"Pillow is required to verify exact RGB identities: {error}")
        Image = None

    for (dataset, name), expected in PILOT_SOURCES.items():
        row = by_key.get((dataset, name))
        if row is None:
            errors.append(f"missing fixed Stage 42 row: {dataset}/{name}")
            continue
        for field in ("rgb_sha256", "width", "height", "seed"):
            if row.get(field) != expected[field]:
                errors.append(
                    f"{dataset}/{name} {field} differs from the locked Stage 42 identity: "
                    f"expected {expected[field]!r}, got {row.get(field)!r}"
                )
        if row.get("crop_xywh") != [0, 0, expected["width"], expected["height"]]:
            errors.append(f"{dataset}/{name} must use the full uncropped Stage 42 image")
        path = root / dataset / name
        if not path.is_file():
            errors.append(f"missing fixed source PNG: {path}")
            continue
        if Image is None:
            continue
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    errors.append(f"fixed source is not an RGB PNG: {path}")
                    continue
                if image.size != (expected["width"], expected["height"]):
                    errors.append(f"fixed source geometry changed: {path}: {image.size}")
                    continue
                actual = source_identity(image)
        except Exception as error:  # Pillow decoder errors are part of preflight output.
            errors.append(f"cannot decode fixed source {path}: {type(error).__name__}: {error}")
            continue
        if actual != expected["rgb_sha256"]:
            errors.append(f"fixed source RGB identity changed: {path}: {actual}")
            continue
        verified.append({
            "dataset": dataset,
            "name": name,
            "path": str(path),
            "width": expected["width"],
            "height": expected["height"],
            "rgb_sha256": actual,
            "seed": expected["seed"],
        })

    return {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "source_root": str(root),
        "count": len(verified),
        "datasets": {dataset: sum(row["dataset"] == dataset for row in verified)
                     for dataset in ("BSDS500", "CLICMobile")},
        "images": verified,
        "kodak_calibration": False,
        "identity_rule": "sha256(f'{width}x{height}:'.encode('ascii') + RGB8 pixels)",
    }


def safe_repo_config(repo: Path, relative: Any, errors: List[str]) -> Optional[Path]:
    if not isinstance(relative, str) or not relative:
        errors.append("assets manifest diff_eic.config_relpath is required")
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        errors.append(f"DiffEIC config path must be a repository-relative path: {relative!r}")
        return None
    path = (repo / candidate).resolve()
    try:
        path.relative_to(repo.resolve())
    except ValueError:
        errors.append(f"DiffEIC config escapes the checkout: {relative!r}")
        return None
    return path


def git_output(repo: Path, args: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        return None, f"cannot execute git for DiffEIC checkout: {error}"
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        return None, detail
    return result.stdout.strip(), None


def verify_checkout(repo: Path, diff_eic: Any, errors: List[str]) -> Dict[str, Any]:
    result: Dict[str, Any] = {"repo": str(repo), "commit": None, "config": None, "clean": False}
    if not repo.is_dir():
        errors.append(f"missing DiffEIC checkout directory: {repo}")
        return result
    if not (repo / ".git").exists():
        errors.append(f"DiffEIC path is not an independent git checkout (missing .git): {repo}")
        return result

    expected_commit = diff_eic.get("checkout_commit") if isinstance(diff_eic, dict) else None
    if not isinstance(expected_commit, str) or not HEX40.fullmatch(expected_commit.lower()):
        errors.append("assets manifest diff_eic.checkout_commit must be an exact 40-hex commit")
    actual_commit, error = git_output(repo, ("rev-parse", "HEAD"))
    if error:
        errors.append(f"cannot verify DiffEIC checkout commit: {error}")
    else:
        result["commit"] = actual_commit
        if isinstance(expected_commit, str) and actual_commit.lower() != expected_commit.lower():
            errors.append(f"DiffEIC checkout commit mismatch: expected {expected_commit}, got {actual_commit}")

    status, error = git_output(repo, ("status", "--porcelain", "--untracked-files=all"))
    if error:
        errors.append(f"cannot verify DiffEIC checkout cleanliness: {error}")
    else:
        result["clean"] = not bool(status)
        if status:
            errors.append("DiffEIC checkout is dirty; the exact committed source tree is required")

    config_path = safe_repo_config(repo, diff_eic.get("config_relpath") if isinstance(diff_eic, dict) else None, errors)
    expected_config = diff_eic.get("config_sha256") if isinstance(diff_eic, dict) else None
    if not isinstance(expected_config, str) or not HEX64.fullmatch(expected_config.lower()):
        errors.append("assets manifest diff_eic.config_sha256 must be an exact 64-hex digest")
    if config_path is not None:
        result["config"] = str(config_path)
        if not config_path.is_file():
            errors.append(f"missing locked DiffEIC config: {config_path}")
        else:
            actual_config = sha256_file(config_path)
            result["config_sha256"] = actual_config
            if isinstance(expected_config, str) and actual_config != expected_config.lower():
                errors.append(f"DiffEIC config SHA-256 mismatch: expected {expected_config}, got {actual_config}")
    return result


def verify_assets(manifest_path: Path, errors: List[str]) -> Dict[str, Any]:
    manifest = read_json(manifest_path, "DiffEIC assets manifest", errors)
    if manifest is None:
        return {"manifest": str(manifest_path), "state_files": {}}

    if manifest.get("protocol") != PROTOCOL:
        errors.append(
            f"DiffEIC assets manifest protocol must be {PROTOCOL!r}; got {manifest.get('protocol')!r}"
        )
    release = manifest.get("release")
    if not isinstance(release, dict):
        errors.append("assets manifest release must be an object with one fixed rate/checkpoint")
        release = {}
    for field in ("id", "url", "rate", "checkpoint_id"):
        if not isinstance(release.get(field), (str, int, float)) or not str(release.get(field)):
            errors.append(f"assets manifest release.{field} is required")
    if isinstance(release.get("rate"), (list, dict)):
        errors.append("assets manifest release.rate must identify exactly one fixed rate, not a list")

    diff_eic = manifest.get("diff_eic")
    if not isinstance(diff_eic, dict):
        errors.append("assets manifest diff_eic must pin checkout_commit and config_sha256")
        diff_eic = {}
    state_files = manifest.get("state_files")
    if not isinstance(state_files, dict):
        errors.append(f"assets manifest state_files must contain exactly: {', '.join(STATE_ROLES)}")
        state_files = {}
    if set(state_files) != set(STATE_ROLES):
        errors.append(
            f"assets manifest state_files must contain exactly {STATE_ROLES}; got {sorted(state_files)}"
        )

    merge_recipe = manifest.get("merge_recipe")
    if merge_recipe != {"input_roles": ["sd", "lfgcm", "control"], "output_role": "merged_state"}:
        errors.append(
            "assets manifest merge_recipe must be "
            "{\"input_roles\":[\"sd\",\"lfgcm\",\"control\"],\"output_role\":\"merged_state\"}"
        )

    output: Dict[str, Any] = {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "release": release,
        "state_files": {},
    }
    base = manifest_path.parent.resolve()
    for role in STATE_ROLES:
        entry = state_files.get(role)
        if not isinstance(entry, dict):
            errors.append(f"assets manifest state_files.{role} must contain path and sha256")
            continue
        raw_path, expected = entry.get("path"), entry.get("sha256")
        if not isinstance(raw_path, str) or not raw_path:
            errors.append(f"assets manifest state_files.{role}.path is required")
            continue
        if not isinstance(expected, str) or not HEX64.fullmatch(expected.lower()):
            errors.append(f"assets manifest state_files.{role}.sha256 must be an exact 64-hex digest")
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = base / path
        path = path.resolve()
        item: Dict[str, Any] = {"path": str(path), "expected_sha256": expected.lower()}
        if not path.is_file():
            errors.append(f"missing required {role} state file: {path}")
        else:
            actual = sha256_file(path)
            item["actual_sha256"] = actual
            if actual != expected.lower():
                errors.append(f"{role} state SHA-256 mismatch: expected {expected.lower()}, got {actual}")
            known = KNOWN_RELEASED_SHA256.get(role)
            if known is not None and expected.lower() != known:
                errors.append(
                    f"{role} state is not the released artifact pinned by the existing DiffEIC wrapper: "
                    f"expected {known}, manifest declares {expected.lower()}"
                )
        output["state_files"][role] = item

    output["diff_eic"] = diff_eic
    return output


def wrapper_support() -> Dict[str, Any]:
    required = {
        "Native": (ROOT / "src/08_diffeic_baseline_smoke.py", ("apply_condition_compress", "apply_condition_decompress")),
        "UniformSQ02": (ROOT / "src/13_diffeic_rate_matching.py", ("ARMS = ('uniform', 'entropy', 'shuffled')", "framed_payload", "decode_file")),
        "EntropySQ02": (ROOT / "src/13_diffeic_rate_matching.py", ("ARMS = ('uniform', 'entropy', 'shuffled')", "PROXIES = ('first_slice', 'zero_symbol_rollout')", "proxy_from_z", "run_codec")),
    }
    support: Dict[str, Any] = {}
    for method, (path, tokens) in required.items():
        if not path.is_file():
            support[method] = {"supported": False, "script": str(path), "missing": ["script"]}
            continue
        text = path.read_text(encoding="utf-8")
        missing = [token for token in tokens if token not in text]
        support[method] = {"supported": not missing, "script": str(path), "missing": missing}
    methods = ["Native", "UniformSQ02_control"]
    if support["EntropySQ02"]["supported"]:
        methods.append("EntropySQ02_fixed")
    return {
        "methods": methods,
        "support": support,
        "entropy_fixed_arm": {
            "enabled": "EntropySQ02_fixed" in methods,
            "mode": "entropy",
            "proxy": "zero_symbol_rollout",
            "beta_q8": 160,
            "calibration": "none; fixed a priori; no Kodak",
        },
    }


def complete_byte_accounting(path: Path, valid_width: int, valid_height: int, method: str) -> Dict[str, Any]:
    """Account for the complete file; this helper is not called by model code."""
    if method not in ("Native", "UniformSQ02", "EntropySQ02"):
        raise ValueError(f"unknown Stage 44 method: {method}")
    total_bytes = path.stat().st_size
    experimental_header_bytes = 0 if method == "Native" else SQ02_HEADER_BYTES
    if method != "Native" and total_bytes < experimental_header_bytes:
        raise ValueError(f"{path} is shorter than its SQ02 header")
    pixels = valid_width * valid_height
    return {
        "complete_bytes": total_bytes,
        "experimental_header_bytes": experimental_header_bytes,
        "payload_and_codec_bytes": total_bytes,
        "valid_pixels": pixels,
        "bpp": 8 * total_bytes / pixels,
        "rule": "8 * complete file bytes / valid RGB source pixels; no header subtraction",
    }


def postselection_metric_plan() -> Dict[str, Any]:
    return {
        "phase": "postselection",
        "rgb_input": "decoded RGB8, cropped only to valid source pixels",
        "hooks": METRIC_HOOKS,
        "selection_rule": "byte-only fixed-rate preselection; no metric is evaluated before a candidate is selected",
        "pieapp": "optional only after preselection; missing PieAPP is a recorded blocker, never a silent substitute",
    }


def preflight(args: argparse.Namespace) -> Dict[str, Any]:
    errors: List[str] = []
    sources = verify_pilot_sources(args.stage42_sources, args.source_root, errors)
    assets = verify_assets(args.assets_manifest, errors)
    repo = args.repo.resolve()
    diff_eic = assets.get("diff_eic", {})
    checkout = verify_checkout(repo, diff_eic, errors)
    wrappers = wrapper_support()
    unsupported = [method for method, item in wrappers["support"].items() if not item["supported"]]
    # Native and UniformSQ02 are required scaffold arms. EntropySQ02 is conditional.
    for method in ("Native", "UniformSQ02"):
        if not wrappers["support"][method]["supported"]:
            errors.append(f"required {method} wrapper support is missing: {wrappers['support'][method]['missing']}")
    if errors:
        raise PreflightFailure(errors)

    result = {
        "protocol": PROTOCOL,
        "status": "preflight_pass",
        "full_run_enabled": False,
        "full_run_refusal": (
            "Source-only scaffold: no DiffEIC model import, checkpoint load, GPU run, or metric execution. "
            "The existing 08/12/13 wrappers are not a locked cross-model runner."
        ),
        "rate_checkpoint": assets["release"],
        "methods": wrappers["methods"],
        "conditional_omissions": unsupported,
        "sources": sources,
        "assets": assets,
        "checkout": checkout,
        "wrapper_support": wrappers,
        "byte_accounting": {
            "Native": {"experimental_header_bytes": 0, "complete_bytes": True},
            "UniformSQ02": {"experimental_header_bytes": SQ02_HEADER_BYTES, "complete_bytes": True},
            "EntropySQ02": {"experimental_header_bytes": SQ02_HEADER_BYTES, "complete_bytes": True},
            "bpp": "8 * complete file bytes / valid RGB source pixels",
        },
        "metrics": postselection_metric_plan(),
        "no_kodak_calibration": True,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return result


def relative_asset_path(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def write_manifest(args: argparse.Namespace) -> None:
    errors: List[str] = []
    repo = args.repo.resolve()
    if not repo.is_dir():
        errors.append(f"missing DiffEIC checkout directory: {repo}")
    elif not (repo / ".git").exists():
        errors.append(f"DiffEIC path is not an independent git checkout (missing .git): {repo}")
    commit, error = git_output(repo, ("rev-parse", "HEAD")) if not errors else (None, None)
    if error:
        errors.append(f"cannot read DiffEIC checkout commit: {error}")
    config = safe_repo_config(repo, args.config, errors)
    paths: Dict[str, Path] = {}
    for role, raw in (("sd", args.sd), ("lfgcm", args.lfgcm), ("control", args.control), ("merged_state", args.merged_state)):
        path = Path(raw).expanduser().resolve()
        paths[role] = path
        if not path.is_file():
            errors.append(f"missing required {role} state file: {path}")
    if config is None or not config.is_file():
        errors.append(f"missing DiffEIC model config: {config or args.config}")
    if errors:
        raise PreflightFailure(errors)

    manifest_path = args.out.resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    state_files = {
        role: {"path": relative_asset_path(path, manifest_path.parent), "sha256": sha256_file(path)}
        for role, path in paths.items()
    }
    for role, known in KNOWN_RELEASED_SHA256.items():
        if state_files[role]["sha256"] != known:
            raise PreflightFailure([
                f"supplied {role} state does not match the released hash pinned by 08_diffeic_baseline_smoke.py: "
                f"expected {known}, got {state_files[role]['sha256']}"
            ])
    value = {
        "protocol": PROTOCOL,
        "release": {
            "id": args.release_id,
            "url": args.release_url,
            "rate": args.rate,
            "checkpoint_id": args.checkpoint_id,
        },
        "diff_eic": {
            "checkout_commit": commit,
            "config_relpath": args.config,
            "config_sha256": sha256_file(config),
        },
        "state_files": state_files,
        "merge_recipe": {"input_roles": ["sd", "lfgcm", "control"], "output_role": "merged_state"},
    }
    manifest_path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path), **value},
                     indent=2, ensure_ascii=False, sort_keys=True))


def add_preflight_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, default=ROOT / "third_party/DiffEIC")
    parser.add_argument("--stage42-sources", type=Path, required=True,
                        help="existing Stage 42 sources.json; no source download is performed")
    parser.add_argument("--source-root", type=Path,
                        help="directory containing BSDS500/ and CLICMobile/; defaults to sources.json parent")
    parser.add_argument("--assets-manifest", type=Path, required=True,
                        help="local JSON manifest with exact checkout/config/state SHA-256 gates")
    parser.add_argument("--report", type=Path, help="optional preflight JSON output; no model output is written")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)

    preflight_parser = modes.add_parser("preflight", help="validate sources and supplied assets without model loading")
    add_preflight_arguments(preflight_parser)

    run_parser = modes.add_parser("run", help="refused until a safe cross-model runner is implemented")
    add_preflight_arguments(run_parser)

    manifest_parser = modes.add_parser("write-manifest", help="hash already supplied assets; never downloads or loads them")
    manifest_parser.add_argument("--repo", type=Path, default=ROOT / "third_party/DiffEIC")
    manifest_parser.add_argument("--config", default="configs/model/diffeic.yaml")
    manifest_parser.add_argument("--sd", required=True, type=Path)
    manifest_parser.add_argument("--lfgcm", required=True, type=Path)
    manifest_parser.add_argument("--control", required=True, type=Path)
    manifest_parser.add_argument("--merged-state", required=True, type=Path)
    manifest_parser.add_argument("--release-id", required=True)
    manifest_parser.add_argument("--release-url", required=True)
    manifest_parser.add_argument("--rate", required=True, help="one fixed released rate, for example 1.8")
    manifest_parser.add_argument("--checkpoint-id", required=True)
    manifest_parser.add_argument("--out", required=True, type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "write-manifest":
            write_manifest(args)
            return 0
        result = preflight(args)
        if args.command == "run":
            raise PreflightFailure([
                "full Stage 44 execution is intentionally disabled in this source-only scaffold; "
                "preflight passed, but no model is loaded and no GPU experiment is launched"
            ])
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
        return 0
    except PreflightFailure as error:
        print(f"Stage 44 {args.command} refused before model load:", file=sys.stderr)
        for item in error.errors:
            print(f"- {item}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
