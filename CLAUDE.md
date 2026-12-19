# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working in this repository.

For the active research question, verified evidence, reproducible numerical audit and experiment handoff, start with [research/README.md](research/README.md).

## Develop and run

Run commands from the repository root. `env.sh` configures project-local runtime and cache paths; setup and common checks are:

```bash
source env.sh
python3 -m venv .venv
python -m pip install -r requirements.txt
python -m compileall -q src
bash -n env.sh && bash -n cleanup.sh
```

There is no configured linter or formatter. Tests use `unittest`:

```bash
source env.sh && python -m unittest discover -s tests -v
source env.sh && python -m unittest discover -s tests -p 'test_38_onedc_protocol.py' -v
```

Common entry points:

```bash
source env.sh
python src/01_download_kodak.py
python src/02_hyperprior_diag.py
python src/03_oracle_spatial_noise.py
python src/04_sv_diffusion_poc.py
python -I src/38_plot_rd.py <locked-stage38-run>
python -I src/39_onedc_posthoc.py
```

Stages 17 onward depend on the separate OneDC source checkout, verified checkpoints, VAE/configuration files, CUDA, and perceptual-metric assets; the base `requirements.txt` alone is not a complete OneDC runtime. The formal Stage 37B/38 host workflow is `GEOMETRY=native bash src/run_stage37b_38.sh all` after configuring its host paths. Stages 41 and 42 use their respective `src/run_stage41.sh` and `src/run_stage42.sh` in isolated run directories. See [the handoff](research/handoff.md) for the exact frozen helper snapshot; use `python3 -I src/42_onedc_results.py <archive>` for the offline Stage 42 audit.

Experiment outputs and downloaded assets live under ignored `outputs/`, `data/`, `.local_env/`, and `.venv/`. They are not source-of-truth substitutes for the checked-in protocol and reports. Inspect `./cleanup.sh status` before any cleanup; the `cache`, `env`, and `all` modes delete data.

## Architecture and experiment flow

This repository is a sequence of reproducible research experiments, not one importable application. Numbered scripts are the primary entry points. Later stages dynamically load earlier sibling scripts, so apparently small edits can change multiple experiment contracts; check callers and frozen hashes before changing shared helpers.

- The early scripts (01–15) develop the isolated diffusion-compression proof of concept. Stage 16 establishes the DIV2K/Kodak split and RGB fingerprints.
- The OneDC path starts at `17_onedc_baseline.py`: it loads the frozen released model and checks assets. `18_onedc_spatial_prior.py` defines the spatial quantization/decoder path; `19_onedc_rate_matching.py` searches Q8 scales against actual encoded byte counts; stages 20–37 develop and evaluate allocation policies and candidate banks.
- Stage 37B separates training/selection evidence from the held-out confirmation decision. Stage 38 (`37b_onedc_policy.py`, `38_onedc_benchmark.py`, `38_onedc_protocol.py`) freezes sources, model/code/config hashes, geometry, methods, and scoring before benchmarking Native and allocation methods at λ=1.8, 2.9, and 4.6. `38_plot_rd.py` audits completed records before generating local RD figures/tables.
- Stage 39 is explicitly post-hoc analysis of Stage 38 candidate records, not new codec evidence. Stage 40 prepares fingerprint-screened confirmation sources. Stage 41 runs a separate frozen comparison on those sources. Stage 42 compares global and spatial search at the same encode and candidate decode counts on another fingerprint-screened set. Keep each experiment's inputs, lock, records, and bitstreams in its own run directory; never mix or overwrite Stage 38 evidence.

The key evaluation boundary is the real bitstream: report actual total bytes (including allocation signaling), valid source pixels, decoded RGB8 perceptual metrics, and the locked objective `LPIPS + DISTS + λ × total bpp`. Candidate selection, rate matching, and final decoder verification are distinct operations; do not infer decoder behavior or final timing from cached/post-hoc candidate rows.

## Research constraints

- Kodak is reserved for testing in new fine-tunes. Stage 31 has already used all 800 DIV2K training sources; do not describe those sources as entirely unseen. State independence only as far as the recorded fingerprint/history audit supports it.
- Respect each experiment's frozen source set, code/checkpoint hashes, candidate bank, geometry, and stopping/selection rule. A change to any locked component requires a new run directory and lock; do not repair, resume, or relabel a published/locked result by editing its protocol in place.
- Stage 38's 95 images across three rates are repeated measurements, not 285 independent images. BD-rate claims require all three points, common distortion support, and the report's interpolation sensitivity; a single-rate run is not BD-rate evidence.
- The 3-byte spatial action header is an experimental signaling cost and requires the matching candidate bank and modified decoder. Do not present it as a stock OneDC bitstream or omit the header from bpp.
- Keep generated images, model outputs, logs, caches, checkpoints, and results out of Git. Do not modify or stage third-party checkouts unless the task specifically requires it.
